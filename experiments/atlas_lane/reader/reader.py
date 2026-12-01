"""Atlas soft-token reader and queued zero-SGD S0 feasibility probe."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import statistics
import tempfile
import time

from smoke import (DATA, D2, FREEZE, HERE, PANELS, RUN, SMOKE, S0_RESULT,
                   SourceSpan, VerifiedSourceTool, check_hash, identity, input_panel,
                   read_json, verify_candidates, verify_freeze, write_freeze, write_json)

LAYA = DATA / "reader/laya-44240c3"
WEIGHT_SHA = "891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c"
MODERNBERT = DATA / "reader/modernbert-large"
MAX_RAM = 8e9
TASK_BUDGET = 128
S0_FREEZE = HERE / "S0_D2_V4_B_FREEZE.json"


def freeze(fallback):
    common = (HERE / "reader.py", HERE / "PROTOCOL_D2_V4.md", HERE / "S0_ORDER_AMENDMENT.md", FREEZE,
              D2 / "icici-full-size.json")
    if fallback:
        model_files = tuple(MODERNBERT / name for name in
                            ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"))
        revision = read_json(MODERNBERT / "source.json")["revision"]
        model_files += (MODERNBERT / "source.json",)
    else:
        check_hash(LAYA / "model.safetensors", WEIGHT_SHA)
        model_files = tuple(LAYA / name for name in ("model.safetensors", "encoder/config.json",
                            "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"))
        revision = "44240c3b14f06c5559c20adeb61eb6aa89fa2007"
    write_freeze(freeze_path(fallback), (*common, *model_files), stage="S0",
                 revision=revision, fallback=fallback,
                 dtype="bfloat16", attention="sdpa", seed=371, torch_device_cap_bytes=5400000000)


def freeze_path(fallback):
    return HERE / "S0_FALLBACK_D2_V4_FREEZE.json" if fallback else S0_FREEZE


def claim_ok():
    from astra.tools import gpu_queue
    import psutil

    ancestors = {p.pid for p in psutil.Process().parents()} | {os.getpid()}
    if not os.environ.get("ASTRA_QUEUE_OUTCOME") or not any(
            row and row["worker"] == "main" and row.get("child_pid") in ancestors
            for row in gpu_queue.claim_rows()):
        raise RuntimeError("S0 requires a live main-worker GPU queue claim")
    vm = psutil.virtual_memory()
    if vm.total - vm.available + MAX_RAM > 50e9:
        raise MemoryError("Host RAM admission exceeds 50 GB")


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(LAYA / "tokenizer", local_files_only=True)


def load_laya():
    from safetensors import safe_open
    from transformers import ModernBertConfig, ModernBertModel

    tokenizer = load_tokenizer()
    config = ModernBertConfig.from_pretrained(LAYA / "encoder", local_files_only=True,
                                              attn_implementation="sdpa")
    if config.model_type != "modernbert" or config.num_hidden_layers != 28:
        raise ValueError("Unexpected Laya encoder architecture")
    encoder = ModernBertModel(config)
    with safe_open(LAYA / "model.safetensors", framework="pt", device="cpu") as weights:
        state = {key.removeprefix("encoder."): weights.get_tensor(key)
                 for key in weights.keys() if key.startswith("encoder.")}
        encoder.load_state_dict(state, strict=True, assign=True)
    return tokenizer, encoder.eval().to(device="cuda", dtype=torch.bfloat16)


def load_modernbert():
    from transformers import AutoTokenizer, ModernBertModel

    tokenizer = AutoTokenizer.from_pretrained(MODERNBERT, local_files_only=True)
    encoder, info = ModernBertModel.from_pretrained(MODERNBERT, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"Fallback encoder has uninitialized weights: {info}")
    return tokenizer, encoder.eval().to("cuda")


def parallel_option_masks(attention_mask, position_ids, option_ids, global_tokens, sliding_window):
    """Laya's per-option mask with Atlas-wide visibility for task tokens."""
    keys = attention_mask.bool()[:, None, :]
    left, right = option_ids[:, :, None], option_ids[:, None, :]
    full = keys & ~((left > 0) & (right > 0) & (left != right))
    near = (position_ids[:, :, None] - position_ids[:, None, :]).abs() <= sliding_window
    globally_visible = global_tokens[:, :, None] | global_tokens[:, None, :]
    return {"full_attention": full[:, None],
            "sliding_attention": (full & (near | globally_visible))[:, None]}


def canonical_order(options):
    """Deterministic byte order for a set of real numeric rows.

    Equal options are interchangeable. Sorting projected payload bytes is
    independent of source IDs, labels and the physical ordering supplied.
    """
    import numpy as np

    if not options.is_contiguous():
        options = options.contiguous()
    rows = options.reshape(len(options), -1).view(torch.uint8).detach().cpu().numpy()
    keys = rows.view(np.dtype((np.void, rows.shape[-1]))).ravel()
    order = np.argsort(keys, kind="stable")
    return torch.from_numpy(order).to(options.device)


def option_frame(prefix, options, suffix):
    """Use shared RoPE positions per option; physical option order is irrelevant."""
    device = prefix.device
    n, slots, width = options.shape
    length = prefix.shape[0]
    mixed = torch.cat((prefix, options.reshape(n * slots, width), suffix), dim=0)[None]
    positions = torch.cat((torch.arange(length, device=device),
                           (length + torch.arange(slots, device=device)).repeat(n),
                           torch.arange(length + slots, length + slots + len(suffix), device=device)))[None]
    return mixed, positions


def contextualize(encoder, prefix, options, suffix, *, independent=False):
    """Joint Atlas or truly disjoint task/region sequences with separate prefix states."""
    if independent:
        count, slots, width = options.shape
        mixed = torch.cat((prefix.expand(count, -1, -1), options, suffix.expand(count, -1, -1)), dim=1)
        positions = torch.arange(mixed.shape[1], device=mixed.device)[None].expand(count, -1)
    else:
        mixed, positions = option_frame(prefix, options, suffix)
    if mixed.shape[1] > encoder.config.max_position_embeddings:
        raise ValueError("Atlas exceeds the encoder limit and needs hierarchical routing")
    # In the joint view every atlas token belongs to the same option, task and
    # suffix are global, and region positions differ by at most one. The Laya
    # masks above are therefore all True. SDPA's None is the exact all-True
    # representation and avoids materializing a quadratic mask at 8192 slots.
    masks = {"full_attention": None, "sliding_attention": None}
    return encoder(inputs_embeds=mixed, attention_mask=masks, position_ids=positions).last_hidden_state


class AtlasReader:
    """Frozen encoder with a numeric region slot and optional matching unit slot."""

    def __init__(self, tokenizer, encoder, seed):
        self.tokenizer = tokenizer
        self.encoder = encoder
        device = next(encoder.parameters()).device
        width = encoder.config.hidden_size
        self.projector = torch.nn.Linear(768, width, bias=False, device=device)
        self.head = torch.nn.Linear(width, 1, device=device)
        generator = torch.Generator(device=device).manual_seed(seed)
        typical_norm = encoder.get_input_embeddings().weight.detach().float().norm(dim=1).median().item()
        torch.nn.init.normal_(self.projector.weight, std=typical_norm / math.sqrt(width),
                              generator=generator)
        torch.nn.init.normal_(self.head.weight, std=width ** -0.5, generator=generator)
        torch.nn.init.zeros_(self.head.bias)
        self.projector.to(encoder.dtype)
        self.head.to(encoder.dtype)

    def task_ids(self, task):
        ids = self.tokenizer(task, return_tensors="pt", add_special_tokens=True)["input_ids"]
        if not 0 < ids.shape[1] <= TASK_BUDGET:
            raise ValueError(f"Task length outside the {TASK_BUDGET}-token budget: {ids.shape[1]}")
        return ids.to(next(self.encoder.parameters()).device)

    def embed_frame(self, ids):
        embedding = self.encoder.get_input_embeddings()
        tail = ids.new_tensor([self.tokenizer.sep_token_id])
        return embedding(ids[0]), embedding(tail)

    def score(self, ids, codes, witness=None, *, independent=False):
        prefix, suffix = self.embed_frame(ids)
        options = codes[:, None] if witness is None else torch.stack((codes, witness), dim=1)
        numeric = torch.nn.functional.normalize(options.float(), dim=-1).to(prefix.dtype)
        projected = self.projector(numeric)
        if independent:
            states = contextualize(self.encoder, prefix, projected, suffix, independent=True)
            return self.head(states[:, ids.shape[1]]).squeeze(-1).float()
        order = canonical_order(numeric)
        states = contextualize(self.encoder, prefix, projected[order], suffix)
        scores = self.head(states[0, ids.shape[1]:-1:options.shape[1]]).squeeze(-1).float()
        return scores[order.argsort()]

    def score_hierarchy(self, ids, parent_codes, child_codes, parent_of_child, child_budget, *, offset=0):
        """Resume the priority-ordered child stream across unequal parent sizes."""
        from astra.tools.thermal_guard import thermal_pace

        capacity = self.encoder.config.max_position_embeddings - ids.shape[1] - 1
        if not 0 < child_budget <= capacity or len(parent_of_child) != len(child_codes):
            raise ValueError("Invalid child budget or parent membership")
        if not 0 <= offset < len(child_codes):
            raise ValueError("Invalid child resume offset")
        if not bool(((parent_of_child >= 0) & (parent_of_child < len(parent_codes))).all()):
            raise ValueError("Child membership falls outside the coarse atlas")
        coarse = self.score(ids, parent_codes)
        rank = coarse.argsort(descending=True, stable=True).argsort()
        child_ids = rank[parent_of_child].argsort(stable=True)[offset:offset + child_budget]
        thermal_pace(target_c=82)
        return child_ids, self.score(ids, child_codes[child_ids])


def witness_indices(dense_scores, assignments, n_regions):
    """Return the flat argmax unit per region, with stable ascending unit-ID ties."""
    import numpy as np

    best = np.full(n_regions, -np.inf, dtype=dense_scores.dtype)
    np.maximum.at(best, assignments, dense_scores)
    indices = np.full(n_regions, len(assignments), dtype=np.int64)
    candidates = np.flatnonzero(dense_scores == best[assignments])
    np.minimum.at(indices, assignments[candidates], candidates)
    if (indices == len(assignments)).any():
        raise ValueError("Empty atlas region has no witness")
    return indices


def verify_source_canaries():
    from hashlib import sha256

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        leaves = root / "leaves"
        leaves.mkdir()
        old, new = "α café".encode(), "β café".encode()
        pointers = [SourceSpan.from_characters("doc", blob, 0, 1) for blob in (old, new)]
        tools = [VerifiedSourceTool(root, {"doc": p.version_sha256}) for p in pointers]
        for raw, pointer in zip((old, new), pointers, strict=True):
            (leaves / (pointer.version_sha256 + ".txt")).write_bytes(raw)
        checks = [tools[i].verify(pointers[j])["status"] for i, j in ((0, 0), (1, 1), (0, 1), (1, 0))]
        old_path = leaves / (pointers[0].version_sha256 + ".txt")
        old_path.write_bytes(new)
        checks.append(tools[0].verify(pointers[0])["status"])
        missing = VerifiedSourceTool(root, {"doc": sha256(b"missing").hexdigest()})
        checks.append(missing.verify(SourceSpan.from_characters("doc", b"missing", 0, 1))["status"])
        if checks != ["VERIFIED_SOURCE_BYTES", "VERIFIED_SOURCE_BYTES",
                      "STALE", "STALE", "SOURCE_CHANGED", "MISSING"]:
            raise ValueError(f"Pinned source canaries failed: {checks}")
        return checks


def verify_scores(scores, count):
    if scores.shape != (count,) or not torch.isfinite(scores).all().item():
        raise ValueError(f"Expected {count} finite atlas logits, got shape {tuple(scores.shape)}")


def timed(reader, ids, codes, witness=None):
    from astra.tools.thermal_guard import thermal_pace

    thermal_pace(target_c=82)
    start = time.perf_counter()
    scores = reader.score(ids, codes, witness)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    verify_scores(scores, len(codes))
    return scores, elapsed


def run(expected, fallback):
    claim_ok()
    import numpy as np
    global torch
    import torch
    import transformers
    from astra.tools.gpu_guard import gpu_guard

    config = verify_freeze(freeze_path(fallback), expected)
    smoke_sha = config["sha256"][FREEZE.name]
    verify_freeze(FREEZE, smoke_sha)
    import smoke as smoke_module
    smoke_module.np = np
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    result = dict(passed=False, freeze_sha256=expected, smoke_freeze_sha256=smoke_sha,
                  torch=str(torch.__version__), transformers=transformers.__version__,
                  training_tokens=0, sizes=[], corpora={})
    try:
        with gpu_guard(max_gb=6, name="atlas_reader_s0", host_gb=8, apply_torch=False), torch.inference_mode():
            torch.cuda.set_per_process_memory_fraction(
                config["torch_device_cap_bytes"] / torch.cuda.get_device_properties(0).total_memory)
            tokenizer, encoder = load_modernbert() if fallback else load_laya()
            result.update(model="answerdotai/ModernBERT-large" if fallback else "convaiinnovations/laya",
                          revision=config["revision"],
                          encoder=type(encoder).__name__, parameters=sum(p.numel() for p in encoder.parameters()),
                          global_layers=encoder.config.layer_types.count("full_attention"),
                          context=encoder.config.max_position_embeddings, device=torch.cuda.get_device_name(),
                          attention=encoder.config._attn_implementation, model_load_wall_s=time.monotonic() - started)
            reader = AtlasReader(tokenizer, encoder, config["seed"])
            ids = reader.task_ids("Find all passages establishing which office approved the revised contract.")
            native = encoder(input_ids=ids).last_hidden_state
            soft = encoder(inputs_embeds=encoder.get_input_embeddings()(ids)).last_hidden_state
            error = float((native.float() - soft.float()).abs().max())
            result["id_embedding_max_abs"] = error
            result["source_canaries"] = verify_source_canaries()
            if error > 0.02 or not math.isfinite(error):
                raise RuntimeError("Native ID/embedding parity failed")
            alternate = ids.clone()
            alternate[:, 3] = reader.task_ids("eclipse")[0, 1]
            random = torch.Generator(device="cuda").manual_seed(config["seed"])
            vector_count = result["context"] - ids.shape[1] - 1
            bank = torch.randn((vector_count, 768), generator=random, device="cuda", dtype=torch.bfloat16)
            reference, _ = timed(reader, ids, bank[:512])
            changed, _ = timed(reader, alternate, bank[:512])
            changed_bank = bank[:512].clone()
            changed_bank[0].neg_()
            replaced, _ = timed(reader, ids, changed_bank)
            result["conditioning"] = dict(task_max_abs=float((reference-changed).abs().max()),
                                           single_vector_max_abs=float((reference-replaced).abs().max()),
                                           changed_position_abs=float((reference-replaced)[0].abs()))
            if min(result["conditioning"].values()) <= 0:
                raise RuntimeError("Atlas scoring ignores an input intervention")

            permutation = torch.randperm(512, generator=random, device="cuda")
            witness = bank[512:1024]
            invariance = {}
            for kind, extra in (("centroid", None), ("witness", witness)):
                original, _ = timed(reader, ids, bank[:512], extra)
                shuffled, _ = timed(reader, ids, bank[permutation],
                                    None if extra is None else extra[permutation])
                invariance[kind] = float((original[permutation] - shuffled).abs().max())
            if max(invariance.values()) > 0.01:
                raise RuntimeError(f"Region permutation changed mapped logits: {invariance}")
            result["permutation_max_abs"] = invariance
            prefix, suffix = reader.embed_frame(ids)
            _, positions = option_frame(prefix, reader.projector(bank[:4, None]), suffix)
            option_ids = positions.new_ones(positions.shape)
            global_tokens = option_ids.bool()
            global_tokens[:, len(prefix):-1] = False
            option_ids[global_tokens] = 0
            masks = parallel_option_masks(torch.ones_like(option_ids), positions, option_ids,
                                          global_tokens, 1)
            if not all(bool(mask.all()) for mask in masks.values()):
                raise RuntimeError("Joint mask does not expose task tokens across all layers")
            independent = reader.score(ids, bank[:4], independent=True)
            intervened = bank[:4].clone()
            intervened[0].neg_()
            independent_changed = reader.score(ids, intervened, independent=True)
            if not torch.equal(independent[1:], independent_changed[1:]):
                raise RuntimeError("Independent regions can communicate through shared state")
            result["independent_unchanged_regions"] = 3

            for count in (512, 1024, 4096, 8000, vector_count):
                print(f"S0 length {count} + {ids.shape[1]}", flush=True)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                timed(reader, ids, bank[:count])
                times = [timed(reader, ids, bank[:count])[1] for _ in range(5)]
                median = statistics.median(times)
                item = dict(soft_tokens=count, task_tokens=ids.shape[1], median_ms=median * 1000,
                            soft_tokens_per_s=count / median, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved(), samples_s=times)
                result["sizes"].append(item)
                print(item, flush=True)

            parents = torch.tensor([0]*30 + [1]*5 + [2]*13, device=bank.device)
            parent_codes = torch.stack([bank[:48][parents == i].mean(dim=0) for i in range(3)])
            first, scores = reader.score_hierarchy(ids, parent_codes, bank[:48], parents, 18)
            second, second_scores = reader.score_hierarchy(ids, parent_codes, bank[:48], parents, 18, offset=18)
            verify_scores(scores, 18)
            verify_scores(second_scores, 18)
            if len(torch.unique(torch.cat((first, second)))) != 36:
                raise ValueError("Hierarchical drill-down did not resume correctly")
            result["forced_hierarchy"] = dict(parent_sizes=[30, 5, 13], nominated_children=36)

            manifest = read_json(SMOKE)
            for name in PANELS:
                print(f"S0 corpus {name}", flush=True)
                panel, vectors, queries = input_panel(name)
                with np.load(RUN / (name + ".npz"), allow_pickle=False) as atlas:
                    means, assignments = atlas["means"], atlas["assignments"]
                codes = torch.from_numpy(means).to("cuda")
                times, witness_times, lengths, opened = [], [], [], []
                accounting = []
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                for task in manifest[name]["tasks"]:
                    current = panel["tasks"][task["index"]]
                    if current["id"] != task["id"] or identity(current["question"]) != task["question_sha256"]:
                        raise ValueError("SMOKE question drift")
                    ids = reader.task_ids(current["question"])
                    dense = queries[task["index"]] @ vectors.T
                    witnesses = witness_indices(dense, assignments, len(means))
                    scores, seconds = timed(reader, ids, codes)
                    _, witness_s = timed(reader, ids, codes, torch.from_numpy(vectors[witnesses]).to("cuda"))
                    chosen = np.flatnonzero(assignments == int(scores.argmax()))
                    verify_candidates(panel, chosen[:20], tokenizer, accounting)
                    times.append(seconds)
                    witness_times.append(witness_s)
                    lengths.append(ids.shape[1])
                    opened.append(min(len(chosen), 20))
                result["corpora"][name] = dict(tasks=len(times), regions=len(means),
                    min_task_tokens=min(lengths), max_task_tokens=max(lengths), median_ms=statistics.median(times)*1000,
                    witness_median_ms=statistics.median(witness_times)*1000,
                    opened_units=sum(opened), source_bytes_read=sum(x[0] for x in accounting),
                    returned_bytes=sum(x[1] for x in accounting), returned_tokens=sum(x[2] for x in accounting),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
            result["passed"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        result["runner_wall_s"] = time.monotonic() - started
        write_json(S0_RESULT, result)
    Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text("ran " + str(S0_RESULT), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--freeze-sha")
    parser.add_argument("--fallback", action="store_true")
    options = parser.parse_args()
    if options.stage == "freeze":
        freeze(options.fallback)
    elif not options.freeze_sha:
        parser.error("run needs --freeze-sha")
    else:
        run(options.freeze_sha, options.fallback)


if __name__ == "__main__":
    main()
