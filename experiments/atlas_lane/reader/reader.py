"""Atlas soft-token reader and queued zero-SGD S0 feasibility probe."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import statistics
import time

from smoke import (DATA, D2, HERE, PANELS, RUN, check_hash, identity, read_json,
                   verify_freeze, write_freeze, write_json)

LAYA = DATA / "reader/laya-44240c3"
WEIGHT_SHA = "891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c"
MODERNBERT = DATA / "reader/modernbert-large"
MAX_RAM = 8e9
TASK_BUDGET = 128


def freeze(fallback):
    common = (HERE / "reader.py", HERE / "PROTOCOL.md", HERE / "FREEZE.json",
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
    return HERE / ("S0_FALLBACK_FREEZE.json" if fallback else "S0_FREEZE.json")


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


def load_laya():
    from safetensors import safe_open
    from transformers import AutoTokenizer, ModernBertConfig, ModernBertModel

    tokenizer = AutoTokenizer.from_pretrained(LAYA / "tokenizer", local_files_only=True)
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


class AtlasReader:
    """Frozen-backbone inference with a trainable bridge and independent region logits."""

    def __init__(self, tokenizer, encoder, seed):
        self.tokenizer = tokenizer
        self.encoder = encoder
        width = encoder.config.hidden_size
        self.projector = torch.nn.Linear(768, width, bias=False, device="cuda")
        self.head = torch.nn.Linear(width, 1, device="cuda")
        generator = torch.Generator(device="cuda").manual_seed(seed)
        torch.nn.init.normal_(self.projector.weight, std=math.sqrt(768 / width),
                              generator=generator)
        torch.nn.init.normal_(self.head.weight, std=width ** -0.5, generator=generator)
        torch.nn.init.zeros_(self.head.bias)
        self.projector.to(torch.bfloat16)
        self.head.to(torch.bfloat16)

    def task_ids(self, task):
        ids = self.tokenizer(task, return_tensors="pt", add_special_tokens=True)["input_ids"]
        if not 0 < ids.shape[1] <= TASK_BUDGET:
            raise ValueError(f"Task length outside the {TASK_BUDGET}-token budget: {ids.shape[1]}")
        return ids.to("cuda")

    def score(self, ids, codes):
        text = self.encoder.get_input_embeddings()(ids)
        numeric = torch.nn.functional.normalize(codes.float()).to(text.dtype)
        mixed = torch.cat((text, self.projector(numeric).unsqueeze(0)), dim=1)
        if mixed.shape[1] > self.encoder.config.max_position_embeddings:
            raise ValueError("Atlas exceeds the encoder limit and needs hierarchical routing")
        hidden = self.encoder(inputs_embeds=mixed).last_hidden_state
        return self.head(hidden[0, ids.shape[1]:]).squeeze(-1)


    def score_hierarchy(self, ids, parent_codes, child_codes, parent_of_child, child_budget):
        """Score a coarse atlas, then all children of the top parents that fit a second pass."""
        from astra.tools.thermal_guard import thermal_pace

        capacity = self.encoder.config.max_position_embeddings - ids.shape[1]
        if not 0 < child_budget <= capacity or len(parent_of_child) != len(child_codes):
            raise ValueError("Invalid child budget or parent membership")
        if not bool(((parent_of_child >= 0) & (parent_of_child < len(parent_codes))).all()):
            raise ValueError("Child membership falls outside the coarse atlas")
        coarse = self.score(ids, parent_codes)
        order = coarse.argsort(descending=True, stable=True)
        sizes = torch.bincount(parent_of_child, minlength=len(parent_codes))
        if not bool((sizes > 0).all()):
            raise ValueError("Every coarse region must have children")
        keep = order[sizes[order].cumsum(dim=0) <= child_budget]
        child_ids = torch.where(torch.isin(parent_of_child, keep))[0]
        if not len(child_ids):
            raise ValueError("Highest-scoring parent exceeds the child budget")
        thermal_pace(target_c=82)
        return child_ids, self.score(ids, child_codes[child_ids])


def open_top_regions(scores, assignments, units, count):
    """Harness boundary: top region ranks become exact units in the external source panel."""
    if len(assignments) != len(units) or not 0 < count <= len(scores):
        raise ValueError("Atlas and exact source panel do not align")
    order = scores.argsort(descending=True, stable=True)[:count].cpu().tolist()
    chosen = set(order)
    return [unit for region, unit in zip(assignments, units, strict=True) if region in chosen]


def verify_scores(scores, count):
    if scores.shape != (count,) or not torch.isfinite(scores).all().item():
        raise ValueError(f"Expected {count} finite atlas logits, got shape {tuple(scores.shape)}")


def timed(reader, ids, codes):
    from astra.tools.thermal_guard import thermal_pace

    thermal_pace(target_c=82)
    start = time.perf_counter()
    scores = reader.score(ids, codes)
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
    smoke_sha = config["sha256"]["FREEZE.json"]
    verify_freeze(HERE / "FREEZE.json", smoke_sha)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    result = dict(passed=False, freeze_sha256=expected, smoke_freeze_sha256=smoke_sha,
                  torch=str(torch.__version__), transformers=transformers.__version__,
                  training_tokens=0, sizes=[], corpora={})
    model_loaded = False
    try:
        with gpu_guard(max_gb=6, name="atlas_reader_s0", host_gb=8, apply_torch=False), torch.inference_mode():
            torch.cuda.set_per_process_memory_fraction(
                config["torch_device_cap_bytes"] / torch.cuda.get_device_properties(0).total_memory)
            tokenizer, encoder = load_modernbert() if fallback else load_laya()
            model_loaded = True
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
            if error > 0.02 or not math.isfinite(error):
                raise RuntimeError("Native ID/embedding parity failed")
            alternate = ids.clone()
            alternate[:, 3] = reader.task_ids("eclipse")[0, 1]
            random = torch.Generator(device="cuda").manual_seed(config["seed"])
            vector_count = result["context"] - ids.shape[1]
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

            grouped = bank[:48].reshape(8, 6, 768)
            parents = torch.arange(8, device="cuda").repeat_interleave(6)
            selected, scores = reader.score_hierarchy(ids, grouped.mean(dim=1), bank[:48], parents, 18)
            verify_scores(scores, 18)
            if len(torch.unique(parents[selected])) != 3:
                raise ValueError("Hierarchical drill-down did not open three complete parents")
            result["forced_hierarchy"] = dict(parents=8, total_children=48, nominated_children=len(selected))

            smoke = read_json(HERE / "SMOKE.json")
            for name in PANELS:
                print(f"S0 corpus {name}", flush=True)
                panel = read_json(D2 / (name + ".json"))
                with np.load(RUN / (name + ".npz"), allow_pickle=False) as atlas:
                    means, assignments = atlas["means"], atlas["assignments"]
                codes = torch.from_numpy(means).to("cuda")
                times, lengths, opened = [], [], []
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                for task in smoke[name]["tasks"]:
                    current = panel["tasks"][task["index"]]
                    if current["id"] != task["id"] or identity(current["question"]) != task["question_sha256"]:
                        raise ValueError("SMOKE question drift")
                    ids = reader.task_ids(current["question"])
                    scores, seconds = timed(reader, ids, codes)
                    units = open_top_regions(scores, assignments, panel["units"], count=1)
                    if not units or any(not u["text"] or u["end"] - u["start"] != len(u["text"]) for u in units):
                        raise ValueError("Exact source handoff failed")
                    times.append(seconds)
                    lengths.append(ids.shape[1])
                    opened.append(len(units))
                result["corpora"][name] = dict(tasks=len(times), regions=len(means),
                    min_task_tokens=min(lengths), max_task_tokens=max(lengths), median_ms=statistics.median(times)*1000,
                    opened_units_min=min(opened), opened_units_max=max(opened),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
            result["passed"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        result["runner_wall_s"] = time.monotonic() - started
        receipt = "s0_results.json" if model_loaded or fallback else "s0_laya_load_attempt.json"
        write_json(HERE / receipt, result)
    Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text("ran " + str(HERE / "s0_results.json"), encoding="utf-8")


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
