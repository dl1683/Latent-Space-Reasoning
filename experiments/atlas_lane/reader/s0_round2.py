"""Freeze or run queue-only D2-v4 S0 for the bound single-slot reader."""
from __future__ import annotations

import argparse
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

import r2_contract as c
from astra.tools.thermal_guard import thermal_pace
import reader
import smoke

DEFAULT = c.ROOT / "S0_D2_V4_R2_FREEZE.json"


def run(manifest, digest):
    frozen = c.verify(manifest, digest)
    if frozen["stage"] != "s0":
        raise ValueError("S0 stage mismatch")
    output = c.attempt_result("s0", digest)
    if output.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    result = dict(passed=False, freeze_sha256=digest, training_tokens=0, corpora={})
    try:
        with c.gpu_environment("atlas_s0_r2"), torch.inference_mode():
            tokenizer, encoder = reader.load_laya()
            rows = smoke.read_json(smoke.SMOKE)
            base = reader.AtlasReader(tokenizer, encoder, c.SEED)
            ids = base.task_ids("Find every passage that establishes who approved the revision.")
            embedding = encoder.get_input_embeddings()
            native = encoder(input_ids=ids).last_hidden_state
            soft = encoder(inputs_embeds=embedding(ids)).last_hidden_state
            error = float((native.float() - soft.float()).abs().max())
            if not math.isfinite(error) or error > 0.02:
                raise ValueError("Native ID/embedding parity failed")
            result.update(id_embedding_max_abs=error, source_canaries=reader.verify_source_canaries(),
                          context=encoder.config.max_position_embeddings, attention=encoder.config._attn_implementation,
                          device=torch.cuda.get_device_name(), model_load_wall_s=time.monotonic()-started)

            prefix, suffix = base.embed_frame(ids)
            zeros = lambda x: torch.zeros_like(x)
            def score(centroids, witnesses, independent):
                numeric = c.bind(centroids, witnesses)
                projected = base.projector(numeric.to(prefix.dtype))
                states = c.scoped_features(encoder, prefix, numeric, suffix, projected, zeros(projected),
                                           independent=independent)
                return base.head(states.to(prefix.dtype)).flatten().float()

            generator = torch.Generator(device="cuda").manual_seed(c.SEED)
            bank = torch.nn.functional.normalize(torch.randn(4096, 768, device="cuda", generator=generator))
            result["canaries"] = {kind: c.canary(encoder, prefix, suffix, score, bank[:256], extra) for kind, extra
                                  in (("centroid", None), ("bound_witness", bank[256:512]))}
            for name in smoke.PANELS:
                panel, vectors, queries = smoke.input_panel(name)
                with np.load(smoke.RUN / f"{name}.npz", allow_pickle=False) as atlas:
                    means, assign = smoke.normalized(atlas["means"]), atlas["assignments"]
                codes = torch.from_numpy(means).to("cuda")
                timing, costs = [], []
                for entry in rows[name]["tasks"]:
                    task = panel["tasks"][entry["index"]]
                    if task["id"] != entry["id"] or smoke.identity(task["question"]) != entry["question_sha256"]:
                        raise ValueError("Task roster changed")
                    prefix, suffix = c.frame(tokenizer, encoder, task["question"])
                    similarity = queries[entry["index"]] @ vectors.T
                    witness = reader.witness_indices(similarity, assign, len(means))
                    torch.cuda.synchronize()
                    begin = time.monotonic()
                    scores = score(codes, torch.from_numpy(vectors[witness]).to("cuda"), False)
                    reader.verify_scores(scores, len(means))
                    timing.append(time.monotonic() - begin)
                    smoke.verify_candidates(panel, witness[[int(scores.argmax())]], tokenizer, costs)
                result["corpora"][name] = dict(regions=len(means), tasks=len(timing),
                    median_ms=1e3*statistics.median(timing), verified_opens=len(costs), unit_bytes=sum(x[1] for x in costs))
                print(name, result["corpora"][name], flush=True)
                thermal_pace(target_c=82)
            result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            result["passed"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        result["wall_s"] = time.monotonic() - started
        smoke.write_json(output, result)
    c.announce(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "verify", "run"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT)
    parser.add_argument("--freeze-sha")
    args = parser.parse_args()
    if args.stage == "freeze":
        smoke.check_hash(reader.LAYA / "model.safetensors", reader.WEIGHT_SHA)
        c.freeze(args.manifest, (Path(__file__), *c.local_files(), *c.data_files(), *c.model_files(),
                                *c.runtime_files()), stage="s0", seed=c.SEED)
    elif not args.freeze_sha:
        parser.error("verification requires an explicit freeze hash")
    elif args.stage == "verify":
        c.verify(args.manifest, args.freeze_sha)
    else:
        run(args.manifest, args.freeze_sha)


if __name__ == "__main__":
    main()

