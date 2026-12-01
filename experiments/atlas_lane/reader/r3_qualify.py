"""No-update GPU qualification of the round-3 training path (zero SGD, no optimizer).

Measures full-scale (1,275-region) forward+backward wall time and peak VRAM in both
scopes on the frozen study, runs the full-atlas canary, and proves the projector and
encoder are byte-unchanged afterwards. Engineering evidence for K3 and the VRAM
declaration only; it is outside the scored freeze chain and reads no SMOKE data.
"""
from __future__ import annotations

import argparse
import time

import torch

import r2_contract as c
import r3_model as m
import r3_run as run
import r3_train as t
import reader
import smoke


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-sha", required=True)
    ap.add_argument("--study-job", required=True)
    args = ap.parse_args()
    reader.claim_ok()
    cfg = c.verify(run.STUDY_FREEZE, args.study_sha)
    job = run.reservation(args.study_job, "qualify")      # study GPU cap (codex R3-7)
    out = run.OUT / f"r3-qualify-{args.study_job}.json"
    timer = run.watchdog(min(600, job["seconds"]), out, dict(stage="qualify", study_job=args.study_job))
    if out.exists():
        raise FileExistsError(out)
    result = dict(study_sha256=args.study_sha, training_tokens=0, optimizer_steps=0, passed=False)
    started = time.monotonic()
    try:
        with c.gpu_environment("atlas_r3_qualify"):
            study = t.Study(cfg)
            tok, encoder = reader.load_laya()
            encoder.eval().requires_grad_(False)
            pin = t.backbone_sha(encoder)
            import numpy as np
            with np.load(cfg["init"]) as init:
                projector = m.Projector(encoder.config.hidden_size, "cuda").load_init(init["weight"])
            before = {n: p.detach().clone() for n, p in projector.named_parameters()}
            name, i = next((n, i) for n, i in t.schedule(study.split) if study.worlds[n]["regions"] == 1275)
            ct, wi, target, _ = study.atlas(name, i)
            frame = c.frame(tok, encoder, study.worlds[name]["tasks"][i]["question"])
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            result["canary"] = m.canary(encoder, frame, projector, ct, wi)
            result["canary_s"] = time.monotonic() - start
            for scope in ("joint", "independent"):
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.monotonic()
                slots = m.slot_states(encoder, frame, m.codes(ct, wi), projector,
                                      independent=scope == "independent", recompute=True)
                loss = m.identity_loss(slots, target)
                loss.backward()
                torch.cuda.synchronize()
                grads = {n: float(p.grad.norm()) for n, p in projector.named_parameters()}
                if not all(np.isfinite(v) and v > 0 for v in grads.values()):
                    raise FloatingPointError(f"{scope}: unusable gradient {grads}")
                if any(p.grad is not None for p in encoder.parameters()):
                    raise ValueError("Encoder received a gradient")
                result[scope] = dict(regions=len(ct), loss=float(loss.detach()), grad_norms=grads,
                                     forward_backward_s=time.monotonic() - start,
                                     peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                     peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                     identity_at_init_on_this_train_atlas=m.identification(slots.detach(), target))
                projector.zero_grad(set_to_none=True)
            unchanged = all(torch.equal(p, before[n]) for n, p in projector.named_parameters())
            if not unchanged or t.backbone_sha(encoder) != pin:
                raise ValueError("Qualification changed a parameter")
            result.update(passed=True, parameters_unchanged=True)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        timer.cancel()
        result["wall_s"] = time.monotonic() - started
        t.atomic_json(out, result)
    c.announce(out)


if __name__ == "__main__":
    main()
