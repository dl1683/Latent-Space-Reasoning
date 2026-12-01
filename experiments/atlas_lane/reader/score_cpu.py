"""Freeze and run D2-v4 S1 arithmetic under the normal CPU lock."""
from __future__ import annotations

import argparse
from pathlib import Path

import smoke
from reader import LAYA, S0_FREEZE


FREEZE = smoke.HERE / "S1_D2_V4_CPU_FREEZE.json"


def freeze():
    s0 = smoke.read_json(smoke.S0_RESULT)
    if not s0["passed"]:
        raise ValueError("S1 requires a passing S0 receipt")
    smoke.verify_freeze(S0_FREEZE, s0["freeze_sha256"])
    smoke.write_freeze(FREEZE, (Path(__file__), smoke.FREEZE, S0_FREEZE, smoke.S0_RESULT,
        LAYA / "tokenizer/tokenizer.json", LAYA / "tokenizer/tokenizer_config.json"),
        stage="S1 D2-v4 CPU controls")


def run(expected):
    frozen = smoke.verify_freeze(FREEZE, expected)
    smoke.cpu_guard(lambda: smoke.score(frozen["sha256"][smoke.FREEZE.name]), allow_gpu_overlap=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--freeze-sha")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.freeze_sha:
        run(args.freeze_sha)
    else:
        parser.error("run needs --freeze-sha")
