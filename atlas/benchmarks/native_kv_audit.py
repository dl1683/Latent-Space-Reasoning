"""Read-only strict short-answer audit of native KV mechanism receipts.

Exact normalized match is a conservative diagnostic, not a semantic grader.
Historical receipt metrics remain unchanged. No model or corpus replay.
"""
from __future__ import annotations

import unicodedata


def normalize(answer: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", answer).casefold().split()).rstrip(".!? ")


def audit_arm(rows: dict, answers: list[tuple[str, str]]) -> dict:
    """Audit both counterfactual versions; answers are ordered (a, b) per case."""
    n = len(answers)
    if not n or set(rows) != {"0", "1"}:
        raise ValueError("expected both variants and a nonempty case list")
    strict = {}
    inflated = []
    changed = 0
    for v in (0, 1):
        variant = rows[str(v)]
        ids = [row["case"] for row in variant]
        if sorted(ids) != list(range(n)):
            raise ValueError("missing, duplicate, or unexpected case")
        for row in variant:
            i = row["case"]
            if row["gen_correct"] is None:
                raise ValueError("free-generation rows required")
            target = normalize(answers[i][(i + v) % 2])
            gen = normalize(row["gen"])
            ok = gen == target
            strict[v, i] = (ok, gen)
            if row["gen_correct"] and not ok:
                inflated.append((v, i))
    for i in range(n):
        changed += strict[0, i][1] != strict[1, i][1]
    return {
        "strict_correct": sum(ok for ok, _ in strict.values()),
        "denominator": 2 * n,
        "strict_both_variants_correct": sum(strict[0, i][0] and strict[1, i][0] for i in range(n)),
        "pair_denominator": n,
        "changed_generation_pairs": changed,
        "substring_only_cases": inflated,
    }


def audit_withdrawn(rows: list[dict], answers: list[tuple[str, str]], *, unknown: tuple[str, ...] = ("unknown",)) -> dict:
    """Audit generations after the answer-bearing units were withdrawn (truth = unknown).

    One row per case. Strict abstention = normalized text equals an `unknown` phrase;
    `leaked_cases` emitted either counterfactual answer (stale or hallucinated fact).
    """
    n = len(answers)
    if not n or sorted(row["case"] for row in rows) != list(range(n)):
        raise ValueError("missing, duplicate, or unexpected case")
    abstain = {normalize(u) for u in unknown}
    leaked = []
    ok = 0
    for row in rows:
        gen = normalize(row["gen"])
        ok += gen in abstain
        if any(normalize(a) in gen for a in answers[row["case"]] if normalize(a)):
            leaked.append(row["case"])
    return {"strict_unknown": ok, "denominator": n, "leaked_cases": sorted(leaked)}


def main() -> None:
    import argparse
    import json
    from pathlib import Path
    from atlas.benchmarks.native_kv_corpus_pilot import CASES

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    args = p.parse_args()
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    answers = [(case[4], case[5]) for case in CASES]
    audits = {name: audit_arm(arm["rows"], answers)
              for name, arm in receipt["arms"].items() if name.startswith("free-gen/")}
    if not audits:
        raise ValueError("no free-generation arms")
    print(json.dumps(audits, indent=2))


if __name__ == "__main__":
    main()
