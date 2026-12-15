"""Read-only strict short-answer audit of native KV mechanism receipts.

Exact normalized match is a conservative diagnostic, not a semantic grader.
Historical receipt metrics remain unchanged. No model or corpus replay.
"""
from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Iterable


def normalize(answer: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", answer).casefold().split()).rstrip(".!? ")


def compare_memory_answers(manifest: Iterable[dict], *, memory_off: Iterable[dict],
                           memory_on: Iterable[dict], swapped: Iterable[dict] | None = None) -> dict:
    """Compare two free-generation runs on the same assigned short-answer pairs.

    Each manifest row has nonempty string case, version and target fields. Each
    output row uses the same IDs plus status (generated, fallback, abstained,
    aborted or missing). For generated answers, supply the full text in gen
    or merge the generate_from_bank result directly into the ID/status row.
    Pass capped generations as generated. Never truncate to the target length.
    The stop counts cover generated answers only. Legacy rows without a stop
    reason are reported as unrecorded, so missing telemetry cannot imply zero caps.
    Use separate calls for fixed-pointer and routed runs.

    The caller controls the intervention and verifies provenance. Counts alone
    cannot establish attribution. Only aggregates leave this function.
    pair_transitions[i][j] counts pairs with i correct versions off and j on.
    The primary totals count all assigned failures. both_generated separates
    answer changes from availability differences without replacing those totals.
    Optional joint counts use correctness bits in off, matched, swapped order.
    010 means only matched succeeds. 110 means swapping hurts an already
    correct baseline. Check all_generated before attributing either to content.
    """
    def key(row):
        ids = row.get("case"), row.get("version")
        if not all(isinstance(x, str) and x.strip() for x in ids):
            raise ValueError("expected nonempty string case and version IDs")
        return ids

    targets = {}
    pairs = {}
    for row in manifest:
        k = key(row)
        if k in targets:
            raise ValueError("duplicate assigned case/version")
        target = normalize(row["target"]) if isinstance(row.get("target"), str) else ""
        if not target:
            raise ValueError("expected a nonempty target")
        targets[k] = target
        pairs.setdefault(k[0], []).append(k)
    if not pairs or any(len(keys) != 2 or len({targets[k] for k in keys}) != 2
                        for keys in pairs.values()):
        raise ValueError("each case needs two distinct normalized targets")

    prefix_modes = set()

    def score(rows):
        outcomes = {}
        statuses = Counter()
        stops = Counter()
        generated = set()
        for row in rows:
            k = key(row)
            if k not in targets or k in outcomes:
                raise ValueError("unassigned or duplicate output case/version")
            status = row.get("status")
            if status not in ("generated", "fallback", "abstained", "aborted", "missing"):
                raise ValueError("unknown output status")
            statuses[status] += 1
            if status != "generated":
                outcomes[k] = False
                continue
            attached = row.get("prefix_attached")
            if "prefix_attached" in row and type(attached) is not bool:
                raise ValueError("expected boolean prefix_attached")
            if attached is not None and "memory_tokens" in row:
                n = row["memory_tokens"]
                if type(n) is not int or n < 0 or (n > 0) != attached:
                    raise ValueError("prefix flag disagrees with reported cache length")
            prefix_modes.add(attached)
            if len(prefix_modes) > 1:
                raise ValueError("compare one corpus prefix condition at a time")
            answer = row.get("text", row.get("gen"))
            if not isinstance(answer, str):
                raise ValueError("generated output requires full answer text")
            if "gen" in row and row["gen"] != answer:
                raise ValueError("conflicting generated answer fields")
            reason = row.get("stop_reason", "unrecorded")
            if reason not in ("stop_id", "token_limit", "newline", "unrecorded"):
                raise ValueError("unknown stop reason")
            stops[reason] += 1
            generated.add(k)
            outcomes[k] = normalize(answer) == targets[k]
        statuses["missing"] += len(targets) - len(outcomes)
        correct = {k for k, ok in outcomes.items() if ok}
        complete = {case for case, keys in pairs.items() if correct.issuperset(keys)}
        return correct, complete, dict(statuses), dict(stops), generated

    def compare(off, on, total):
        return {"assigned": total, "off_correct": len(off), "on_correct": len(on),
                "repairs": len(on - off), "regressions": len(off - on)}

    off, off_pairs, off_status, off_stops, off_generated = score(memory_off)
    on, on_pairs, on_status, on_stops, on_generated = score(memory_on)
    shared = off_generated & on_generated
    shared_pairs = {case for case, keys in pairs.items() if shared.issuperset(keys)}
    transitions = [[0] * 3 for _ in range(3)]
    for keys in pairs.values():
        transitions[len(off.intersection(keys))][len(on.intersection(keys))] += 1
    result = {"answers": compare(off, on, len(targets)),
            "pairs": compare(off_pairs, on_pairs, len(pairs)),
            "both_generated": {
                "answers": compare(off & shared, on & shared, len(shared)),
                "pairs": compare(off_pairs & shared_pairs, on_pairs & shared_pairs, len(shared_pairs)),
            },
            "pair_transitions": transitions,
            "off_status": off_status, "on_status": on_status,
            "off_stops": off_stops, "on_stops": on_stops}
    if swapped is not None:
        foreign, foreign_pairs, statuses, stops, generated = score(swapped)
        common = shared & generated
        common_pairs = {case for case, keys in pairs.items() if common.issuperset(keys)}

        def patterns(keys, baseline, matched, control):
            counts = Counter("".join("1" if k in arm else "0" for arm in (baseline, matched, control))
                             for k in keys)
            return {bits: counts[bits] for bits in (f"{i:03b}" for i in range(8))}

        result["swapped_status"], result["swapped_stops"] = statuses, stops
        result["off_matched_swapped"] = {
            "answers": patterns(targets, off, on, foreign),
            "pairs": patterns(pairs, off_pairs, on_pairs, foreign_pairs),
            "all_generated": {
                "answers": patterns(common, off, on, foreign),
                "pairs": patterns(common_pairs, off_pairs, on_pairs, foreign_pairs),
            },
        }
    if prefix_modes and None not in prefix_modes:
        result["prefix_attached"] = next(iter(prefix_modes))
    return result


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
