"""Render the frozen task-level development scores and cost receipts."""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median

from build_panels import OUT

NAMES = {
    "musique_eval80": "MuSiQue EVAL80",
    "dolphin_alex": "DolphinBench Alex",
    "loong_paper": "Loong paper development slice",
    "icici_rehearsal": "ICICI rehearsal",
}
ARM_NAMES = {
    "bge-cls": "BGE-small CLS",
    "snowflake-cls": "Snowflake Arctic Embed S CLS",
    "nomic-mean": "Nomic Embed Text v1.5 mean",
    "sonar-mean": "SONAR mean",
    "qwen06-last": "Qwen3-0.6B last",
    "qwen06-mean": "Qwen3-0.6B mean",
    "qwen17-last": "Qwen3-1.7B last",
    "qwen17-mean": "Qwen3-1.7B mean",
    "qwenembed-last": "Qwen3-Embedding-0.6B last",
    "heads-pre": "Qwen3-1.7B head keys pre-RoPE",
    "heads-offset128": "Qwen3-1.7B head keys +128",
    "rrf-bge-cls+qwenembed-last": "BGE + Qwen3-Embedding RRF",
    "rrf-bge-cls+heads-pre": "BGE + pre-RoPE RRF",
    "bm25-reference": "BM25 reference",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def p90(values):
    ordered = sorted(values)
    return ordered[math.ceil(0.9 * len(ordered)) - 1]


def tallies(tasks, stratum):
    measures = [t["strata"][stratum] for t in tasks if t["strata"][stratum]["n"]]
    denom = sum(r["n"] for r in measures)
    if not denom:
        return None
    hits = [sum(r["hits"][j] for r in measures) for j in range(3)]
    k100 = [r["k100"] for r in measures]
    return dict(n=denom, hits=hits, k100_median=median(k100), k100_p90=p90(k100),
                complete100=sum(k <= 100 for k in k100), tasks=len(measures))


def pct(chosen, denom):
    return 100 * chosen / denom if denom else 0


def stratum_cell(items):
    if not items:
        return "—"
    return "/".join(f"{pct(h, items['n']):.1f}" for h in items["hits"])


def tail_cell(items):
    return f"{items['k100_median']:g}/{items['k100_p90']}" if items else "—"


def dense_tables(results):
    for name, result in results.items():
        title = NAMES[name]
        predictions = result["rank_metrics"]
        print(f"### {title}\n")
        control = predictions["bm25-reference"]
        totals = [sum(r["strata"][kind]["n"] for r in control)
                  for kind in ("localized", "overlap", "zero", "source")]
        print(f"{len(control)} tasks, {result['units']:,} units. "
              f"Obligations for localized/overlap/zero/source scoring are "
              f"{'/'.join(map(str, totals))}.\n")
        print("| Encoder | Localized | Overlap | Zero overlap | Localized k100 p50/p90 | Zero k100 p50/p90 | Complete localized @100 | Source @100 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for arm, label in ARM_NAMES.items():
            if arm not in predictions:
                continue
            rows = predictions[arm]
            cells = {s: tallies(rows, s) for s in ("localized", "overlap", "zero", "source")}
            loc, source = cells["localized"], cells["source"]
            print(f"| {label} | {stratum_cell(loc)} | {stratum_cell(cells['overlap'])} | "
                  f"{stratum_cell(cells['zero'])} | {tail_cell(loc)} | {tail_cell(cells['zero'])} | "
                  f"{loc['complete100']}/{loc['tasks']} | {pct(source['hits'][2], source['n']):.1f} |")
        print()


def dense_costs(results):
    full = read(OUT / "icici-full-size.json")["units"]
    print("| Encoder | Units/s MuSiQue / Dolphin / Loong / ICICI | Peak alloc/reserve GB | FP16 GB/M units | Full ICICI hours | 256-token units |")
    print("|---|---:|---:|---:|---:|---:|")
    for arm, label in ARM_NAMES.items():
        metas = [results[k]["encoding"].get(arm) for k in NAMES]
        available = [m for m in metas if m]
        if not available:
            continue
        speeds = [str(round(m["units"] / m["seconds"])) if m else "—" for m in metas]
        peak = [max(m[key] for m in available) / 1e9 for key in ("peak_allocated", "peak_reserved")]
        icici = metas[-1]
        hours = f"{full * icici['seconds'] / icici['units'] / 3600:.2f}" if icici else "—"
        at_limit = sum(m["at_token_limit"] for m in available)
        print(f"| {label} | {' / '.join(speeds)} | {peak[0]:.2f}/{peak[1]:.2f} | "
              f"{2 * available[0]['doc_dims'] / 1000:.3f} | {hours} | {at_limit} |")


def sparse_table(results):
    print("| Panel | Gold with exact key / labelled | Hash recovered | Unit FPR | Key FPR | Exact → hash proposals | Sparse MB/M | Units/s |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, entry in results.items():
        sparse = entry["sparse"]
        rows = sparse["tasks"]
        stat = {key: sum(row[key] for row in rows) for key in rows[0] if key != "id"}
        fp, key_fp = stat["fp"], stat["key_fp"]
        n, key_n = fp + stat["tn"], key_fp + stat["key_tn"]
        print(f"| {NAMES[name]} | {stat['gold_keyed']}/{stat['gold']} | "
              f"{stat['hash_exact_gold']}/{stat['gold_keyed']} | {fp:,}/{n:,} ({pct(fp, n):.4f}%) | "
              f"{key_fp:,}/{key_n:,} ({pct(key_fp, key_n):.4f}%) | "
              f"{stat['exact_candidates']:,} → {stat['hashed_candidates']:,} | "
              f"{sparse['hashed_csr_bytes'] / sparse['units']:.2f} | {sparse['units_per_s']:,.0f} |")


if __name__ == "__main__":
    p1 = OUT / "p1-results.json"
    if p1.exists():
        dense = read(p1)
        dense_tables(dense)
        dense_costs(dense)
        print()
    sparse_table(read(OUT / "p5-results.json"))

