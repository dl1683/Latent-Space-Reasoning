"""Order sensitivity of the frozen 8B facet traces. No model or policy fitting."""
import json

from atlas.benchmarks.embedding_sentence_audit import annotations, covered
from atlas.benchmarks.native_facet_panel import panels


def _count(label, opened):
    return sum(covered([(a, b) for k, a, b in opened if k == key], left, right)
               for key, spans in label.items() for left, right in spans)


def compare(active, row, label, cap):
    """Compare the first decision after the shared two-read prefix, in canonical order."""
    active = [tuple(p) for p in active]
    index = {p: i for i, p in enumerate(active)}
    if len(index) != len(active) or len(index) < 3 or list(index) != sorted(index):
        raise ValueError("invalid canonical pointer order")
    prefix = list(map(tuple, row["linked"][:2]))
    if len(prefix) != 2 or cap not in (3, 4):
        raise ValueError("expected two initial reads and a supported budget")
    remaining = cap*512 - sum(b-a for _, a, b in prefix)
    eligible = [i for i, p in enumerate(active) if p not in prefix and p[2]-p[1] <= remaining]
    sentences = sum(map(len, label.values()))
    result = dict(spans=len(active), eligible=len(eligible), prefix_sentences=_count(label, prefix))
    result["prefix_full"] = int(result["prefix_sentences"] == sentences)
    for name in ("joint_forward", "joint_reverse", "separate_forward", "separate_reverse",
                 "joint", "separate", "linked"):
        reads = list(map(tuple, row[name]))
        if (reads[:2] != prefix or len(reads) > cap or len(set(map(tuple, reads))) != len(reads)
                or any(tuple(p) not in index for p in reads)
                or sum(b-a for _, a, b in reads) > cap*512):
            raise ValueError("mismatched prefix or invalid read trace")
        position = index[tuple(reads[2])] if len(reads) > 2 else -1
        if name != "linked" and ((position < 0) != (not eligible)):
            raise ValueError("inconsistent third read availability")
        result[name+"_position"] = position
        result[name+"_third"] = _count(label, reads[:3]) - result["prefix_sentences"]
        result[name+"_sentences"] = _count(label, reads)
        result[name+"_full"] = int(result[name+"_sentences"] == sentences)
    return result


def summarize(rows, cap):
    """Use one cap at a time. Positive displacement favors earlier serialized spans."""
    selected = [r for r in rows if r["cap"] == cap and r["eligible"]]
    if not selected:
        raise ValueError("no eligible decisions")
    result = dict(eligible=len(selected))
    for arm in ("joint", "separate"):
        shifts = {}
        earlier = later = changed_full = changed_third = 0
        for r in selected:
            delta = r[arm+"_reverse_position"] - r[arm+"_forward_position"]
            shifts.setdefault(r["bank"], []).append(delta / (r["spans"]-1))
            earlier += delta > 0
            later += delta < 0
            changed_full += r[arm+"_forward_full"] != r[arm+"_reverse_full"]
            changed_third += r[arm+"_forward_third"] != r[arm+"_reverse_third"]
        result[arm] = dict(earlier=earlier, later=later, same=len(selected)-earlier-later,
                           displacement=sum(map(sum, shifts.values())) / len(selected),
                           earlier_banks=sum(sum(v) > 0 for v in shifts.values()),
                           changed_full=changed_full, changed_third=changed_third)
    return result


def audit(wiki, musique, tokenizer, folder):
    banks = [bank for flag in (False, True)
             for bank in panels(wiki, musique, tokenizer, unlinked=flag)]
    labels = annotations(wiki, [case for _, cases, _ in banks for case in cases])
    results = []
    for i, (data, cases, pin) in enumerate(banks):
        trace = json.loads((folder / (pin+".json")).read_text(encoding="utf-8"))
        active = trace["audit"]["active"]
        if (trace["pin"] != pin or trace["stats"]["spans"] != len(active)
                or {k for k, _, _ in active} != data.keys()
                or any(not 0 <= a < b <= len(data[k]) for k, a, b in active)):
            raise ValueError("wrong inventory")
        for cap in (3, 4):
            for q, (row, label) in enumerate(zip(trace["rows"][str(cap)], labels[2*i:2*i+2], strict=True)):
                results.append(dict(bank=i+1, question=q, cap=cap,
                                    **compare(active, row, label, cap)))
    return results
