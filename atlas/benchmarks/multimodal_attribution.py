"""Offline descriptive attribution for completed grade_bank rows. No inference."""
import csv
from pathlib import Path


def _bit(row, key):
    value = row[key]
    if str(value) not in ("0", "1"):
        raise ValueError(f"expected a binary {key}")
    return int(value)


def contributions(row):
    """Mean marginal changes across the two ways to replace the isolated choices."""
    jt, ji, it, ii = (_bit(row, k) for k in
                      ("joint_text", "joint_image", "isolated_text", "isolated_image"))
    if (_bit(row, "joint") != jt*ji or _bit(row, "isolated") != it*ii
            or str(row["delta"]) != str(jt*ji - it*ii)):
        raise ValueError("inconsistent full hits")
    return (jt-it)*(ii+ji)/2, (ji-ii)*(it+jt)/2


def _summarize(rows):
    text, image = zip(*(contributions(r) for r in rows))
    n = len(rows)
    deltas = [int(r["delta"]) for r in rows]
    return dict(questions=n, joint=sum(_bit(r, "joint") for r in rows),
                isolated=sum(_bit(r, "isolated") for r in rows),
                gains=deltas.count(1), losses=deltas.count(-1),
                full_rate_change=sum(deltas)/n, text_contribution=sum(text)/n,
                image_contribution=sum(image)/n,
                opposing_changes=sum(t*i < 0 for t, i in zip(text, image)))


def report(rows):
    """Require both complete conditions and join against the frozen panel."""
    with Path(__file__).with_name("native_multimodal_controls.csv").open(
            encoding="utf-8", newline="") as stream:
        controls = {(r["bank"], r["question"]): r for r in csv.DictReader(stream)}
    expected = {(c, *key) for c in ("hidden", "visible") for key in controls}
    groups = {"hidden": [], "visible": []}
    for row in rows:
        condition = row["condition"]
        key = row["bank"], str(row["question"])
        marker = (condition, *key)
        if marker not in expected:
            raise ValueError("duplicate or unknown result")
        expected.remove(marker)
        control = controls[key]
        if any(str(row[k]) != control[k] for k in
               ("question_sha256", "disjoint", "follow_first", "follow", "linked")):
            raise ValueError("result disagrees with frozen controls")
        groups[condition].append(row)
    if expected or len(controls) != 24:
        raise ValueError("expected a complete paired panel")
    return {c: dict(all_banks=_summarize(group),
                    unique_support=_summarize([r for r in group if _bit(r, "disjoint")]),
                    failed_follow_leads=_summarize([r for r in group if not _bit(r, "follow_first")]))
            for c, group in groups.items()}


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(report(csv.DictReader(sys.stdin)), indent=2))
