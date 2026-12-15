"""Post-read attribution for joint-world candidates; never a serving selector.

Pass the verified interval dictionaries from embedding_sentence_audit.grade
(or the row part of embedding_corpus_votes receipts), aligned to labels.
Name a fixed ordinary expanded-search baseline and all strong comparison
arms before inspecting candidate scores. No new reads or inference required.
All arms must have matched budgets and an identical source revision; the
caller must enforce that using the read ledger. This is not answer grading.
"""
from collections import Counter


def _intervals(items):
    out = tuple(items)
    for a, b in out:
        if type(a) is not int or type(b) is not int or not 0 <= a < b:
            raise ValueError("invalid byte interval")
    return tuple(sorted(out))


def _covers(reads, targets):
    for start, end in targets:
        for a, b in reads:
            if a > start:
                break
            start = max(start, b)
            if start >= end:
                break
        if start < end:
            return False
    return True


def audit_discovery(labels, receipts, changed, *, candidate, baseline, controls=()):
    """Count source-pair discovery, partial completion, and paired question wins.

    `conditional_*` means ordinary search fully read at least one unchanged
    required source but missed another unchanged source's labeled spans.
    `untouched` means no verified bytes from the source, not merely a missing
    sentence. `novel` is stricter than a win over each control: even pooling
    their verified intervals cannot cover the labels. The pooled control is
    a retrospective ceiling, not an executable budget-matched policy.
    Changed supports never count as hits; their questions remain in the full
    denominator. Conditional strata are fixed by the baseline, not candidate.
    """
    names = (baseline, *controls)
    if candidate in names or len(set(names)) != len(names):
        raise ValueError("candidate and comparator names must be distinct")
    changed = set(changed)
    counts = Counter({k: 0 for k in (
        "questions", "source_pairs", "changed_questions", "changed_pairs",
        "base_complete", "candidate_complete", "wins", "losses",
        "baseline_miss_questions", "conditional_questions", "conditional_wins",
        "base_missing_pairs", "base_untouched_pairs", "base_partial_pairs",
        "recovered_untouched", "recovered_partial", "lost_pairs",
        "novel_pairs", "novel_untouched_pairs", "all_controls_untouched_pairs",
        "candidate_off_support_bytes", "base_off_support_bytes")})
    for target, row in zip(labels, receipts, strict=True):
        if not target or any(n not in row for n in (*names, candidate)):
            raise ValueError("empty labels or missing comparison arm")
        gold = {s: _intervals(v) for s, v in target.items()}
        if any(not v for v in gold.values()):
            raise ValueError("empty source labels")
        reads = {n: {s: _intervals(v) for s, v in row[n].items()}
                 for n in (*names, candidate)}
        live = set(gold) - changed
        counts.update(questions=1, source_pairs=len(gold),
                      changed_questions=int(bool(set(gold) & changed)),
                      changed_pairs=len(set(gold) & changed))
        def hits(n):
            return {s for s in live if _covers(reads[n].get(s, ()), gold[s])}
        base, new = hits(baseline), hits(candidate)
        b_ok, n_ok = base == set(gold), new == set(gold)
        missing = live - base
        untouched = {s for s in missing if not reads[baseline].get(s)}
        conditional = bool(base and missing)
        counts.update(base_complete=int(b_ok), candidate_complete=int(n_ok),
                      wins=int(n_ok and not b_ok), losses=int(b_ok and not n_ok),
                      baseline_miss_questions=int(bool(missing)),
                      conditional_questions=int(conditional),
                      conditional_wins=int(conditional and n_ok),
                      base_missing_pairs=len(missing), base_untouched_pairs=len(untouched),
                      base_partial_pairs=len(missing - untouched),
                      recovered_untouched=len(new & untouched),
                      recovered_partial=len(new & (missing - untouched)),
                      lost_pairs=len(base - new))
        for s in missing:
            union = tuple(sorted(iv for n in names for iv in reads[n].get(s, ())))
            counts["all_controls_untouched_pairs"] += not union
            if s in new and not _covers(union, gold[s]):
                counts["novel_pairs"] += 1
                counts["novel_untouched_pairs"] += not union
        for n, key in ((candidate, "candidate_off_support_bytes"),
                       (baseline, "base_off_support_bytes")):
            counts[key] += sum(b - a for s, v in reads[n].items() if s not in gold for a, b in v)
    return dict(counts)
