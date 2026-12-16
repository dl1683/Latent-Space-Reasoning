import pytest

from atlas.benchmarks.embedding_gap_panel import _gap, evaluate
from atlas.benchmarks.embedding_unlinked_panel import _mentions, _reason


def test_whole_support_must_have_no_overlap_including_title():
    record = dict(question="Find ALPHA?", context=dict(title=["Alpha", "Beta"],
                  sentences=[["First"], ["Second"]]), supporting_facts=dict(title=["Alpha", "Beta"]))
    assert _gap(record)
    record["context"]["sentences"][1].append("Also Alpha.")
    assert not _gap(record)
    record["context"]["sentences"][1].pop()
    record["context"]["title"][1] = "Alpha"
    assert not _gap(record)


def test_direct_connection_is_distinct_from_successful_read():
    data = {str(i): b"apple unrelated" for i in range(8)}
    data.update(lead=b"North Field\napple apple apple South Park",
                gap=b"South Park\nOther evidence.")
    connected, = evaluate(data, [("apple", {"lead", "gap"})])
    assert connected["gaps"] == connected["connected"] == 1
    assert not connected["bm25_gaps"] and connected["linked_gaps"] == 1
    assert connected["linked"] and not connected["bm25"]
    data["gap"] += b"x"*4096
    over, = evaluate(data, [("apple", {"lead", "gap"})])
    assert over["connected"] and not over["linked_gaps"] and not over["affordable"]
    with pytest.raises(ValueError, match="zero-overlap"):
        evaluate(data, [("apple", {"lead"})])


def test_support_heading_screen_in_both_directions():
    assert _mentions("North Field (film)", "A North-Field story")
    assert _mentions("Omega", "From OMEGA.")
    assert not _mentions("Omega", "Omegas")
    gap = ("North Field (film)", "Remote clue")
    assert _reason("apple", [("Origin", "Apple harvest"), gap]) == "eligible"
    assert _reason("apple", [("Origin", "Apple North Field"), gap]) == "mention"
    assert _reason("apple", [("Remote", "Apple harvest"), gap]) == "mention"
    assert _reason("apple", [("Origin", "Apple"), ("APPLE", "Remote")]) == "overlap"


def test_feedback_seeds_only_from_verified_lead():
    data = {f"other{i}": b"apple unrelated" for i in range(10)}
    data.update(lead=b"Apple\napple apple apple aurora", gap=b"Winter\naurora")
    row, = evaluate(data, [("apple", {"lead", "gap"})], feedback=True)
    assert row["feedback_positive"] == row["feedback_gaps"] == row["feedback"] == 1
    assert row["feedback_opens"] == 8 and not row["any_heading"]
    assert row["bm25_gaps"] == row["linked_gaps"] == 0


def test_shared_feedback_skips_terms_confined_to_the_lead():
    data = {f"other{i}": b"apple unrelated" for i in range(12)}
    data.update(lead=b"apple apple apple aaa bbb ccc aurora", gap=b"Winter\naurora")
    row, = evaluate(data, [("apple", {"lead", "gap"})], feedback=True, audit=True)
    assert row["extra"] == 3 and row["shared_extra"] == 0
    assert row["feedback_positive"] == 0
    assert row["shared_positive"] == row["passage_positive"] == row["passage"] == 1
    assert row["passage_opens"] == 8


def test_containment_in_either_direction_and_short_exact_match():
    from atlas.benchmarks.embedding_unlinked_panel import collisions

    base = {"a": b"A\none two three four five", "b": b"B\nshort phrase"}
    added = {"x": b"X\nzero one two three four five six",
             "y": b" b \nSHORT phrase!", "z": b"Z\nshort phrase extended"}
    assert list(collisions(base, added)) == [
        ("a", "x", False, False, True), ("b", "y", True, False, True)]
    assert list(collisions(added, base)) == [
        ("x", "a", False, False, True), ("y", "b", True, False, True)]


def test_follow_input_and_budget_use_verified_natural_lead():
    from atlas.benchmarks.embedding_unlinked_panel import verified_leads
    from atlas.benchmarks.verified_opens import follow_prompt

    data = {"b": b"apple", "a": b"apple", "c": b"winter"}
    for receipt, ledger, prompt in verified_leads(data, ["apple", "apple"]):
        assert receipt["id"] == "a" and receipt["bytes"] == 5
        assert ledger.verified == ledger.calls == 1 and ledger.bytes_read == 5
        assert prompt == follow_prompt("apple", data["a"])
        assert ledger.open("b", 0, 5, receipt["sha256"]) == b"apple"


def test_bridge_audit_separates_new_competitors_and_uses_only_verified_feedback():
    from atlas.benchmarks.embedding_gap_panel import bridge_audit

    reference = {"lead": b"Start\napple apple aurora", "gap": b"End\naurora"}
    bank = dict(reference, extra=b"Elsewhere\naurora aurora aurora")
    cases = [("apple", {"lead", "gap"})]

    def scores(keys, question, key, raw):
        assert question == "apple" and key == "lead" and raw == reference["lead"]
        return [float(k == "gap") for k in keys]

    rows = {r["method"]: r for r in bridge_audit(bank, cases, scorers={"control": scores},
                                                  reference=reference)}
    assert rows["passage"]["same_lead"] == 1
    assert rows["passage"]["gap_rank"] == 2 and rows["passage"]["added_ahead"] == 1
    assert rows["control"]["gap_rank"] == 1 and rows["control"]["full"] == 1
    assert rows["bm25"]["tied"] == 2 and rows["bm25"]["gap_positive"] == 0
    for r in rows.values():
        assert r["opens"] == 3 and r["off"] == len(bank["extra"])
        assert r["spent"] == sum(map(len, bank.values()))
    with pytest.raises(ValueError, match="unchanged subset"):
        list(bridge_audit(bank, cases, reference={"gap": b"changed"}))
    with pytest.raises(ValueError, match="invalid bridge scores"):
        list(bridge_audit(bank, cases, scorers={"control": lambda *_: [float("nan")]*3}))
