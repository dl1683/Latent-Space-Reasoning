"""The goldens, then one real transition and forgeries of it: (reason, forged value, path to it), each resealed."""
import dataclasses as dc, functools as ft, os, pathlib as pl, pytest
from atlas import working_state as ws, working_state_delta as wsd
GOLDEN = pl.Path(__file__).resolve().parents[3] / "_agent_bridge/contracts/lsr_working_state_delta_v1/golden_fixture"
HELD = {"claim_id": "c-u", "guard_kind": "g", "trigger_source_id": "a.md", "trigger_bbox": [0, 0, 1, 1],
        "score": 0.4, "threshold": 0.3, "action": "QUARANTINE_EXIT_TO_RAW"}
MOVED, LIVE, QUAR, REFS = "changed_source_ids", "surviving_claim_ids", "quarantined_claim_ids", "slot_binding_refs"
FORGERIES = [("field surviving_claim_ids", ["c-u", "c-u"], [LIVE]), ("changed_source_ids has", [], [MOVED, "x"]),
    ("field score", "1", [QUAR, 0, "score"]), ("field state_id", "", ["state_id"]), ("lineage", 5, ["to_epoch"]),
    ("npz_sha256", "0" * 64, ["tensors_npz", "file_sha256"]), ("invalid_changed_sources", ["a.md"], [MOVED, "added"]),
    ("assertion_leak", "x", ["tombstones", 0, "invalidation_reasons", 0, "assertion"]), ("invalid_schema", 1, ["x"]),
    ("bad_masks", [1], [REFS, 0, "protected_slot_indices"]), ("claim_reference", [HELD] * 2, [QUAR]),
    ("invalid_relpath", "..", ["tensors_npz", "relpath"]), ("invalid_source_id", ["../x"], [MOVED, "added"]),
    ("invalid_replay", 5, ["replay_boundary", "earliest_affected_slot"]), ("claim_reference", ["c-u", "c-a"], [LIVE])]
@pytest.mark.skipif(not GOLDEN.is_dir(), reason="the shared contract folder is not on this machine")
def test_published_goldens_verify():
    assert [wsd.verify_working_state_delta(p)["to_epoch"] for p in GOLDEN.glob("*.json")] == [1, 1]
def test_transition_publishes_in_order_and_every_forgery_fails_closed(tmp_path, monkeypatch, capsys):
    path, bind, out, null, root = (tmp_path / n for n in ("s.json", "b.json", "d.v1.json", "null.json", "corpus"))
    _ = root.mkdir(), null.write_text("null"), [(root / f"{name}.md").write_text("Limit is 5.") for name in "au"]
    log, error, before = [], ft.partial(pytest.raises, ws.WorkingStateError), ws.create_working_state(root)
    _ = [ws.commit_claim(before, root, topic=name, assertion="SENTINEL", claim_id=f"c-{name}", evidence_specs=[
        {"source_id": f"{name}.md", "line_start": 1, "line_end": 1}]) for name in "au"]
    old = ws.save_working_state(before, path) or (root / "a.md").write_text("Limit is 6.") and path.read_bytes()
    ref = dict(claim_id="c-a", source_id="a.md", layer_indices=[1], slot_ranges=[[4, 7]], protected_slot_indices=[0],
               model_digest=None, geometry_digest=None, source_sha256=before.corpus_manifest["a.md"]["file_sha256"])
    _, write = bind.write_bytes(wsd.canonical_json({"num_slots": 32, REFS: [ref], QUAR: [HELD]})), wsd._atomic_write
    monkeypatch.setattr(wsd, "_atomic_write", lambda p, data: log.append((p, path.read_bytes())) or write(p, data))
    cli = ["maintain", *map(str, ("--corpus", root, "--state", path, "--emit-delta", out, "--slot-bindings", bind))]
    alias = [rf"\\?\{out}", dot := f"{out}."] * (os.name == "nt")  # `out` is not on disk yet, so only spelling can tell
    for flag, bad in zip(["--slot", *["--emit-d"] * 2, *["--emit-n"] * 5], (null, path, bind, path, out, bind, *alias)):
        error(wsd.main, [*cli, flag, str(bad)]).match({null: "invalid_b", dot: "ambiguous"}.get(bad, "path_collision"))
    _ = [error(wsd.main, [*cli, f, str(root / "x")]).match("output_inside") for f in ("--st", "--emit-d", "--emit-n")]
    good, after = wsd.main(cli) or wsd.main(cli) or wsd.verify_working_state_delta(out), ws.load_working_state(path)
    npz = tmp_path / f"d.v1.{wsd.generation_id(after)[:16]}.{good['tensors_npz']['file_sha256'][:12]}.npz"
    assert after.epoch_id == 1 and b"SENTINEL" not in out.read_bytes() and log == [(npz, old), (out, old)]
    assert capsys.readouterr().out.count("UNCHANGED") == 1 and after.quarantines == [HELD | {"quarantined_at_epoch": 1}]
    (a, u), build = before.claims, ft.partial(wsd.build_working_state_delta, after, after.tombstones, num_slots=32,
                                              prior_state=before, delta_path=out, slot_binding_refs=good[REFS])
    _ = [error(build, **{k: v}).match(why) for why, k, v in (("path_coll", "reserved_paths", [npz]), ("quarantine_mis",
        QUAR, []), ("invalid_rep", "replay_boundary", 5), ("unbound", REFS, [good[REFS][0] | {"source_sha256": "0" *
        64}]), *(("parent_gen", "prior_state", dc.replace(p, claims=c, epoch_id=0, tombstones=[], quarantines=[])) for
        p, *c in ((after, a, u), (before, u), (before, a, u | HELD), (before, a | {"topic": 0}, u))))]
    assert build(num_slots=64)["tensors_npz"]["relpath"] != npz.name and wsd.verify_working_state_delta(out) == good
    _ = null.write_bytes(old), wsd.main([*cli, "--state", str(null), "--emit-d", f"{out}2", "--emit-n", f"{npz}2"])
    _ = build(npz_out_path=f"{npz}2"), error(build, npz_out_path=f"{npz}2", num_slots=64).match("npz_exists_different")
    _ = error(wsd._verify, good | {"to_epoch": 5}, tmp_path).match("payload"), wsd.verify_working_state_delta(f"{out}2")
    for reason, value, (*parents, key) in FORGERIES:
        ft.reduce(lambda node, part: node[part], parents, doc := wsd.verify_working_state_delta(out))[key] = value
        error(wsd._verify, doc | {"custody": wsd._custody(doc)}, tmp_path).match(reason)
