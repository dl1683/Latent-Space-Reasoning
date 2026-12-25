"""Load-bearing checks for `atlas.working_state_delta`: the goldens, then one real transition and forgeries of it."""
import functools, os, pathlib as pl, pytest
from atlas import working_state as ws, working_state_delta as wsd
GOLDEN = pl.Path(__file__).resolve().parents[3] / "_agent_bridge/contracts/lsr_working_state_delta_v1/golden_fixture"
HELD = {"claim_id": "c-u", "guard_kind": "g", "trigger_source_id": "a.md", "trigger_bbox": [0, 0, 1, 1],
        "score": 0.4, "threshold": 0.3, "action": "QUARANTINE_EXIT_TO_RAW"}
MOVED, LIVE, QUAR, REFS = "changed_source_ids", "surviving_claim_ids", "quarantined_claim_ids", "slot_binding_refs"
FORGERIES = [  # (expected reason, forged value, path to it); each is resealed, so only the named rule rejects it
    ("assertion_leak", "x", ["tombstones", 0, "invalidation_reasons", 0, "assertion"]), ("invalid_schema", 1, ["x"]),
    ("invalid_replay", 5, ["replay_boundary", "earliest_affected_slot"]), ("field state_id", "", ["state_id"]),
    ("bad_masks", [1], [REFS, 0, "protected_slot_indices"]), ("invalid_relpath", "..", ["tensors_npz", "relpath"]),
    ("npz_sha256", "0" * 64, ["tensors_npz", "file_sha256"]), ("invalid_source_id", ["../x"], [MOVED, "added"]),
    ("changed_source_ids has", [], [MOVED, "x"]), ("invalid_changed_sources", ["a.md"], [MOVED, "added"]),
    ("claim_reference", ["c-u", "c-a"], [LIVE]), ("field surviving_claim_ids", ["c-u", "c-u"], [LIVE]),
    ("claim_reference", [HELD] * 2, [QUAR]), ("field score", "1", [QUAR, 0, "score"]), ("lineage", 5, ["to_epoch"])]
@pytest.mark.skipif(not GOLDEN.is_dir(), reason="the shared contract folder is not on this machine")
def test_published_goldens_verify():
    assert [wsd.verify_working_state_delta(p)["to_epoch"] for p in GOLDEN.glob("*.json")] == [1, 1]
def test_transition_publishes_in_order_and_every_forgery_fails_closed(tmp_path, monkeypatch, capsys):
    path, bind, out, null, root = (tmp_path / n for n in ("s.json", "b.json", "d.v1.json", "null.json", "corpus"))
    log, write, error = [], wsd._atomic_write, functools.partial(pytest.raises, ws.WorkingStateError)
    _ = root.mkdir(), null.write_text("null"), [(root / f"{name}.md").write_text("Limit is 5.") for name in "au"]
    before = ws.create_working_state(root)
    _ = [ws.commit_claim(before, root, topic=name, assertion="SENTINEL", claim_id=f"c-{name}", evidence_specs=[
        {"source_id": f"{name}.md", "line_start": 1, "line_end": 1}]) for name in "au"]
    old = ws.save_working_state(before, path) or (root / "a.md").write_text("Limit is 6.") and path.read_bytes()
    ref = dict(claim_id="c-a", source_id="a.md", layer_indices=[1], slot_ranges=[[4, 7]], protected_slot_indices=[0],
               model_digest=None, geometry_digest=None, source_sha256=before.corpus_manifest["a.md"]["file_sha256"])
    bind.write_bytes(wsd.canonical_json({"num_slots": 32, REFS: [ref], QUAR: [HELD]}))
    monkeypatch.setattr(wsd, "_atomic_write", lambda p, data: log.append((p, path.read_bytes())) or write(p, data))
    cli = ["maintain", *map(str, ("--corpus", root, "--state", path, "--emit-delta", out, "--slot-bindings", bind))]
    alias = [rf"\\?\{out}", dot := f"{out}."] * (os.name == "nt")  # `out` is not on disk yet, so only spelling can tell
    for flag, bad in zip(["--slot", *["--emit-d"] * 2, *["--emit-n"] * 5], (null, path, bind, path, out, bind, *alias)):
        error(wsd.main, [*cli, flag, str(bad)]).match({null: "invalid_b", dot: "ambiguous"}.get(bad, "path_collision"))
    _ = [error(wsd.main, [*cli, f, str(root / "x")]).match("output_inside") for f in ("--st", "--emit-d", "--emit-n")]
    good, after = wsd.main(cli) or wsd.main(cli) or wsd.verify_working_state_delta(out), ws.load_working_state(path)
    npz = tmp_path / f"d.v1.{wsd.generation_id(after)[:16]}.{good['tensors_npz']['file_sha256'][:12]}.npz"
    assert after.epoch_id == 1 and b"SENTINEL" not in out.read_bytes() and log == [(npz, old), (out, old)]
    assert capsys.readouterr().out.count("UNCHANGED") == 1  # the second run: external outputs never churn the corpus
    build = functools.partial(wsd.build_working_state_delta, after, after.tombstones, prior_state=before, num_slots=32,
                              delta_path=out, slot_binding_refs=good[REFS])
    error(build, slot_binding_refs=[good[REFS][0] | {"source_sha256": "0" * 64}]).match("unbound_or_stale")
    _ = error(build, replay_boundary=5).match("invalid_replay"), error(build, reserved_paths=[npz]).match("path_coll")
    assert build(num_slots=64)["tensors_npz"]["relpath"] != npz.name and wsd.verify_working_state_delta(out) == good
    _ = null.write_bytes(old), wsd.main([*cli, "--state", str(null), "--emit-d", f"{out}2", "--emit-n", f"{npz}2"])
    error(wsd._verify, {**good, "state_id": "x"}, tmp_path).match("payload_sha256")
    for reason, value, (*parents, key) in FORGERIES:
        doc = wsd.verify_working_state_delta(out)
        functools.reduce(lambda node, part: node[part], parents, doc)[key] = value
        error(wsd._verify, doc | {"custody": wsd._custody(doc)}, tmp_path).match(reason)
