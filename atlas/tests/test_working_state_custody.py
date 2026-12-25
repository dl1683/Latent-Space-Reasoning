"""Quarantines outlive every save, edit and delta until a raw re-check; no read or cache grows past its cap."""
import copy, dataclasses as dc, functools as ft, json, pytest, sys, unittest.mock as um
from atlas import working_state as ws, working_state_delta as wsd
load, save, hold = ws.load_working_state, ws.save_working_state, ws.quarantine_claims
no = lambda why, call, *args, **kw: pytest.raises(ws.WorkingStateError, call, *args, **kw).match(why)
held = lambda name, **kw: {"claim_id": name, "guard_kind": "g", "trigger_source_id": "a", "trigger_bbox": [0, 0, 1, 1],
                           "score": 1, "threshold": 0.3, "action": "QUARANTINE_EXIT_TO_RAW", **kw}
def corpus(root):
    state = root.mkdir() or [(root / n).write_bytes(b"x\nCap: 5.\n") for n in "abcz"] and ws.create_working_state(root)
    return state, [ws.commit_claim(state, root, topic=n, assertion=f"SECRET-{n}", claim_id=n, scope_guards=[{
        "kind": "term_watch", "terms": ["ban"]}], evidence_specs=[dict(source_id=n, exact_quote="5.")]) for n in "abc"]
def test_quarantine_persists_until_a_raw_recheck(tmp_path):
    root, path, out, bind = (tmp_path / n for n in ("corpus", "s.json", "d.json", "b.json"))
    _ = save(state := corpus(root)[0], path), path.write_bytes(path.read_bytes().replace(b'"quarantines":[],', b""))
    clean, build, (qa, qb) = copy.deepcopy(state), wsd.build_working_state_delta, hold(state, [held("a"), held("b")])
    for why, key, bad in (("unknown|match", "claim_id", "?"), ("dup|match", "claim_id", "a"), ("score", "score", True),
            ("epoch", "quarantined_at_epoch", 1), ("score", "score", float("nan")), ("leak", "guard_kind", "Secret-C"),
            ("leak", "trigger_source_id", "SECRET-c"), ("secret_text", "guard_kind", "password:\nhunter2xyz")):
        new, fake = held("b") | {key: bad}, dc.replace(state, quarantines=[qa, qb | {key: bad}])  # edited once stored
        assert no(why, hold, clean, [held("a"), new]) and no(why, save, fake, path) and no(why, build, fake, [])
    assert clean == load(path) != state and state.quarantines == [qa, qb] and state.quarantines[0] is not qa
    no("bbox", build, state, [], quarantined_claim_ids=[held("a", trigger_bbox=(0, 0, 1, 1)), held("b")])
    _ = save(state, path), bind.write_text('{"x":1,"x":1}'), no("duplicate_key", wsd._load_bindings, bind)
    run = lambda *q: bind.write_text(json.dumps(dict(num_slots=8, slot_binding_refs=[], quarantined_claim_ids=q))) and (
        wsd.main(["maintain", *map(str, ("--corp", root, "--st", path, "--emit-d", out, "--sl", bind))])) or load(path)
    assert all(no("on_unch", run, q) for q in (held("c"), held("a", score=1.0))) and run(held("a")) == state
    assert not out.exists() and (root / "z").write_bytes(b"new") and no("already_quar", run, held("a", score=1.0))
    (a, *bc), qc = (after := run(held("a"), held("c"))).claims, held("c", quarantined_at_epoch=1)
    assert "SECRET" not in (md := ws.render_working_state_briefing(after)) and "VALID claims (0)" in md and "- [a] a" \
        " (quarantined at epoch 0" in md and json.loads(out.read_text())["quarantined_claim_ids"] == [*map(held, "abc")]
    for new, *q in ({"status": "VALID"}, qb, qc), ({}, qa | {"score": 1.0}, qb, qc), ({}, qa, qb, qa | held("c")):
        no("parent_gen", wsd._check_parent, state, dc.replace(after, quarantines=q, claims=[a | new, *bc]), [])
    recheck = ft.partial(ws.recertify_quarantined_claim, corpus_root=root, claim_id="a", raw_verified=True)
    (fake := copy.deepcopy(after)).claims[0]["evidence_deps"][0]["span_sha256"] = "0" * 64
    assert no("raw_ver", recheck, after, raw_verified=1) and no("evidence", recheck, fake) and qa in after.quarantines
    assert recheck(after)["status"] == "VALID" and after.quarantines == [qb, qc] and (root / "b").write_bytes(b"new")
    _ = no("stale_manif", recheck, after, claim_id="b"), ws.maintain_working_state(after, root)
    assert after.quarantines == [qc] and wsd.generation_id(after) != wsd.generation_id(dc.replace(after, quarantines=0))
def test_reads_and_cache_stay_under_their_caps(tmp_path, monkeypatch):
    root, scan, patch = tmp_path / "corpus", ws.scan_corpus, ft.partial(monkeypatch.setattr, ws, raising=False)
    (state, _), big, _ = corpus(root), root / "a", patch("MAX_RAW_READ_BYTES", 64)
    d, grown = ws._Delta(root, {}, state.corpus_manifest), um.mock_open(read_data=b"y" * 65)
    for cap, name in [(150, n) for n in "abczab"] + [(40, "c")]:  # evicts, then reloads; no text fits in 40
        assert patch("MAX_DELTA_CACHE_BYTES", cap) or d.text(name) == "x cap: 5." and cap >= d.cached_bytes == sum(
            map(sys.getsizeof, d._texts.values())) + sum(len(r[None]) for r in d._regions.values())
    assert patch("open", grown) or big.write_bytes(b"y" * 65) and all(no("source_oversized", ws._load_regions, root, n,
        state.corpus_manifest[n] | {"byte_len": size}) for n, size in (("a", 10), ("b", 65))) and not grown.called
    patch("scan_corpus", lambda r: (patch("open", open), scan(r), patch("open", grown))[1])  # grown once sized
    assert [[*map(str(big.write_bytes(b) and ws.maintain_working_state(copy.deepcopy(state), root)).count, ("oversized",
        "unverifiable"))] for b in (b"new", b"y" * 65)] == [[1, 2]] * 2 and grown().read.mock_calls == [um.call(65)] * 2
