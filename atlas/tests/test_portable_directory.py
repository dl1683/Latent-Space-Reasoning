from hashlib import sha256
import json
import subprocess
import sys

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from atlas.benchmarks.portable_directory import Directory, build


def test_collection_shift_excludes_only_the_current_target_and_keeps_costs():
    from atlas.benchmarks.portable_directory_replay import collection_shift, transfer

    rows = np.eye(4, 4096, dtype=np.float32)
    prose = {"text": ([b"one", b"two"], rows[:2], None, rows[:1], [{0}])}
    code = ([b"alpha", b"beta"], rows[2:], None, rows[2:] + .25*rows[2:][::-1], [{0}, {1}])
    shifted = collection_shift(prose, code)
    assert [r["routed_code"] for r in shifted] == [0, 0, 1, 1, 1, 1]
    assert [r["exact_cosine"] for r in shifted] == pytest.approx(
        [0, 0, *([1/np.sqrt(1.0625)]*2), *([.25/np.sqrt(1.0625)]*2)])
    with pytest.raises(ValueError, match="source bytes"):
        transfer(prose, code, {"key"})
    _, results = transfer(prose, code, {b"beta"})
    assert [r["links_full"] for r in results] == [1, 1, 0]
    assert results[-1]["links_off"] == results[-1]["links_bytes"] > 0


def test_fixed_sign_control_same_groups_and_source_independent_scores():
    from atlas.benchmarks.portable_directory import build_additive

    rows = np.random.default_rng(32).normal(size=(91, 4096)).astype(np.float32)
    keys = list(map(str, range(91)))
    graph = csr_matrix((91, 91))
    args = dict(bank_digest="a"*64, row_keys=keys)
    blob, pin = build_additive(rows, graph, **args)
    learned = Directory(blob, digest=pin, bank_digest="a"*64)
    blob, pin = build_additive(rows, graph, **args, fixed=True)
    fixed = Directory(blob, digest=pin, bank_digest="a"*64)
    assert np.array_equal(fixed.codes, learned.codes)
    assert fixed.sums is fixed.mean is None
    assert not np.array_equal(learned.tables, fixed.tables)
    trimmed = fixed.revise({}, csr_matrix((50, 50)), removed=keys[50:], prior_keys=keys,
                           row_keys=keys[:50], bank_digest="b"*64)
    assert trimmed == build_additive(rows[:50], csr_matrix((50, 50)), row_keys=keys[:50],
                                     bank_digest="b"*64, fixed=True)
    subset = Directory(trimmed[0], digest=trimmed[1], bank_digest="b"*64)
    assert subset.order(rows[0]).tolist() == [i for i in fixed.order(rows[0]) if i < 50]
    assert subset.extend(dict(zip(keys[50:], rows[50:])), graph, prior_keys=keys[:50],
                         **args) == (blob, pin)


def test_additive_revision_matches_clean_build_including_serialized_statistics():
    from atlas.benchmarks.portable_directory import build_additive

    rng = np.random.default_rng(391)
    rows = rng.normal(size=(108, 4096)).astype(np.float32)
    keys = [str(i) for i in range(len(rows))]
    graph = csr_matrix(([1], ([0], [99])), shape=(100, 100))
    old, pin = build_additive(rows[:100], graph, bank_digest="a"*64, row_keys=keys[:100])
    d = Directory(old, digest=pin, bank_digest="a"*64)
    current = list(range(107, 10, -1))
    links = csr_matrix(([1], ([0], [1])), shape=(97, 97))
    new_keys = [keys[i] for i in current]
    args = dict(prior_keys=keys[:100], row_keys=new_keys, bank_digest="b"*64)
    retired = {keys[i]: rows[i] for i in range(11)}
    added = {keys[i]: rows[i] for i in range(100, 108)}
    blob, digest = d.revise(added, links, removed=retired, **args)
    assert (blob, digest) == build_additive(rows[current], links, bank_digest="b"*64, row_keys=new_keys)
    new = Directory(blob, digest=digest, bank_digest="b"*64)
    assert new.revise(retired, graph, removed=added, prior_keys=new_keys, row_keys=keys[:100],
                      bank_digest="a"*64) == (old, pin)
    with pytest.raises(ValueError, match="old vectors"):
        d.revise(added, links, removed=list(retired), **args)
    wrong = dict(retired)
    wrong["0"] = rows[1]
    with pytest.raises(ValueError, match="retired vector mismatch"):
        d.revise(added, links, removed=wrong, **args)
    # Withdrawal must remove the old contribution even when another document shares its buckets.
    before, p = build_additive(rows[[0, 0]], csr_matrix((2, 2)), row_keys=["a", "b"], bank_digest="a"*64)
    twin = Directory(before, digest=p, bank_digest="a"*64)
    after = twin.revise({}, csr_matrix((1, 1)), removed={"a": rows[0]}, prior_keys=["a", "b"],
                        row_keys=["b"], bank_digest="b"*64)
    assert after == build_additive(rows[:1], csr_matrix((1, 1)), row_keys=["b"], bank_digest="b"*64)


def test_extend_reorders_prior_codes_and_replaces_graph_without_refitting():
    rows = np.random.default_rng(21).normal(size=(77, 4096)).astype(np.float32)
    keys = [str(i) for i in range(77)]
    blob, pin = build(rows[:75], csr_matrix((75, 75)), bank_digest="a"*64, row_keys=keys[:75])
    parent = Directory(blob, digest=pin, bank_digest="a"*64)
    graph = csr_matrix(([1], ([0], [76])), shape=(77, 77))
    args = dict(prior_keys=keys[:75], row_keys=keys[::-1], bank_digest="b"*64)
    added = dict(zip(keys[75:], rows[75:]))
    child_blob, child_pin = parent.extend(added, graph, **args)
    child = Directory(child_blob, digest=child_pin, bank_digest="b"*64)
    assert np.array_equal(child.codes[:, ::-1][:, :75], parent.codes)
    assert np.array_equal(child.mean, parent.mean) and np.array_equal(child.tables, parent.tables)
    assert child.plan([0, 2, 76], [1]*77, limit=2) == [0, 76]
    assert parent.count == 75 and not len(parent.indices)
    delta = (rows[76] / np.linalg.norm(rows[76]) - parent.mean).reshape(64, 64)
    for i, table in enumerate(child.tables):
        used = np.unique(parent.codes[i])
        closest = np.sum((table[used] - delta[i])**2, axis=1).argmin()
        assert child.codes[i, 0] == used[closest]
    with pytest.raises(ValueError, match="prior key"):
        parent.extend(added, graph, **dict(args, prior_keys=keys[:75][::-1]))
    with pytest.raises(ValueError, match="unchanged"):
        parent.extend({"0": rows[0], "76": rows[76]}, graph, **args)
    with pytest.raises(ValueError, match="distinct"):
        parent.extend(added, graph, **dict(args, row_keys=keys[:-1]+["0"]))
    with pytest.raises(ValueError, match="new bank"):
        parent.extend(added, graph, **dict(args, bank_digest="a"*64))
    with pytest.raises(ValueError, match="wrong bank"):
        Directory(child_blob, digest=child_pin, bank_digest="a"*64)


def test_directory_boundaries_and_full_row_budget():
    rows = np.random.default_rng(9).normal(size=(180, 4096)).astype(np.float32)
    graph = csr_matrix(([1], ([3], [179])), shape=(180, 180))
    bank = sha256(rows.tobytes()).hexdigest()
    blob, digest = build(rows, graph, bank_digest=bank)
    with pytest.raises(ValueError, match="digest"):
        Directory(blob[:-1], digest=digest, bank_digest=bank)
    with pytest.raises(ValueError, match="bank"):
        Directory(blob, digest=digest, bank_digest="0"*64)
    directory = Directory(blob, digest=digest, bank_digest=bank)
    seen = []

    def gather(ids):
        seen.extend(ids)
        return rows[ids]

    ranking = directory.route(rows[3], gather)
    assert len(seen) == len(set(seen)) == 128
    assert ranking[0] == 3 and 179 in ranking
    assert directory.plan(ranking, [100]*180, limit=2) == [3, 179]
    assert directory.plan(ranking, [100]*180, max_bytes=99) == []
    assert directory.plan(ranking, [100]*180, max_bytes=199) == [3]
    with pytest.raises(ValueError, match="gather"):
        directory.route(rows[3], lambda _: rows[:1])
    outside = int(directory.order(rows[3])[-1])
    seen.clear()
    hybrid = directory.route(rows[3], gather, search=iter([outside, outside]))
    assert seen[1] == outside and outside in hybrid
    assert len(set(seen)) == len(seen) == 128
    cosines = rows[hybrid] @ rows[3] / np.linalg.norm(rows[hybrid], axis=1)
    assert np.all(np.diff(cosines) <= 0)
    with pytest.raises(ValueError, match="permutation"):
        directory.rerank(rows[3], gather, np.zeros(180, dtype=int))
    for bad in (-1, 180, 0.5, True, None):
        with pytest.raises(ValueError, match="search position"):
            directory.route(rows[3], gather, search=[bad])


def test_revise_withdraw_replace_and_reintroduce_preserves_frozen_centers():
    from atlas.benchmarks.portable_remaining import Reader, export

    rows = np.random.default_rng(73).normal(size=(5, 4096)).astype(np.float32)
    graph = csr_matrix(([1], ([0], [1])), shape=(4, 4))
    initial, pin = export(list("abcd"), [b"A", b"B", b"C", b"D"], rows[:4], graph, runtime="x")
    before = Reader(initial, digest=pin, runtime="x")
    keys = ["a1", "b1", "c1", "d1"]
    blob, digest = build(rows[:4], graph, bank_digest=pin, row_keys=keys)
    original = Directory(blob, digest=digest, bank_digest=pin)
    graph2 = csr_matrix(([1], ([0], [1])), shape=(2, 2))
    changed, pin2 = export(["d", "a"], [b"D", b"edited"], rows[[3, 4]], graph2, runtime="x")
    after = Reader(changed, digest=pin2, runtime="x")
    args = dict(prior_keys=keys, removed=keys[:3], row_keys=["d1", "a2"], bank_digest=pin2)
    blob, digest = original.revise({"a2": rows[4]}, graph2, **args)
    revised = Directory(blob, digest=digest, bank_digest=pin2)
    assert np.array_equal(revised.codes[:, 0], original.codes[:, 3])
    for i, error in [(0, "stale receipt"), (1, "unknown source")]:
        with pytest.raises(ValueError, match=error):
            after.orient(revised, vector=rows[0], opened=[before._candidate(i)])
    plan = after.orient(revised, vector=rows[4], opened=[before._candidate(3)], follow_id="d")
    assert plan == [after._candidate(1)]
    with pytest.raises(ValueError, match="mismatch"):
        after.orient(original, vector=rows[4])
    for removed in (["a1", "b1", "missing"], ["a1", "a1", "b1"], ["b1", "c1"]):
        with pytest.raises(ValueError):
            original.revise({"a2": rows[4]}, graph2, **dict(args, removed=removed))
    blob, digest = revised.revise({}, csr_matrix((1, 1)), prior_keys=args["row_keys"],
                                  removed=["a2"], row_keys=["d1"], bank_digest="c"*64)
    only = Directory(blob, digest=digest, bank_digest="c"*64)
    blob, digest = only.extend(dict(zip(keys[:3], rows[:3])), graph,
                               prior_keys=["d1"], row_keys=keys, bank_digest=pin)
    restored = Directory(blob, digest=digest, bank_digest=pin)
    assert np.array_equal(restored.codes, original.codes)


def test_small_identical_bank_stable_ties_and_budget_skips():
    rows = np.ones((4, 4096), dtype=np.float32)
    graph = csr_matrix((4, 4))
    blob, digest = build(rows, graph, bank_digest="a"*64)
    index = Directory(blob, digest=digest, bank_digest="a"*64)
    ranked = index.route(rows[0], lambda ids: rows[ids])
    assert ranked.tolist() == [0, 1, 2, 3]
    assert index.plan(ranked, [6, 2, 8, 3], max_bytes=5) == [1, 3]
    with pytest.raises(ValueError):
        index.order(np.zeros(4096))


def test_replayable_build_same_codes_after_withdrawal_and_batched_reinsertion():
    rows = np.random.default_rng(32).normal(size=(112, 4096)).astype(np.float32)
    keys = [str(i) for i in range(len(rows))]
    graph = csr_matrix((112, 112))
    blob, pin = build(rows, graph, bank_digest="a"*64, row_keys=keys, replayable=True)
    first = Directory(blob, digest=pin, bank_digest="a"*64)
    blob, pin = first.revise({}, csr_matrix((1, 1)), removed=keys[1:], prior_keys=keys,
                             row_keys=keys[:1], bank_digest="b"*64)
    reduced = Directory(blob, digest=pin, bank_digest="b"*64)
    blob, pin = reduced.extend({keys[1]: rows[1]}, csr_matrix((2, 2)), prior_keys=keys[:1],
                               row_keys=keys[:2], bank_digest="c"*64)
    pair = Directory(blob, digest=pin, bank_digest="c"*64)
    blob, pin = pair.extend(dict(zip(keys[2:], rows[2:])), graph, prior_keys=keys[:2],
                            row_keys=keys, bank_digest="a"*64)
    restored = Directory(blob, digest=pin, bank_digest="a"*64)
    assert np.array_equal(restored.codes, first.codes)
    assert np.array_equal(restored.order(rows[3]), first.order(rows[3]))


def test_tail_policies_preserve_pool_and_spend():
    rows = np.eye(10, 4096, dtype=np.float32)
    graph = csr_matrix(([1, 1, 1], ([0, 1, 6], [6, 7, 8])), shape=(10, 10))
    blob, digest = build(rows, graph, bank_digest="b"*64)
    directory = Directory(blob, digest=digest, bank_digest="b"*64)
    pool = np.arange(9)
    sizes = [2]*10
    args = dict(limit=4, max_bytes=8)
    assert directory.plan(pool, sizes, **args) == [0, 6, 7, 1]
    assert directory.plan(pool, sizes, tail_policy="paired", **args) == [0, 6, 7, 8]
    assert directory.plan(pool, sizes, tail_policy="fusion", search=[9, 5, 5], **args) == [0, 6, 7, 5]
    sizes[8] = 3
    assert directory.plan(pool, sizes, tail_policy="paired", **args) == [0, 6, 7, 1]
    with pytest.raises(ValueError, match="tail policy"):
        directory.plan(pool, sizes, tail_policy="other")


@pytest.mark.parametrize("codec", ["float32", "block4", "corpus4"])
def test_orientation_excludes_receipts_before_gather(codec):
    from atlas.benchmarks.portable_remaining import Reader, export

    rows = np.eye(6, 4096, dtype=np.float32)
    graph = csr_matrix((6, 6))
    bank, pin = export(list("abcdef"), [b"body"]*6, rows, graph, runtime="test", codec=codec)
    reader = Reader(bank, digest=pin, runtime="test")
    blob, digest = build(rows, graph, bank_digest=pin)
    index = Directory(blob, digest=digest, bank_digest=pin)
    request = dict(vector=rows[0], search=["a", "b"], max_bytes=8)
    first = reader.orient(index, **request)
    assert [r["id"] for r in first] == ["a", "b"]
    seen = []
    gather = reader.gather

    def watch(ids):
        seen.extend(ids)
        return gather(ids)

    reader.gather = watch
    more = reader.orient(index, opened=first, **request)
    assert sorted(seen) == [2, 3, 4, 5]
    assert [r["id"] for r in more] == ["c", "d"]
    last = reader.orient(index, opened=first + more, **request)
    assert reader.orient(index, opened=first + more + last, **request) == []
    with pytest.raises(ValueError, match="stale"):
        reader.orient(index, opened=[dict(first[0], sha256="bad")], **request)
    with pytest.raises(ValueError, match="unknown source"):
        reader.orient(index, vector=rows[0], search=["absent"])
    other, other_digest = build(rows, graph, bank_digest="a"*64)
    with pytest.raises(ValueError, match="mismatch"):
        reader.orient(Directory(other, digest=other_digest, bank_digest="a"*64), **request)


def test_isolated_directory_cli(tmp_path):
    from atlas.benchmarks import portable_remaining as portable

    rows = np.eye(3, 4096, dtype=np.float32)
    graph = csr_matrix(([1], ([0], [2])), shape=(3, 3))
    bank, pin = portable.export(["a", "b", "c"], [b"a", b"b", b"c"], rows, graph, runtime="r")
    blob, digest = build(rows, graph, bank_digest=pin)
    bank_file, directory_file = tmp_path / "bank", tmp_path / "directory"
    bank_file.write_bytes(bank)
    directory_file.write_bytes(blob)
    receipt = dict(id="a", bytes=1, sha256=sha256(b"a").hexdigest())
    req = dict(vector=rows[0].tolist(), search=["a"], limit=1)
    requests = [req, dict(req, opened=[dict(receipt, bytes=2)]), dict(req, opened=[receipt]),
                dict(req, opened=[receipt], follow_last=True),
                dict(req, opened=[receipt], follow_id="a")]
    proc = subprocess.run([sys.executable, "-I", portable.__file__, str(bank_file),
                           "--runtime", "r", "--digest", pin, "--directory", str(directory_file),
                           "--directory-digest", digest], input="\n".join(map(json.dumps, requests)),
                          text=True, capture_output=True, check=True)
    first, error, second, linked, explicit = map(json.loads, proc.stdout.splitlines())
    assert explicit == linked
    assert first["candidates"] == [receipt] and "error" in error
    assert second["candidates"][0]["id"] == "b"
    assert linked["candidates"][0]["id"] == "c"


def test_follow_last_uses_verified_edge_without_reopening_anchor():
    from atlas.benchmarks.portable_remaining import Reader, export

    rows = np.eye(5, 4096, dtype=np.float32)
    graph = csr_matrix(([1], ([0], [4])), shape=(5, 5))
    bank, pin = export(list("abcde"), [b"big", b"b", b"c", b"d", b"ee"], rows,
                       graph, runtime="fixture")
    reader = Reader(bank, digest=pin, runtime="fixture")
    blob, digest = build(rows, graph, bank_digest=pin)
    directory = Directory(blob, digest=digest, bank_digest=pin)
    lead = reader.orient(directory, vector=rows[0], limit=1)
    assert lead[0]["id"] == "a"
    req = dict(vector=rows[1], limit=1, max_bytes=2, opened=lead)
    assert reader.orient(directory, **req)[0]["id"] == "b"
    assert reader.orient(directory, follow_last=True, **req)[0]["id"] == "e"
    pair = lead + reader.orient(directory, **req)
    later = dict(vector=rows[2], opened=pair, limit=1, max_bytes=2)
    assert reader.orient(directory, follow_last=True, **later)[0]["id"] == "c"
    assert reader.orient(directory, follow_id="a", **later)[0]["id"] == "e"
    with pytest.raises(ValueError, match="prior receipt"):
        reader.orient(directory, follow_id="c", **later)
    with pytest.raises(ValueError, match="either"):
        reader.orient(directory, follow_id="a", follow_last=True, **later)
    with pytest.raises(ValueError, match="stale"):
        reader.orient(directory, follow_id="a", vector=rows[2],
                      opened=[dict(pair[0], bytes=2), pair[1]])
    req["max_bytes"] = 1
    assert reader.orient(directory, follow_last=True, **req)[0]["id"] == "b"
    with pytest.raises(ValueError, match="prior receipt"):
        reader.orient(directory, vector=rows[0], follow_last=True)


def test_two_search_calls_share_one_budget():
    from atlas.benchmarks.portable_search_session import replay, ARMS

    bodies = [b"where island volcano", b"volcano sea"] + [b"where"] * 8
    rows = np.eye(10, 4096, dtype=np.float32)
    graph = csr_matrix(([1], ([0], [1])), shape=(10, 10))
    cases = [("test", 0, "where island", rows[0], {0, 1})]
    result, = replay(list(map(str, range(10))), bodies, rows, graph, cases, runtime="test")
    assert result["zero"] == 1 and result["directory_follow_zero"] == 1
    for name in ARMS:
        assert result[name + "_calls"] <= 8 and result[name + "_spent"] <= 4096
    bridge, = replay(list(map(str, range(10))), bodies, rows, graph, cases, runtime="test",
                     bridge=True)
    for name in ARMS:
        assert bridge[name + "_full"] == 1
        assert bridge[name + "_calls"] <= 8 and bridge[name + "_spent"] <= 4096
    study, = replay(list(map(str, range(10))), bodies, rows, graph, cases, runtime="test",
                    anchor_study=True)
    for arm in ("directory_follow", "graph_follow"):
        for metric in ("full", "calls", "spent", "off", "postings", "hits", "zero"):
            assert study[f"{arm}_expanded_{metric}"] == result[f"{arm}_{metric}"]
            assert study[f"{arm}_latest_{metric}"] == bridge[f"{arm}_{metric}"]
        assert study[arm+"_first_postings"] == study[arm+"_ignore_postings"]


def test_reuse_makes_one_search_and_keeps_the_original_lead(monkeypatch):
    from atlas.benchmarks import portable_search_session as s

    bodies = [b"where island volcano", b"volcano sea"]
    rows = np.eye(2, 4096, dtype=np.float32)
    graph = csr_matrix(([1], ([0], [1])), shape=(2, 2))
    blob, pin = s.export(["a", "b"], bodies, rows, graph, runtime="test")
    reader = s.Reader(blob, digest=pin, runtime="test")
    snapshot, digest = s.build(rows, graph, bank_digest=pin)
    directory = s.Directory(snapshot, digest=digest, bank_digest=pin)
    lex = s.BM25Index.build([b.decode() for b in bodies])
    with s.TemporaryDirectory() as tmp:
        paths = {k: s.Path(tmp)/k for k in "ab"}
        for path, body in zip(paths.values(), bodies):
            path.write_bytes(body)
        args = (reader, directory, lex, paths, "where island", rows[0], "directory_follow")
        control = s.session(*args, bridge=True, bridge_mode="ignore")
        monkeypatch.setattr(s, "passage_search", lambda *_: pytest.fail("second search"))
        single = s.session(*args, bridge=True, bridge_mode="reuse")
        assert single[:3] == control[:3] and single[0] == {0, 1}
        assert single[3] < control[3]


def test_joint_partners_match_feature_space_solution_and_exclude_both_link_directions():
    from atlas.benchmarks.portable_association import associations

    x = np.random.default_rng(72).normal(size=(23, 6))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    links = csr_matrix((np.ones(22), (np.zeros(22, int), np.arange(1, 23))), shape=(23, 23))
    partners = associations(np.pad(x, ((0, 0), (0, 4090))), links)
    for dest in partners.values():
        assert dest[0] == -1 and not np.any(dest == 0)
        assert not np.any(dest == np.arange(23))
    x -= x.mean(axis=0)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    z = x @ np.linalg.inv(np.linalg.cholesky(np.eye(6) + x.T @ x)).T
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    gram = z @ z.T
    np.fill_diagonal(gram, 0)
    gram[0, :] = gram[:, 0] = 0
    expected = np.where(gram.max(axis=1) > 0, gram.argmax(axis=1), -1)
    np.testing.assert_array_equal(partners["joint"], expected)


def test_partner_preserves_first_continuation_and_respects_remaining_budget():
    from atlas.benchmarks.portable_association import promote
    from atlas.benchmarks.portable_remaining import Reader, export

    rows = np.eye(4, 4096, dtype=np.float32)
    blob, digest = export(list("abcd"), [b"a", b"bb", b"c", b"ddd"], rows,
                          csr_matrix((4, 4)), runtime="test")
    index = Reader(blob, digest=digest, runtime="test")
    a, b, c, d = map(index._candidate, range(4))
    plan = [a, b, c]
    assert promote(index, plan, 3, 3, 5) == [a, d, c]
    assert promote(index, plan, 3, 2, 5) == [a, d]
    assert promote(index, plan, 3, 3, 3) == [a, b]
    assert promote(index, plan, 2, 3, 4) == plan
    assert promote(index, plan, -1, 3, 4) == plan
