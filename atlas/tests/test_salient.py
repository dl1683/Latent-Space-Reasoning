"""CPU-only (<1 s, zero downloads) tests for the Salient-(1+K) INT8 bank and its 2-hop reader."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from atlas.embed import HashingEncoder
from atlas.engine import merge_two_hop
from atlas.salient import (
    SalientBank,
    TokenStates,
    _dequantize_l2,
    _quantize_int8,
    hop2_arrays,
    masked_maxsim,
    merge_salient_hop2,
)
from atlas.snapshot import AtlasSnapshot, Pointer

DIM = 64


class FakeTokenEncoder:
    """Word -> fixed random unit vector (stable hash id), optional neighbor mixing; batch-order free."""

    def __init__(self, mix: float = 0.1) -> None:
        self.mix, self.n_encoded = float(mix), 0

    model_id = "fake-tok:d=64"
    dim = DIM

    @staticmethod
    def _tid(w: str) -> int:
        return int(hashlib.sha256(w.encode()).hexdigest()[:8], 16) + 10

    def _vec(self, tid: int) -> np.ndarray:
        v = np.random.default_rng(tid).standard_normal(DIM).astype(np.float32)
        return v / np.linalg.norm(v)

    def encode_tokens(self, texts, *, is_query=False):
        out = []
        for t in texts:
            self.n_encoded += 1
            ids = np.array([self._tid(w) for w in t.lower().split()], dtype=np.int64)
            e = np.stack([self._vec(int(i)) for i in ids]) if ids.size else np.zeros((0, DIM), np.float32)
            ctx = e.copy()
            ctx[1:] += self.mix * e[:-1]
            ctx[:-1] += self.mix * e[1:]
            ctx /= np.maximum(np.linalg.norm(ctx, axis=1, keepdims=True), 1e-12)
            s = e.mean(0) if ids.size else np.zeros(DIM, np.float32)
            out.append(TokenStates((s / max(np.linalg.norm(s), 1e-12)).astype(np.float32), ctx.astype(np.float32),
                                   ids, np.arange(ids.size, dtype=np.uint16)))
        return out


def corpus(n: int = 16, swap: bool = False) -> list[str]:
    """u0 links qent -> bridge (bA, or bB when swapped); u1 holds bA, u2 holds bB; rest are distractors."""
    texts = [f"qent {'bb' if swap else 'ba'} alpha0 beta0 gamma0", "ba ansa delta1 eps1",
             "bb ansb zeta2 eta2 theta2"]
    texts += [f"filler{i} junk{i} noise{i} word{i} more{i} stuff{i}" for i in range(3, n)]
    return texts


def build(texts, enc=None, **kw) -> tuple[SalientBank, dict[int, str], FakeTokenEncoder]:
    enc = enc or FakeTokenEncoder()
    uids = list(range(len(texts)))
    binds = [hashlib.sha256(f"{u}:{t}".encode()).hexdigest() for u, t in zip(uids, texts)]
    kw.setdefault("k_slots", 8)
    return SalientBank.build(uids, binds, texts, enc, **kw), dict(zip(uids, binds)), enc


def permute_rows(bank: SalientBank, perm: np.ndarray) -> SalientBank:
    """Directly reorder U's (and G's) per-unit rows, bypassing `_assemble`'s unit_id sort."""
    names = SalientBank._ARRAYS + SalientBank._G_ARRAYS
    arrays = {k: getattr(bank, k) if k.startswith("idf_") else getattr(bank, k)[perm] for k in names}
    return SalientBank({k: v for k, v in bank.metadata().items() if k != "format"}, arrays)


class SalientTests(unittest.TestCase):
    def test_int8_persistence_and_atomic_roundtrip(self) -> None:
        x = np.random.default_rng(0).standard_normal((5, DIM)).astype(np.float32)
        x[2] = 0.0
        q, s = _quantize_int8(x)
        self.assertEqual((q.dtype, s.dtype), (np.int8, np.float16))
        d = _dequantize_l2(q, s)
        self.assertTrue(np.all(d[2] == 0.0))
        self.assertGreater(float(np.min((d[[0, 1, 3, 4]] * (x[[0, 1, 3, 4]] / np.linalg.norm(
            x[[0, 1, 3, 4]], axis=1, keepdims=True))).sum(1))), 0.999)
        bank, act, enc = build(corpus())
        with tempfile.TemporaryDirectory() as td:
            p = bank.save(Path(td) / "salient_bank.npz")
            self.assertEqual(sorted(x.name for x in Path(td).iterdir()), ["salient_bank.npz"])
            back = SalientBank.load(p)
        self.assertEqual(back.metadata(), bank.metadata())
        self.assertEqual(back.metadata()["format"], "atlas-salient-v1")
        self.assertEqual(back.slots_q.shape, (16, 8, DIM))
        for k in SalientBank._ARRAYS:
            np.testing.assert_array_equal(getattr(back, k), getattr(bank, k))
        a, b = bank.score_two_hop("qent", enc, act), back.score_two_hop("qent", enc, act)
        for k in ("hop1_scores", "hop2_scores", "total_scores"):
            np.testing.assert_allclose(a[k], b[k], atol=1e-5)
        self.assertEqual(a["ranked_total"], b["ranked_total"])
        with self.assertRaises(ValueError):
            bank.score_two_hop("qent", SimpleNamespace(model_id="other", dim=DIM), act)

    def test_custody_binding_and_withdrawal_fail_closed(self) -> None:
        bank, act, enc = build(corpus())
        bad = dict(act)
        bad[1] = "0" * 64
        out = bank.score_two_hop("qent", enc, bad)
        self.assertEqual((out["n_admitted"], out["n_excluded"]), (15, 1))
        for key in ("unit_ids", "ranked_hop1", "ranked_hop2", "ranked_total"):
            self.assertNotIn(1, out[key])
        gone = {u: b for u, b in act.items() if u != 2}
        self.assertNotIn(2, bank.score_two_hop("qent", enc, gone)["ranked_total"])
        # explicit hop-2 anchors: admitted ids only, else fall back to the bank's own top hop-1 anchors
        full = bank.score_two_hop("filler7 junk7", enc, act)
        self.assertIs(full["bindings"], bank.bindings)  # all admitted -> zero-copy view
        self.assertNotEqual(full["ranked_hop2"][0], 1)
        pin = bank.score_two_hop("filler7 junk7", enc, act, anchor_unit_ids=[0], top_anchors=1)
        self.assertEqual(pin["ranked_hop2"][0], 1)  # u0's connector "ba" bridges to u1
        summ, slots = bank._mats()
        qs = enc.encode_tokens(["filler7 junk7"], is_query=True)[0]
        ref = hop2_arrays(slots, bank.slot_mask, bank.slot_pos, bank.slot_w, bank.slot_tid, bank.slot_is_bridge,
                          qs.token_vecs, qs.token_ids, [0], [1.0])
        np.testing.assert_allclose(pin["hop2_scores"], ref, atol=1e-6)
        no0 = {u: b for u, b in act.items() if u != 0}
        np.testing.assert_allclose(bank.score_two_hop("filler7 junk7", enc, no0, anchor_unit_ids=[0])["hop2_scores"],
                                   bank.score_two_hop("filler7 junk7", enc, no0)["hop2_scores"], atol=1e-6)
        # snapshot sync: incremental within an epoch, rebuild on rotation, fail closed on bad bytes
        srcs = {f"s{i:02d}.txt": t.encode() for i, t in enumerate(corpus())}
        snap = AtlasSnapshot.build_from_sources(sorted(srcs.items()), HashingEncoder(dim=32), enable_moments=False)
        tenc = FakeTokenEncoder()
        b0, r0 = SalientBank.sync_from_snapshot(snap, srcs, tenc, k_slots=8, df_max_frac=0.3)
        self.assertEqual((len(b0), r0["encoded"], r0["rebuilt_epoch"]), (16, 16, 1))
        same, r_same = SalientBank.sync_from_snapshot(snap, srcs, tenc, existing=b0, k_slots=8, df_max_frac=0.3)
        self.assertIs(same, b0)  # no-op sync returns the existing bank untouched
        self.assertEqual((r_same["reused"], r_same["encoded"], r_same["dropped"]), (16, 0, 0))
        live = lambda s: {int(u): s.pointers[int(u)].binding_sha256 for u in s.active_ids}  # noqa: E731
        srcs2 = dict(srcs)
        srcs2["s03.txt"] = b"filler3 edited words here"
        srcs2["s99.txt"] = b"brand new unit text"
        del srcs2["s04.txt"]
        snap.maintain(add_or_edit_sources=[("s03.txt", srcs2["s03.txt"]), ("s99.txt", srcs2["s99.txt"])],
                      withdraw_sources=["s04.txt"], encoder=HashingEncoder(dim=32))
        self.assertEqual(snap.epoch_id, b0.epoch_id)
        n_before = tenc.n_encoded
        b1, r1 = SalientBank.sync_from_snapshot(snap, srcs2, tenc, existing=b0, k_slots=8, df_max_frac=0.3)
        self.assertEqual((r1["reused"], r1["encoded"], r1["dropped"], r1["rebuilt_epoch"]), (14, 2, 2, 0))
        self.assertEqual(tenc.n_encoded - n_before, 2)
        np.testing.assert_array_equal(b1.idf_token_ids, b0.idf_token_ids)
        self.assertEqual(set(b1.unit_ids.tolist()), set(live(snap)))
        self.assertEqual(len(b1.score_two_hop("qent", tenc, live(snap))["unit_ids"]), 16)
        snap.maintain(rotate_epoch=True, encoder=HashingEncoder(dim=32))
        tampered = dict(srcs2)
        tampered["s05.txt"] = b"tampered bytes"
        b2, r2 = SalientBank.sync_from_snapshot(snap, tampered, tenc, existing=b1, k_slots=8, df_max_frac=0.3)
        self.assertEqual((r2["rebuilt_epoch"], r2["skipped_mismatch"], r2["encoded"], b2.epoch_id),
                         (1, 1, 15, snap.epoch_id))
        self.assertEqual(b2.n_idf_docs, 15)
        uid5 = next(u for u, p in ((int(u), snap.pointers[int(u)]) for u in snap.active_ids) if p.source_id == "s05.txt")
        self.assertNotIn(uid5, b2.unit_ids.tolist())

    def test_permutation_equivariance(self) -> None:
        texts = corpus()
        bank, act, enc = build(texts)
        uids = list(range(len(texts)))[::-1]
        rev = SalientBank.build(uids, [act[u] for u in uids], [texts[u] for u in uids], enc, k_slots=8)
        for q in ("qent", "ansa delta1", "filler7 junk9"):
            a, b = bank.score_two_hop(q, enc, act), rev.score_two_hop(q, enc, act)
            self.assertEqual(a["unit_ids"], b["unit_ids"])
            self.assertLess(float(np.max(np.abs(a["total_scores"] - b["total_scores"]))), 1e-5)
            self.assertEqual(a["ranked_total"], b["ranked_total"])
            self.assertEqual(a["ranked_hop2"], b["ranked_hop2"])

    def test_masked_padding_and_counterfactual_bridge_swap(self) -> None:
        bank, act, enc = build(corpus(), k_slots=8)
        self.assertEqual(int(bank.slot_mask[1].sum()), 4)  # "ba ansa delta1 eps1" -> 4 valid of 8
        self.assertTrue(np.all(bank.slots_q[1, 4:] == 0) and not bank.slot_mask[1, 4:].any())
        # a padded (zero) slot must never beat a negative-similarity real slot
        slots = np.zeros((1, 3, 2), np.float32)
        slots[0, 0] = [-1.0, 0.0]
        got = masked_maxsim(slots, np.array([[True, False, False]]), np.array([[1.0, 0.0]], np.float32))
        self.assertAlmostEqual(float(got[0, 0]), -1.0, places=6)
        self.assertEqual(float(masked_maxsim(slots, np.zeros((1, 3), bool), np.ones((1, 2), np.float32))[0, 0]), 0.0)
        o = bank.score_two_hop("qent", enc, act)
        h2 = dict(zip(o["unit_ids"], o["hop2_scores"].tolist()))
        self.assertEqual(o["ranked_hop1"][0], 0)
        self.assertGreater(h2[1], h2[2])
        sbank, sact, _ = build(corpus(swap=True), enc, k_slots=8)
        s = sbank.score_two_hop("qent", enc, sact)
        sh2 = dict(zip(s["unit_ids"], s["hop2_scores"].tolist()))
        self.assertGreater(sh2[2], sh2[1])
        # (a) a df>=2 connector keeps its slot even when > k_slots higher-idf df==1 words compete for it
        texts = corpus()
        texts[0] = "qent ba " + " ".join(f"uniq{j}" for j in range(10))
        cbank, cact, _ = build(texts, enc, k_slots=8)
        self.assertEqual(int(cbank.slot_mask[0].sum()), 8)
        self.assertEqual(cbank.slot_tid[0][cbank.slot_is_bridge[0]].tolist(), [enc._tid("ba")])
        self.assertTrue(np.all(cbank.slot_tid[1:][~cbank.slot_mask[1:]] == -1))
        c = cbank.score_two_hop("qent", enc, cact)
        ch2 = dict(zip(c["unit_ids"], c["hop2_scores"].tolist()))
        self.assertGreater(ch2[1], max(v for u, v in ch2.items() if u != 1))
        # (b) exact query token ids are excluded from bridge selection via slot_tid
        e = np.eye(4, dtype=np.float32)
        sl = np.zeros((3, 2, 4), np.float32)
        sl[0, 0], sl[0, 1], sl[1, 0], sl[2, 0] = e[0], e[1], e[0], e[1]
        msk = np.array([[True, True], [True, False], [True, False]])
        tids = np.array([[100, 200], [100, -1], [200, -1]], np.int64)
        args = (sl, msk, np.array([[0, 1], [0, 0], [0, 0]], np.uint16), np.ones((3, 2), np.float16), tids,
                msk.copy(), e[:1])
        excl = hop2_arrays(*args, np.array([100], np.int64), [0], [1.0])
        self.assertEqual(float(excl[1]), 0.0)
        self.assertGreater(float(excl[2]), 0.4)  # only the non-query connector (tid 200) bridges
        both = hop2_arrays(*args, np.zeros(0, np.int64), [0], [1.0])
        self.assertAlmostEqual(float(both[2]), 0.0, places=6)  # query echo included -> no bridge signal

    def test_merge_salient_hop2_quota_contract(self) -> None:
        ptr = lambda u: Pointer(u, f"s{u}", "v", 0, 10, "a" * 64, 0, 0)  # noqa: E731
        pmap = {u: ptr(u) for u in range(30)}
        h1 = SimpleNamespace(pointers=tuple(ptr(u) for u in range(10)), pointer_roles=("direct",) * 10,
                             pointer_scores=tuple(1.0 - 0.01 * u for u in range(10)))
        uids = list(range(30))
        hop2 = np.zeros(30, np.float32)
        hop2[[3, 12, 8, 15, 20]] = [0.9, 0.8, 0.7, 0.6, 0.5]
        sal = {"unit_ids": uids, "hop2_scores": hop2, "bindings": [pmap[u].binding_sha256 for u in uids],
               "ranked_hop2": sorted(uids, key=lambda u: (-float(hop2[u]), u))}
        ptrs, roles, scores, added = merge_salient_hop2(h1, sal, pmap, k=10, hop2_quota=3)
        self.assertEqual([p.unit_id for p in ptrs], list(range(7)) + [12, 15, 20])
        self.assertEqual(roles[7:], ("hop2",) * 3)
        self.assertEqual(added, 3)
        self.assertEqual(len({p.unit_id for p in ptrs}), 10)
        ref = merge_two_hop(h1, SimpleNamespace(pointers=tuple(pmap[u] for u in sal["ranked_hop2"]),
                                                pointer_scores=tuple(float(hop2[u]) for u in sal["ranked_hop2"])),
                            k=10, hop2_quota=3)
        self.assertEqual(ref[0], ptrs)
        self.assertEqual(ref[1], roles)
        # only one NEW unit (and one without a live pointer) -> backfill with the hop-1 tail
        few = {"unit_ids": [3, 12, 99], "hop2_scores": np.array([0.9, 0.8, 0.95], np.float32),
               "bindings": [pmap[3].binding_sha256, pmap[12].binding_sha256, "0" * 64], "ranked_hop2": [99, 3, 12]}
        ptrs, roles, _, added = merge_salient_hop2(h1, few, pmap, k=10, hop2_quota=3)
        self.assertEqual(added, 1)
        self.assertEqual([p.unit_id for p in ptrs], list(range(7)) + [12, 7, 8])
        self.assertEqual(roles, ("direct",) * 7 + ("hop2", "direct", "direct"))
        # a hop-2 unit whose live binding differs from the scored binding is skipped fail-closed; the
        # 0-score u=10 is never injected, so only the 2 positive candidates land and hop-1 backfills 7
        stale = dict(sal, bindings=["f" * 64 if u == 12 else b for u, b in zip(uids, sal["bindings"])])
        ptrs, roles, _, added = merge_salient_hop2(h1, stale, pmap, k=10, hop2_quota=3)
        self.assertEqual((added, [p.unit_id for p in ptrs]), (2, list(range(7)) + [15, 20, 7]))
        self.assertEqual(roles, ("direct",) * 7 + ("hop2", "hop2", "direct"))
        # fenced G -> pure hop-1, nothing added
        ptrs, roles, scores, added = merge_salient_hop2(h1, dict(sal, g_fenced=True), pmap, k=10, hop2_quota=3)
        self.assertEqual((added, ptrs, roles, scores), (0, h1.pointers, h1.pointer_roles, h1.pointer_scores))

    def test_merge_salient_hop2_caps_initial_hop1_and_fenced_results(self) -> None:
        def ptr(uid: int, source: str) -> Pointer:
            return Pointer(uid, source, "v", 0, 10, "a" * 64, 0, 0)

        pmap = {0: ptr(0, "a"), 1: ptr(1, "a"), 2: ptr(2, "b"), 3: ptr(3, "c"), 4: ptr(4, "d")}
        h1 = SimpleNamespace(
            pointers=tuple(pmap[u] for u in range(4)),
            pointer_roles=("direct",) * 4,
            pointer_scores=(1.0, 0.9, 0.8, 0.7),
        )
        uids = list(pmap)
        hop2_scores = np.zeros(len(uids), np.float32)
        hop2_scores[4] = 0.95
        sal = {
            "unit_ids": uids,
            "hop2_scores": hop2_scores,
            "bindings": [pmap[u].binding_sha256 for u in uids],
            "ranked_hop2": [4, 0, 1, 2, 3],
        }

        ptrs, roles, _, added = merge_salient_hop2(
            h1, sal, pmap, k=4, hop2_quota=1, max_per_source=1
        )
        self.assertEqual([p.unit_id for p in ptrs], [0, 2, 4, 3])
        self.assertEqual(roles, ("direct", "direct", "hop2", "direct"))
        self.assertEqual(added, 1)
        self.assertEqual(len({p.source_id for p in ptrs}), 4)

        # An over-cap hop-2 candidate backfills only because the remaining hop-2 quota cannot
        # otherwise fill k with under-cap candidates.
        only_a = SimpleNamespace(
            pointers=(pmap[0],),
            pointer_roles=("direct",),
            pointer_scores=(1.0,),
        )
        short_sal = {
            "unit_ids": [1, 2],
            "hop2_scores": np.array([0.95, 0.9], np.float32),
            "bindings": [pmap[1].binding_sha256, pmap[2].binding_sha256],
            "ranked_hop2": [1, 2],
        }
        ptrs, roles, _, added = merge_salient_hop2(
            only_a, short_sal, pmap, k=3, hop2_quota=2, max_per_source=1
        )
        self.assertEqual([p.unit_id for p in ptrs], [0, 2, 1])
        self.assertEqual(roles, ("direct", "hop2", "hop2"))
        self.assertEqual(added, 2)

        # A fenced G must still source-cap the hop-1 prefix and pull a later diverse pointer.
        ptrs, roles, _, added = merge_salient_hop2(
            h1, dict(sal, g_fenced=True), pmap, k=3, hop2_quota=1, max_per_source=1
        )
        self.assertEqual([p.unit_id for p in ptrs], [0, 2, 3])
        self.assertEqual(roles, ("direct",) * 3)
        self.assertEqual(added, 0)

        # If the only available source overflows the cap, backfill from it when fewer than k
        # source-capped candidates exist.
        only_a = SimpleNamespace(
            pointers=(pmap[0], pmap[1]),
            pointer_roles=("direct", "direct"),
            pointer_scores=(1.0, 0.9),
        )
        ptrs, _, _, _ = merge_salient_hop2(
            only_a, dict(sal, g_fenced=True), pmap, k=3, max_per_source=1
        )
        self.assertEqual([p.unit_id for p in ptrs], [0, 1])

    def test_compile_world_state_persistence_and_v1_compat(self) -> None:
        bank, act, enc = build(corpus())
        self.assertEqual((bank.r_slots, bank.metadata()["r_slots"], bank.g_slots_q.shape), (0, 0, (16, 0, DIM)))
        g = bank.compile_world_state(r_slots=4)
        self.assertEqual((g.r_slots, g.metadata()["r_slots"], g.g_slots_q.shape), (4, 4, (16, 4, DIM)))
        with tempfile.TemporaryDirectory() as td:
            back = SalientBank.load(g.save(Path(td) / "g.npz"))
            with np.load(Path(td) / "g.npz") as z:  # strip every g_* array, keep the (stale r_slots=4) metadata
                v1_arrays = {k: z[k] for k in z.files if not k.startswith("g_")}
            np.savez(Path(td) / "v1.npz", **v1_arrays)
            v1 = SalientBank.load(Path(td) / "v1.npz")
        self.assertEqual(back.metadata(), g.metadata())
        for k in SalientBank._ARRAYS + SalientBank._G_ARRAYS:
            np.testing.assert_array_equal(getattr(back, k), getattr(g, k))
        a, b = g.score_one_pass("qent", enc, act), back.score_one_pass("qent", enc, act)
        for k in ("u_scores", "g_scores", "total_scores"):
            np.testing.assert_allclose(a[k], b[k], atol=1e-5)
        self.assertEqual((a["ranked_total"], a["ranked_g"]), (b["ranked_total"], b["ranked_g"]))
        self.assertEqual((v1.r_slots, v1.metadata()["r_slots"], v1.g_slots_q.shape), (0, 0, (16, 0, DIM)))
        u_only = g.score_one_pass("qent", enc, act, use_world_state=False)
        np.testing.assert_allclose(v1.score_one_pass("qent", enc, act)["total_scores"], u_only["total_scores"], atol=1e-6)
        self.assertFalse(u_only["g_scores"].any())
        np.testing.assert_allclose(v1.score_two_hop("qent", enc, act)["total_scores"],
                                   bank.score_two_hop("qent", enc, act)["total_scores"], atol=1e-6)

    def test_world_state_direct_row_permutation_invariance(self) -> None:
        texts = corpus()
        for i in range(3, 16):  # df=3 shared links among distractors + one exact duplicate pair (tie-breaking)
            texts[i] = f"filler{i} link{i // 3} junk{i} noise{i} word{i}"
        texts[15] = texts[14]
        bank, act, enc = build(texts)
        perm = np.random.default_rng(7).permutation(len(texts))
        pbank = permute_rows(bank, perm)
        self.assertNotEqual(pbank.unit_ids.tolist(), sorted(pbank.unit_ids.tolist()))
        kw = dict(r_slots=4, local_window=3, dense_cands=4)  # N=16 > 5 -> dense + inverted-map candidate path
        g, pg = bank.compile_world_state(**kw), pbank.compile_world_state(**kw)
        self.assertGreaterEqual(int(g.g_slot_mask.any(axis=1).sum()), 6)
        back = np.argsort(pg.unit_ids)
        for k in SalientBank._G_ARRAYS:
            np.testing.assert_array_equal(getattr(pg, k)[back], getattr(g, k))
        for q in ("qent", "ansa delta1", "link2 filler7", "junk14"):
            a, b = g.score_one_pass(q, enc, act), pg.score_one_pass(q, enc, act)
            sb = dict(zip(b["unit_ids"], b["g_scores"].tolist()))
            self.assertLess(max(abs(v - sb[u]) for u, v in zip(a["unit_ids"], a["g_scores"].tolist())), 1e-5)
            self.assertEqual(a["ranked_g"], b["ranked_g"])
            self.assertEqual(a["ranked_total"], b["ranked_total"])

    def test_world_state_one_pass_bridge_swap_and_custody(self) -> None:
        bank, act, enc = build(corpus())
        g = bank.compile_world_state(r_slots=4)  # query-blind: compiled before any query is seen
        self.assertGreaterEqual(int(g.g_slot_mask.any(axis=1).sum()), 2)
        o = g.score_one_pass("qent", enc, act)
        gs = dict(zip(o["unit_ids"], o["g_scores"].tolist()))
        self.assertGreater(gs[1], gs[2])  # u1 reached in ONE pass via G (u0's "qent" context near "ba")
        self.assertEqual((o["ranked_g"][0], o["ranked_hop2"]), (1, o["ranked_g"]))
        self.assertIs(o["hop2_scores"], o["g_scores"])
        self.assertIs(o["bindings"], g.bindings)  # all admitted -> zero-copy view
        sbank, sact, _ = build(corpus(swap=True), enc)
        s = sbank.compile_world_state(r_slots=4).score_one_pass("qent", enc, sact)
        sgs = dict(zip(s["unit_ids"], s["g_scores"].tolist()))
        self.assertGreater(sgs[2], sgs[1])  # bridge swapped in u0 -> G now points at u2
        no1 = {u: b for u, b in act.items() if u != 1}
        out = g.score_one_pass("qent", enc, no1)
        self.assertEqual((out["n_admitted"], out["n_excluded"], out["g_fenced"]), (15, 1, True))
        self.assertTrue(np.all(out["g_scores"] == 0.0))  # G fenced fail-closed until recompiled
        for key in ("unit_ids", "ranked_u", "ranked_g", "ranked_total"):
            self.assertNotIn(1, out[key])
        bad = {**act, 1: "0" * 64}
        bad_out = g.score_one_pass("qent", enc, bad)
        self.assertTrue(bad_out["g_fenced"] and np.all(bad_out["g_scores"] == 0.0))
        self.assertNotIn(1, bad_out["ranked_total"])
        added = {**act, 99: "f" * 64}
        added_out = g.score_one_pass("qent", enc, added)
        self.assertEqual((added_out["n_admitted"], added_out["n_excluded"],
                          added_out["n_active_unrepresented"], added_out["g_fenced"]), (16, 0, 1, True))
        self.assertTrue(np.all(added_out["g_scores"] == 0.0))
        np.testing.assert_allclose(added_out["u_scores"], o["u_scores"], atol=1e-6)
        u_only_added = g.score_one_pass("qent", enc, added, use_world_state=False)
        self.assertFalse(u_only_added["g_fenced"])
        same = g.score_one_pass("qent", enc, act, expected_epoch_id=g.epoch_id)
        self.assertFalse(same["g_fenced"])
        np.testing.assert_array_equal(same["g_scores"], o["g_scores"])
        rot = g.score_one_pass("qent", enc, act, expected_epoch_id=g.epoch_id + 1)  # epoch rotated -> fence G
        self.assertTrue(rot["g_fenced"] and np.all(rot["g_scores"] == 0.0))
        np.testing.assert_allclose(rot["u_scores"], o["u_scores"], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
