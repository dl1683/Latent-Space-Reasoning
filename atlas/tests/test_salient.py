"""CPU-only (<1 s, zero downloads) tests for the Salient-(1+K) INT8 bank and its 2-hop reader."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest

import numpy as np

from atlas.chunk import redact_source_bytes_v3
from atlas.embed import HashingEncoder
from atlas.engine import merge_two_hop
from atlas.salient import (
    SalientBank,
    StaleSalientBankError,
    TokenStates,
    _dequantize_l2,
    _quantize_int8,
    expected_provenance_map,
    hop2_arrays,
    masked_maxsim,
    merge_salient_hop2,
    public_pointers,
)
from atlas.snapshot import AtlasSnapshot, Pointer, is_withheld_path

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


class RecordingTokenEncoder(FakeTokenEncoder):
    """Records every document text handed to the encoder (queries excluded)."""

    def __init__(self) -> None:
        super().__init__()
        self.docs: list[str] = []

    def encode_tokens(self, texts, *, is_query=False):
        if not is_query:
            self.docs.extend(texts)
        return super().encode_tokens(texts, is_query=is_query)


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
    return (SalientBank.build(uids, binds, texts, enc, source_ids=[f"u{u}.txt" for u in uids], **kw),
            dict(zip(uids, binds)), enc)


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
        self.assertEqual(back.metadata()["format"], "atlas-salient-v2")
        self.assertEqual(back.slots_q.shape, (16, 8, DIM))
        for k in SalientBank._ARRAYS:
            np.testing.assert_array_equal(getattr(back, k), getattr(bank, k))
        a, b = (bank.score_two_hop("qent", enc, act, allow_unverified=True),
                back.score_two_hop("qent", enc, act, allow_unverified=True))
        for k in ("hop1_scores", "hop2_scores", "total_scores"):
            np.testing.assert_allclose(a[k], b[k], atol=1e-5)
        self.assertEqual(a["ranked_total"], b["ranked_total"])
        with self.assertRaises(ValueError):
            bank.score_two_hop("qent", SimpleNamespace(model_id="other", dim=DIM), act, allow_unverified=True)

    def test_custody_binding_and_withdrawal_fail_closed(self) -> None:
        bank, act, enc = build(corpus())
        bad = dict(act)
        bad[1] = "0" * 64
        out = bank.score_two_hop("qent", enc, bad, allow_unverified=True)
        self.assertEqual((out["n_admitted"], out["n_excluded"]), (15, 1))
        for key in ("unit_ids", "ranked_hop1", "ranked_hop2", "ranked_total"):
            self.assertNotIn(1, out[key])
        gone = {u: b for u, b in act.items() if u != 2}
        self.assertNotIn(2, bank.score_two_hop("qent", enc, gone, allow_unverified=True)["ranked_total"])
        # explicit hop-2 anchors: admitted ids only, else fall back to the bank's own top hop-1 anchors
        full = bank.score_two_hop("filler7 junk7", enc, act, allow_unverified=True)
        self.assertIs(full["bindings"], bank.bindings)  # all admitted -> zero-copy view
        self.assertNotEqual(full["ranked_hop2"][0], 1)
        pin = bank.score_two_hop("filler7 junk7", enc, act, anchor_unit_ids=[0], top_anchors=1,
                                 allow_unverified=True)
        self.assertEqual(pin["ranked_hop2"][0], 1)  # u0's connector "ba" bridges to u1
        summ, slots = bank._mats()
        qs = enc.encode_tokens(["filler7 junk7"], is_query=True)[0]
        ref = hop2_arrays(slots, bank.slot_mask, bank.slot_pos, bank.slot_w, bank.slot_tid, bank.slot_is_bridge,
                          qs.token_vecs, qs.token_ids, [0], [1.0])
        np.testing.assert_allclose(pin["hop2_scores"], ref, atol=1e-6)
        no0 = {u: b for u, b in act.items() if u != 0}
        np.testing.assert_allclose(bank.score_two_hop("filler7 junk7", enc, no0, anchor_unit_ids=[0],
                                                      allow_unverified=True)["hop2_scores"],
                                   bank.score_two_hop("filler7 junk7", enc, no0,
                                                      allow_unverified=True)["hop2_scores"], atol=1e-6)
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
        live_public = public_pointers({int(u): snap.pointers[int(u)] for u in snap.active_ids})
        live_provenance = expected_provenance_map(live_public, snap.freeze().source_census)
        self.assertEqual(len(b1.score_two_hop("qent", tenc, live(snap),
                                              expected_provenance=live_provenance)["unit_ids"]), 16)
        snap.maintain(rotate_epoch=True, encoder=HashingEncoder(dim=32))
        tampered = dict(srcs2)
        tampered["s05.txt"] = b"tampered bytes"
        b2, r2 = SalientBank.sync_from_snapshot(snap, tampered, tenc, existing=b1, k_slots=8, df_max_frac=0.3)
        self.assertEqual((r2["rebuilt_epoch"], r2["skipped_mismatch"], r2["encoded"], b2.epoch_id),
                         (1, 1, 15, snap.epoch_id))
        self.assertEqual(b2.n_idf_docs, 15)
        uid5 = next(u for u, p in ((int(u), snap.pointers[int(u)]) for u in snap.active_ids) if p.source_id == "s05.txt")
        self.assertNotIn(uid5, b2.unit_ids.tolist())

    def test_withheld_paths_never_enter_scoring_or_merge_and_spans_are_redacted(self) -> None:
        secret_sid, secret = "ghp_x/notes.txt", "Zq8vR2mX9kT4wL7pN3sB6yH1cD5fG0jK"
        self.assertTrue(is_withheld_path(secret_sid))
        leaky = f'qent ba alpha0 api_key = "{secret}" beta0 gamma0\n'.encode()
        self.assertTrue(redact_source_bytes_v3(leaky)[1])  # the fixture really carries a redactable secret
        srcs = {f"s{i:02d}.txt": t.encode() for i, t in enumerate(corpus(8))}
        srcs["s00.txt"] = leaky
        srcs[secret_sid] = b"withheldword ba ansa privatepath words"
        snap = AtlasSnapshot.build_from_sources(sorted(srcs.items()), HashingEncoder(dim=32), enable_moments=False)
        live = {int(u): snap.pointers[int(u)] for u in snap.active_ids}
        hidden = {u for u, p in live.items() if p.source_id == secret_sid}
        public = public_pointers(live)
        self.assertTrue(hidden)
        self.assertEqual(set(public), set(live) - hidden)
        # sync: withheld units are never read or encoded; every encoded text is the shared whole-source redaction
        tenc = RecordingTokenEncoder()
        bank, rep = SalientBank.sync_from_snapshot(snap, srcs, tenc, k_slots=8, df_max_frac=0.3)
        self.assertEqual((rep["skipped_withheld"], rep["encoded"]), (len(hidden), len(public)))
        self.assertEqual(set(bank.unit_ids.tolist()), set(public))
        want = [redact_source_bytes_v3(srcs[p.source_id])[0][p.byte_start:p.byte_end].decode("utf-8", "replace")
                for _, p in sorted(public.items())]
        self.assertEqual(tenc.docs, want)
        self.assertFalse(any(secret in t or "withheldword" in t for t in tenc.docs))
        # an existing bank never re-admits a withheld unit on incremental reuse
        _, rep2 = SalientBank.sync_from_snapshot(snap, srcs, tenc, existing=bank, k_slots=8, df_max_frac=0.3)
        self.assertEqual((rep2["encoded"], rep2["dropped"]), (0, 0))
        # raw-source custody: a file whose whole-file digest no longer matches is never encoded, even when the
        # unit's own span bytes are unchanged
        grown = dict(srcs, **{"s01.txt": srcs["s01.txt"] + b" appended tail"})
        _, rep3 = SalientBank.sync_from_snapshot(snap, grown, RecordingTokenEncoder(), k_slots=8, df_max_frac=0.3)
        self.assertEqual(rep3["skipped_mismatch"], sum(p.source_id == "s01.txt" for p in public.values()))
        # score: the public active map keeps G unfenced and never yields a withheld unit
        g = bank.compile_world_state(r_slots=4)
        act = {u: p.binding_sha256 for u, p in public.items()}
        out = g.score_one_pass("withheldword ba", tenc, act, allow_unverified=True)
        self.assertFalse(out["g_fenced"])
        self.assertFalse(hidden & set(out["unit_ids"]))
        # merge: a withheld pointer is never returned (hop-2 candidate, hop-1 head, or fenced path)
        wu, pub = min(hidden), sorted(public)[:3]
        h1 = SimpleNamespace(pointers=(live[wu], live[pub[0]]), pointer_roles=("direct",) * 2,
                             pointer_scores=(1.0, 0.9))
        sal = {"unit_ids": [wu, pub[1], pub[2]], "hop2_scores": np.array([0.99, 0.5, 0.4], np.float32),
               "bindings": [live[u].binding_sha256 for u in (wu, pub[1], pub[2])], "ranked_hop2": [wu, pub[1], pub[2]]}
        for fenced in (False, True):
            ptrs, _, _, _ = merge_salient_hop2(h1, dict(sal, g_fenced=fenced), live, k=4, hop2_quota=2)
            self.assertTrue(ptrs)
            self.assertFalse(any(p.source_id == secret_sid for p in ptrs), fenced)
        # a pre-custody (v1) bank is rejected on load: it may hold raw secrets or withheld rows
        with tempfile.TemporaryDirectory() as td:
            path = bank.save(Path(td) / "salient.npz")
            with np.load(path) as z:
                arrays = {k: z[k] for k in z.files}
            arrays["metadata_json"] = np.array(json.dumps(dict(bank.metadata(), format="atlas-salient-v1")))
            np.savez(path, **arrays)
            with self.assertRaises(StaleSalientBankError):
                SalientBank.load(path)

    def test_direct_build_rows_are_redacted_and_never_reused_by_sync(self) -> None:
        """P0: build() over raw caller text redacts, drops withheld paths and records no verified provenance, so
        sync_from_snapshot never reuses its rows (it re-encodes them from census-verified, whole-source-redacted
        bytes); a synced bank records provenance, survives save/load and is then reused."""
        secret, secret_sid = "Zq8vR2mX9kT4wL7pN3sB6yH1cD5fG0jK", "ghp_x/notes.txt"
        srcs = {f"s{i:02d}.txt": t.encode() for i, t in enumerate(corpus(6))}
        srcs["s00.txt"] = f'qent ba alpha0 api_key = "{secret}" beta0 gamma0\n'.encode()
        srcs[secret_sid] = b"withheldword ba ansa privatepath words"
        snap = AtlasSnapshot.build_from_sources(sorted(srcs.items()), HashingEncoder(dim=32), enable_moments=False)
        live = {int(u): snap.pointers[int(u)] for u in snap.active_ids}
        public = public_pointers(live)
        uids = sorted(live)
        raw_texts = [srcs[live[u].source_id][live[u].byte_start:live[u].byte_end].decode() for u in uids]
        self.assertTrue(any(secret in t for t in raw_texts))  # the caller really hands build() the raw secret
        benc = RecordingTokenEncoder()
        raw_bank = SalientBank.build(uids, [live[u].binding_sha256 for u in uids], raw_texts, benc, k_slots=8,
                                     epoch_id=int(snap.epoch_id), df_max_frac=0.3,
                                     source_ids=[live[u].source_id for u in uids])
        self.assertEqual(set(raw_bank.unit_ids.tolist()), set(public))  # withheld path dropped
        self.assertFalse(any(secret in t or "withheldword" in t for t in benc.docs))  # redacted before encoding
        self.assertEqual(set(raw_bank.source_sha256.tolist()) | set(raw_bank.span_sha256.tolist()), {""})
        self.assertFalse(raw_bank.provenance_current(snap))
        with self.assertRaisesRegex(ValueError, "align"):
            SalientBank.build(uids, [live[u].binding_sha256 for u in uids], raw_texts, benc, source_ids=[])
        # Same model / k_slots / epoch / df_max_frac and identical bindings: only provenance can refuse reuse.
        tenc = RecordingTokenEncoder()
        synced, rep = SalientBank.sync_from_snapshot(snap, srcs, tenc, existing=raw_bank, k_slots=8,
                                                     df_max_frac=0.3)
        # zero verified rows: rebuilt fresh (no IDF table inherited from the unverified bank)
        self.assertEqual((rep["reused"], rep["dropped"], rep["encoded"], rep["rebuilt_epoch"]),
                         (0, len(public), len(public), 1))
        self.assertGreaterEqual(rep["encoded"], 1)
        want = [redact_source_bytes_v3(srcs[p.source_id])[0][p.byte_start:p.byte_end].decode("utf-8", "replace")
                for _, p in sorted(public.items())]
        self.assertEqual(tenc.docs, want)
        self.assertFalse(any(secret in t for t in tenc.docs))
        census = snap.freeze().source_census
        for i, u in enumerate(synced.unit_ids.tolist()):
            self.assertEqual(str(synced.span_sha256[i]), live[u].sha256)
            self.assertEqual(str(synced.source_sha256[i]), census[live[u].source_id]["content_sha256"])
        self.assertTrue(synced.provenance_current(snap))
        with tempfile.TemporaryDirectory() as td:
            back = SalientBank.load(synced.save(Path(td) / "salient.npz"))
            np.testing.assert_array_equal(back.source_sha256, synced.source_sha256)
            again, rep2 = SalientBank.sync_from_snapshot(snap, srcs, RecordingTokenEncoder(), existing=back,
                                                         k_slots=8, df_max_frac=0.3)
            self.assertIs(again, back)
            self.assertEqual((rep2["reused"], rep2["encoded"]), (len(public), 0))
            # Stripping the provenance columns from a SEALED file is tampering: the seal check refuses it.
            path = Path(td) / "noprov.npz"
            with np.load(Path(td) / "salient.npz") as z:
                arrays = {k: z[k] for k in z.files if k not in SalientBank._PROVENANCE}
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, "content_sha256 mismatch"):
                SalientBank.load(path)
            # An early (unsealed) bank file without provenance columns loads as unverified: never reused, never
            # provenance-current.
            meta = json.loads(str(arrays["metadata_json"]))
            meta.pop("content_sha256")
            arrays["metadata_json"] = np.array(json.dumps(meta, sort_keys=True))
            np.savez(path, **arrays)
            bare = SalientBank.load(path)
            self.assertFalse(bare.integrity_verified)
            self.assertFalse(bare.provenance_current(snap))
            _, rep3 = SalientBank.sync_from_snapshot(snap, srcs, RecordingTokenEncoder(), existing=bare,
                                                     k_slots=8, df_max_frac=0.3)
            self.assertEqual((rep3["reused"], rep3["encoded"]), (0, len(public)))

    def test_missing_census_digest_fails_closed_on_context_dependent_redaction(self) -> None:
        """P0: the value line of `password =\\n"<value>"` is redacted only through the previous line's context. A
        snapshot with no whole-file census digest must not encode that source at all when the context outside the
        unchanged value span is edited (or ever): the redaction context cannot be verified."""
        value = b'"letmein-orchard-42"'
        src = b"header alpha beta gamma words\npassword =\n" + value + b"\nfooter delta epsilon zeta\n"
        srcs = {"cfg.txt": src, "b.txt": b"other text words here\n"}
        snap = AtlasSnapshot.build_from_sources(sorted(srcs.items()), HashingEncoder(dim=32), enable_moments=False,
                                                min_bytes=1, max_bytes=24, overlap_bytes=0)
        cfg = {int(u) for u in snap.active_ids if snap.pointers[int(u)].source_id == "cfg.txt"}
        val_u = [u for u in cfg if src[snap.pointers[u].byte_start:snap.pointers[u].byte_end] == value + b"\n"]
        self.assertEqual(len(val_u), 1)  # the value lives in its own unit, its context in another
        edited = src.replace(b"password =", b"bassword =")  # context edit OUTSIDE the unchanged value span
        p = snap.pointers[val_u[0]]
        self.assertEqual(hashlib.sha256(edited[p.byte_start:p.byte_end]).hexdigest(), p.sha256)
        self.assertNotIn(b"letmein", redact_source_bytes_v3(src)[0])
        self.assertIn(b"letmein", redact_source_bytes_v3(edited)[0])  # the edit really un-redacts the value
        tampered = dict(srcs, **{"cfg.txt": edited})
        # Control (digest recorded): the whole-file digest rejects every unit of the edited source.
        tenc = RecordingTokenEncoder()
        _, rep = SalientBank.sync_from_snapshot(snap, tampered, tenc, k_slots=8, df_max_frac=0.3)
        self.assertEqual((rep["skipped_mismatch"], rep["skipped_unverified"], rep["encoded"]), (len(cfg), 0, 1))
        self.assertFalse(any("letmein" in t for t in tenc.docs))
        # Census digest missing (untracked / malformed): fail closed for the edited AND the pristine bytes.
        for missing in ("", None, "not-a-digest"):
            snap.source_census = {k: {**v, "content_sha256": missing} for k, v in snap.source_census.items()}
            for given in (tampered, srcs):
                tenc = RecordingTokenEncoder()
                bank, rep = SalientBank.sync_from_snapshot(snap, given, tenc, k_slots=8, df_max_frac=0.3)
                self.assertEqual((rep["skipped_unverified"], rep["encoded"], len(bank)), (len(cfg) + 1, 0, 0))
                self.assertFalse(any("letmein" in t for t in tenc.docs))

    def test_permutation_equivariance(self) -> None:
        texts = corpus()
        bank, act, enc = build(texts)
        uids = list(range(len(texts)))[::-1]
        rev = SalientBank.build(uids, [act[u] for u in uids], [texts[u] for u in uids], enc, k_slots=8,
                                source_ids=[f"u{u}.txt" for u in uids])
        for q in ("qent", "ansa delta1", "filler7 junk9"):
            a, b = (bank.score_two_hop(q, enc, act, allow_unverified=True),
                    rev.score_two_hop(q, enc, act, allow_unverified=True))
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
        o = bank.score_two_hop("qent", enc, act, allow_unverified=True)
        h2 = dict(zip(o["unit_ids"], o["hop2_scores"].tolist()))
        self.assertEqual(o["ranked_hop1"][0], 0)
        self.assertGreater(h2[1], h2[2])
        sbank, sact, _ = build(corpus(swap=True), enc, k_slots=8)
        s = sbank.score_two_hop("qent", enc, sact, allow_unverified=True)
        sh2 = dict(zip(s["unit_ids"], s["hop2_scores"].tolist()))
        self.assertGreater(sh2[2], sh2[1])
        # (a) a df>=2 connector keeps its slot even when > k_slots higher-idf df==1 words compete for it
        texts = corpus()
        texts[0] = "qent ba " + " ".join(f"uniq{j}" for j in range(10))
        cbank, cact, _ = build(texts, enc, k_slots=8)
        self.assertEqual(int(cbank.slot_mask[0].sum()), 8)
        self.assertEqual(cbank.slot_tid[0][cbank.slot_is_bridge[0]].tolist(), [enc._tid("ba")])
        self.assertTrue(np.all(cbank.slot_tid[1:][~cbank.slot_mask[1:]] == -1))
        c = cbank.score_two_hop("qent", enc, cact, allow_unverified=True)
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
            with self.assertRaisesRegex(ValueError, "content_sha256 mismatch"):  # G stripped under a seal: tampered
                SalientBank.load(Path(td) / "v1.npz")
            v1_meta = json.loads(str(v1_arrays["metadata_json"]))
            v1_meta.pop("content_sha256")  # a genuine legacy v1 file predates the seal
            v1_arrays["metadata_json"] = np.array(json.dumps(v1_meta, sort_keys=True))
            np.savez(Path(td) / "v1.npz", **v1_arrays)
            v1 = SalientBank.load(Path(td) / "v1.npz")
        self.assertTrue(back.integrity_verified)
        self.assertFalse(v1.integrity_verified)  # loads, but only for explicit allow_unverified scoring
        self.assertEqual(back.metadata(), g.metadata())
        for k in SalientBank._ARRAYS + SalientBank._G_ARRAYS:
            np.testing.assert_array_equal(getattr(back, k), getattr(g, k))
        a = g.score_one_pass("qent", enc, act, allow_unverified=True)
        b = back.score_one_pass("qent", enc, act, allow_unverified=True)
        for k in ("u_scores", "g_scores", "total_scores"):
            np.testing.assert_allclose(a[k], b[k], atol=1e-5)
        self.assertEqual((a["ranked_total"], a["ranked_g"]), (b["ranked_total"], b["ranked_g"]))
        self.assertEqual((v1.r_slots, v1.metadata()["r_slots"], v1.g_slots_q.shape), (0, 0, (16, 0, DIM)))
        u_only = g.score_one_pass("qent", enc, act, use_world_state=False, allow_unverified=True)
        np.testing.assert_allclose(v1.score_one_pass("qent", enc, act, allow_unverified=True)["total_scores"],
                                   u_only["total_scores"], atol=1e-6)
        self.assertFalse(u_only["g_scores"].any())
        np.testing.assert_allclose(v1.score_two_hop("qent", enc, act, allow_unverified=True)["total_scores"],
                                   bank.score_two_hop("qent", enc, act, allow_unverified=True)["total_scores"],
                                   atol=1e-6)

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
            a = g.score_one_pass(q, enc, act, allow_unverified=True)
            b = pg.score_one_pass(q, enc, act, allow_unverified=True)
            sb = dict(zip(b["unit_ids"], b["g_scores"].tolist()))
            self.assertLess(max(abs(v - sb[u]) for u, v in zip(a["unit_ids"], a["g_scores"].tolist())), 1e-5)
            self.assertEqual(a["ranked_g"], b["ranked_g"])
            self.assertEqual(a["ranked_total"], b["ranked_total"])

    def test_world_state_one_pass_bridge_swap_and_custody(self) -> None:
        bank, act, enc = build(corpus())
        g = bank.compile_world_state(r_slots=4)  # query-blind: compiled before any query is seen
        self.assertGreaterEqual(int(g.g_slot_mask.any(axis=1).sum()), 2)
        o = g.score_one_pass("qent", enc, act, allow_unverified=True)
        gs = dict(zip(o["unit_ids"], o["g_scores"].tolist()))
        self.assertGreater(gs[1], gs[2])  # u1 reached in ONE pass via G (u0's "qent" context near "ba")
        self.assertEqual((o["ranked_g"][0], o["ranked_hop2"]), (1, o["ranked_g"]))
        self.assertIs(o["hop2_scores"], o["g_scores"])
        self.assertIs(o["bindings"], g.bindings)  # all admitted -> zero-copy view
        sbank, sact, _ = build(corpus(swap=True), enc)
        s = sbank.compile_world_state(r_slots=4).score_one_pass("qent", enc, sact, allow_unverified=True)
        sgs = dict(zip(s["unit_ids"], s["g_scores"].tolist()))
        self.assertGreater(sgs[2], sgs[1])  # bridge swapped in u0 -> G now points at u2
        no1 = {u: b for u, b in act.items() if u != 1}
        out = g.score_one_pass("qent", enc, no1, allow_unverified=True)
        self.assertEqual((out["n_admitted"], out["n_excluded"], out["g_fenced"]), (15, 1, True))
        self.assertTrue(np.all(out["g_scores"] == 0.0))  # G fenced fail-closed until recompiled
        for key in ("unit_ids", "ranked_u", "ranked_g", "ranked_total"):
            self.assertNotIn(1, out[key])
        bad = {**act, 1: "0" * 64}
        bad_out = g.score_one_pass("qent", enc, bad, allow_unverified=True)
        self.assertTrue(bad_out["g_fenced"] and np.all(bad_out["g_scores"] == 0.0))
        self.assertNotIn(1, bad_out["ranked_total"])
        added = {**act, 99: "f" * 64}
        added_out = g.score_one_pass("qent", enc, added, allow_unverified=True)
        self.assertEqual((added_out["n_admitted"], added_out["n_excluded"],
                          added_out["n_active_unrepresented"], added_out["g_fenced"]), (16, 0, 1, True))
        self.assertTrue(np.all(added_out["g_scores"] == 0.0))
        np.testing.assert_allclose(added_out["u_scores"], o["u_scores"], atol=1e-6)
        u_only_added = g.score_one_pass("qent", enc, added, use_world_state=False, allow_unverified=True)
        self.assertFalse(u_only_added["g_fenced"])
        same = g.score_one_pass("qent", enc, act, expected_epoch_id=g.epoch_id, allow_unverified=True)
        self.assertFalse(same["g_fenced"])
        np.testing.assert_array_equal(same["g_scores"], o["g_scores"])
        # epoch rotated -> fence G
        rot = g.score_one_pass("qent", enc, act, expected_epoch_id=g.epoch_id + 1, allow_unverified=True)
        self.assertTrue(rot["g_fenced"] and np.all(rot["g_scores"] == 0.0))
        np.testing.assert_allclose(rot["u_scores"], o["u_scores"], atol=1e-6)


    def test_score_one_pass_expected_provenance_gates_rows_and_g(self) -> None:
        """P0: serving enforces maintenance's provenance invariant. A row is scored (and G stays unfenced) only when
        its recorded span digest and census whole-file digest are valid 64-hex and equal the live expectation."""
        srcs = {f"s{i:02d}.txt": t.encode() for i, t in enumerate(corpus(12))}
        snap = AtlasSnapshot.build_from_sources(sorted(srcs.items()), HashingEncoder(dim=32), enable_moments=False)
        public = public_pointers({int(u): snap.pointers[int(u)] for u in snap.active_ids})
        census = snap.freeze().source_census
        act = {u: p.binding_sha256 for u, p in public.items()}
        tenc = FakeTokenEncoder()
        synced, _ = SalientBank.sync_from_snapshot(snap, srcs, tenc, k_slots=8, df_max_frac=0.3)
        g = synced.compile_world_state(r_slots=4)
        exp = expected_provenance_map(public, census)
        self.assertEqual(set(exp), set(public))
        self.assertFalse(g.has_unverified_rows(public, census))
        ok = g.score_one_pass("qent", tenc, act, expected_provenance=exp)
        self.assertEqual((ok["n_excluded"], ok["g_fenced"]), (0, False))
        self.assertGreater(float(ok["g_scores"].max()), 0.0)  # non-vacuous: G actually contributes
        np.testing.assert_allclose(ok["total_scores"],
                                   g.score_one_pass("qent", tenc, act, allow_unverified=True)["total_scores"], atol=1e-6)
        hop2_ok = g.score_two_hop("qent", tenc, act, expected_provenance=exp)
        self.assertEqual((hop2_ok["n_admitted"], hop2_ok["n_excluded"]), (len(public), 0))
        np.testing.assert_allclose(hop2_ok["total_scores"],
                                   g.score_two_hop("qent", tenc, act, allow_unverified=True)["total_scores"],
                                   atol=1e-6)

        def with_prov(bank: SalientBank, span: list[str], src: list[str]) -> SalientBank:
            arrays = {k: getattr(bank, k) for k in SalientBank._ARRAYS + SalientBank._G_ARRAYS}
            arrays.update(span_sha256=np.asarray(span, dtype="<U64"), source_sha256=np.asarray(src, dtype="<U64"))
            return SalientBank({k: v for k, v in bank.metadata().items() if k != "format"}, arrays)

        span, src = g.span_sha256.tolist(), g.source_sha256.tolist()
        stale_u = int(g.unit_ids[1])
        stale = with_prov(g, span, ["f" * 64 if i == 1 else s for i, s in enumerate(src)])  # stale census digest
        blank = with_prov(g, [""] * len(g), [""] * len(g))  # build()-style unverified provenance, same everything
        for bad, excluded in ((stale, {stale_u}), (blank, set(public))):
            self.assertTrue(bad.has_unverified_rows(public, census))
            out = bad.score_one_pass("qent", tenc, act, expected_provenance=exp)
            self.assertEqual(set(public) - set(out["unit_ids"]), excluded)  # excluded from direct scoring
            self.assertEqual((out["n_excluded"], out["g_fenced"]), (len(excluded), True))  # and from G
            self.assertFalse(np.any(out["g_scores"]))
            hop2_out = bad.score_two_hop("qent", tenc, act, expected_provenance=exp)
            self.assertEqual(set(public) - set(hop2_out["unit_ids"]), excluded)
            self.assertEqual((hop2_out["n_admitted"], hop2_out["n_excluded"]),
                             (len(public) - len(excluded), len(excluded)))
            # only the provenance gate fires
            self.assertFalse(bad.score_one_pass("qent", tenc, act, allow_unverified=True)["g_fenced"])
        # An expectation of empty digests never admits an empty-provenance row (validity, not just equality).
        hollow = blank.score_one_pass("qent", tenc, act, expected_provenance={u: ("", "") for u in public})
        self.assertEqual(hollow["n_admitted"], 0)
        self.assertEqual(blank.score_two_hop("qent", tenc, act,
                                             expected_provenance={u: ("", "") for u in public})["n_admitted"], 0)
        # A unit absent from the expectation (e.g. no census digest) is never served.
        partial = g.score_one_pass("qent", tenc, act, expected_provenance={u: v for u, v in exp.items() if u != stale_u})
        self.assertNotIn(stale_u, partial["unit_ids"])
        self.assertTrue(partial["g_fenced"])
        partial_hop2 = g.score_two_hop("qent", tenc, act,
                                       expected_provenance={u: v for u, v in exp.items() if u != stale_u})
        self.assertNotIn(stale_u, partial_hop2["unit_ids"])
        self.assertTrue(g.has_unverified_rows(public, {k: v for k, v in census.items()
                                                        if k != public[stale_u].source_id}))
        # A real build() bank carries no verified provenance: never servable against the snapshot.
        uids = sorted(public)
        raw = SalientBank.build(uids, [act[u] for u in uids],
                                [srcs[public[u].source_id][public[u].byte_start:public[u].byte_end].decode()
                                 for u in uids], tenc, source_ids=[public[u].source_id for u in uids], k_slots=8,
                                epoch_id=int(snap.epoch_id), df_max_frac=0.3).compile_world_state(r_slots=4)
        self.assertTrue(raw.has_unverified_rows(public, census))
        self.assertEqual(raw.score_one_pass("qent", tenc, act, expected_provenance=exp)["n_admitted"], 0)
        self.assertEqual(raw.score_two_hop("qent", tenc, act, expected_provenance=exp)["n_admitted"], 0)

    def test_empty_bank_recovery_rebuilds_a_fresh_idf_table(self) -> None:
        """P1: a same-epoch EMPTY bank must never lend its empty IDF table to newly verified rows."""
        srcs = {f"s{i:02d}.txt": t.encode() for i, t in enumerate(corpus(12))}
        snap = AtlasSnapshot.build_from_sources(sorted(srcs.items()), HashingEncoder(dim=32), enable_moments=False)
        tenc = FakeTokenEncoder()
        empty, rep0 = SalientBank.sync_from_snapshot(snap, {}, tenc, k_slots=8, df_max_frac=0.3)  # nothing readable
        self.assertEqual((len(empty), empty.idf_token_ids.size, rep0["skipped_missing"]), (0, 0, 12))
        # Precondition: every reuse key matches, so only the fix forces the fresh rebuild below.
        self.assertEqual((empty.model_id, empty.k_slots, empty.epoch_id, empty.df_max_frac),
                         (tenc.model_id, 8, int(snap.epoch_id), 0.3))
        same, rep_noop = SalientBank.sync_from_snapshot(snap, {}, tenc, existing=empty, k_slots=8, df_max_frac=0.3)
        self.assertIs(same, empty)  # empty -> empty stays a clean no-op
        self.assertEqual(rep_noop["rebuilt_epoch"], 0)
        bank, rep = SalientBank.sync_from_snapshot(snap, srcs, tenc, existing=empty, k_slots=8, df_max_frac=0.3)
        self.assertEqual((len(bank), rep["encoded"], rep["rebuilt_epoch"]), (12, 12, 1))
        self.assertGreater(bank.idf_token_ids.size, 0)
        self.assertGreater(float(bank.idf_weights.max()), 0.0)
        self.assertEqual(bank.n_idf_docs, 12)
        self.assertTrue(bank.slot_is_bridge.any())  # df>=2 connectors classified from a real table
        fresh, _ = SalientBank.sync_from_snapshot(snap, srcs, FakeTokenEncoder(), k_slots=8, df_max_frac=0.3)
        for name in SalientBank._ARRAYS:
            np.testing.assert_array_equal(getattr(bank, name), getattr(fresh, name), err_msg=name)

    def test_content_seal_detects_tamper_and_unsealed_banks_fail_closed(self) -> None:
        """P0: save() seals metadata + every U/G array with `content_sha256`; load() refuses any mismatch. A file
        without a seal loads UNSEALED: never served, never provenance-current, never reused by sync. score_one_pass
        refuses to score without `expected_provenance` unless `allow_unverified=True`, and never scores an unsealed
        bank against a provenance expectation."""
        srcs = {f"s{i:02d}.txt": t.encode() for i, t in enumerate(corpus(12))}
        snap = AtlasSnapshot.build_from_sources(sorted(srcs.items()), HashingEncoder(dim=32), enable_moments=False)
        public = public_pointers({int(u): snap.pointers[int(u)] for u in snap.active_ids})
        census = snap.freeze().source_census
        act = {u: p.binding_sha256 for u, p in public.items()}
        exp = expected_provenance_map(public, census)
        tenc = FakeTokenEncoder()
        synced, _ = SalientBank.sync_from_snapshot(snap, srcs, tenc, k_slots=8, df_max_frac=0.3)
        g = synced.compile_world_state(r_slots=4)
        self.assertTrue(g.g_slot_mask.any())  # non-vacuous G tamper target
        empty, _ = SalientBank.sync_from_snapshot(snap, {}, tenc, k_slots=8, df_max_frac=0.3)
        with self.assertRaisesRegex(ValueError, "requires expected_provenance"):  # fail-closed default
            g.score_one_pass("qent", tenc, act)
        n_before = tenc.n_encoded
        with self.assertRaisesRegex(ValueError, "requires expected_provenance"):
            g.score_two_hop("qent", tenc, act)
        self.assertEqual(tenc.n_encoded, n_before)  # admission rejects before query encoding
        with tempfile.TemporaryDirectory() as td:
            # Round trip: uncompiled, compiled, compiled with r_slots=0, and empty banks all verify.
            for label, b in (("u", synced), ("g", g), ("r0", synced.compile_world_state(r_slots=0)), ("empty", empty)):
                back = SalientBank.load(b.save(Path(td) / f"{label}.npz"))
                self.assertTrue(back.integrity_verified, label)
                self.assertEqual((back.content_sha256(), back.metadata()), (b.content_sha256(), b.metadata()), label)
                for name in SalientBank._ARRAYS + SalientBank._G_ARRAYS:
                    np.testing.assert_array_equal(getattr(back, name), getattr(b, name), err_msg=f"{label}:{name}")
            path = g.save(Path(td) / "salient_v2.npz")
            with np.load(path) as z:
                good = {k: z[k] for k in z.files}
            meta = json.loads(str(good["metadata_json"]))
            self.assertRegex(meta["content_sha256"], r"^[0-9a-f]{64}$")

            def write(**over: Any) -> Path:
                np.savez(path, **{**good, **over})
                return path

            def with_meta(**over: Any) -> np.ndarray:
                return np.array(json.dumps({**meta, **over}, sort_keys=True))

            # A single flipped element of U or G, an edited metadata field, or a malformed seal: refused.
            for name in ("slots_q", "g_slots_q"):
                arr = good[name].copy()
                idx = np.argwhere(arr != 0)[0] if name == "slots_q" else np.argwhere(g.g_slot_mask)[0]
                flat = int(np.ravel_multi_index(tuple(idx), arr.shape[:len(idx)])) * int(np.prod(arr.shape[len(idx):]))
                old = int(arr.flat[flat])
                arr.flat[flat] = old - 1 if old > -127 else old + 1
                self.assertNotEqual(int(arr.flat[flat]), old)
                with self.assertRaisesRegex(ValueError, r"integrity check failed \(content_sha256 mismatch\)"):
                    SalientBank.load(write(**{name: arr}))
            for bad_meta in (with_meta(epoch_id=int(meta["epoch_id"]) + 1), with_meta(content_sha256="0" * 64),
                             with_meta(content_sha256=meta["content_sha256"].upper()), with_meta(content_sha256=None)):
                with self.assertRaisesRegex(ValueError, "content_sha256 mismatch"):
                    SalientBank.load(write(metadata_json=bad_meta))
            self.assertTrue(SalientBank.load(write()).integrity_verified)  # the untouched file still verifies
            # Seal stripped: loads UNSEALED and fails closed everywhere.
            unsealed_meta = {k: v for k, v in meta.items() if k != "content_sha256"}
            bare = SalientBank.load(write(metadata_json=np.array(json.dumps(unsealed_meta, sort_keys=True))))
            self.assertFalse(bare.integrity_verified)
            for name in SalientBank._ARRAYS + SalientBank._G_ARRAYS:  # same contents, only the seal is gone
                np.testing.assert_array_equal(getattr(bare, name), getattr(g, name), err_msg=name)
            self.assertFalse(g.has_unverified_rows(public, census))
            self.assertTrue(bare.has_unverified_rows(public, census))  # cli.py refuses to serve it
            self.assertTrue(bare.has_unverified_rows({}, census))  # even with nothing live
            self.assertFalse(bare.provenance_current(snap))  # maintain never takes its no-op shortcut
            with self.assertRaisesRegex(ValueError, "unsealed"):
                bare.score_one_pass("qent", tenc, act, expected_provenance=exp)
            with self.assertRaisesRegex(ValueError, "unsealed"):
                bare.score_one_pass("qent", tenc, act, expected_provenance=exp, allow_unverified=True)
            n_before = tenc.n_encoded
            with self.assertRaisesRegex(ValueError, "unsealed"):
                bare.score_two_hop("qent", tenc, act, expected_provenance=exp)
            self.assertEqual(tenc.n_encoded, n_before)  # unsealed bank is rejected before query encoding
            with self.assertRaisesRegex(ValueError, "requires expected_provenance"):
                bare.score_one_pass("qent", tenc, act)
            with self.assertRaisesRegex(ValueError, "requires expected_provenance"):
                bare.score_two_hop("qent", tenc, act)
            self.assertFalse(bare.compile_world_state(r_slots=4).integrity_verified)  # never laundered by compile
            with np.load(bare.save(Path(td) / "re.npz")) as z:
                self.assertNotIn("content_sha256", json.loads(str(z["metadata_json"])))
            self.assertFalse(SalientBank.load(Path(td) / "re.npz").integrity_verified)  # nor by load/save
            # sync never reuses rows (or IDF, or a no-op return) from an unsealed bank: fresh, sealed rebuild.
            n_before = tenc.n_encoded
            healed, rep = SalientBank.sync_from_snapshot(snap, srcs, tenc, existing=bare, k_slots=8, df_max_frac=0.3)
            self.assertEqual((rep["reused"], rep["encoded"], rep["rebuilt_epoch"]), (0, len(public), 1))
            self.assertEqual(tenc.n_encoded - n_before, len(public))
            self.assertTrue(healed.integrity_verified and healed.provenance_current(snap))
            for name in SalientBank._ARRAYS:
                np.testing.assert_array_equal(getattr(healed, name), getattr(synced, name), err_msg=name)
            ok = healed.compile_world_state(r_slots=4).score_one_pass("qent", tenc, act, expected_provenance=exp)
            self.assertEqual((ok["n_excluded"], ok["g_fenced"]), (0, False))
            # An unsealed EMPTY bank is not a clean no-op either.
            unsealed_empty = SalientBank.load(SalientBank(
                {k: v for k, v in empty.metadata().items() if k != "format"},
                {k: getattr(empty, k) for k in SalientBank._ARRAYS + SalientBank._G_ARRAYS},
                integrity_verified=False).save(Path(td) / "e.npz"))
            self.assertFalse(unsealed_empty.integrity_verified or unsealed_empty.provenance_current(snap))
            # P1: the seal hashes each array's ORIGINAL shape, so a 1-row column squeezed (1,) -> () is refused
            # (np.ascontiguousarray would silently promote the 0-D array back to (1,) and match the seal).
            shared = ("idf_token_ids", "idf_weights", "idf_df")
            one = SalientBank({k: v for k, v in g.metadata().items() if k != "format"},
                              {k: getattr(g, k) if k in shared else getattr(g, k)[:1]
                               for k in SalientBank._ARRAYS + SalientBank._G_ARRAYS})
            self.assertEqual(len(one), 1)
            one_path = one.save(Path(td) / "one.npz")
            with np.load(one_path) as z:
                one_good = {k: z[k] for k in z.files}
            self.assertTrue(SalientBank.load(one_path).integrity_verified)
            for name in ("bindings", "summary_s", "g_summary_s"):
                self.assertEqual(one_good[name].shape, (1,), name)
                np.savez(one_path, **{**one_good, name: one_good[name].reshape(())})
                with self.assertRaisesRegex(ValueError, r"integrity check failed \(content_sha256 mismatch\)"):
                    SalientBank.load(one_path)
            again, rep_e = SalientBank.sync_from_snapshot(snap, {}, tenc, existing=unsealed_empty, k_slots=8,
                                                          df_max_frac=0.3)
            self.assertIsNot(again, unsealed_empty)
            self.assertTrue(again.integrity_verified)
            self.assertEqual(rep_e["rebuilt_epoch"], 1)

if __name__ == "__main__":
    unittest.main()
