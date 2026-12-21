"""CPU tests for the neighbor-contextualized persistent KV benchmark (atlas.benchmarks.eval_neighbor_ctx_kv)."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from atlas.benchmarks import eval_neighbor_ctx_kv as nk

ROOT = Path(__file__).resolve().parents[2]


def _ptok() -> nk.PromptTokenizer:
    return nk.PromptTokenizer(nk.SmokeTokenizer())


class _RT:
    """CPU runtime stand-in; optionally trips its watchdog at a given checkpoint label suffix."""

    def __init__(self, trip_suffix: str | None = None) -> None:
        self.trip_suffix, self.labels, self.breaths = trip_suffix, [], []

    def checkpoint(self, label: str) -> None:
        self.labels.append(label)
        if self.trip_suffix is not None and label.endswith(self.trip_suffix):
            raise RuntimeError(f"Watchdog tripped before {label!r}")

    def breathe(self, label: str = "") -> None:
        self.breaths.append(label)

    def check_ram(self) -> float:
        return 0.0

    def burst(self):
        import contextlib
        return contextlib.nullcontext()


class PanelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ptok = _ptok()
        self.rows = nk.synthetic_rows(14)

    def test_retrieval_filters_and_exclusions(self):
        panel = nk.build_panel(self.rows, self.ptok.encode, n_eval=8, n_calib=3)
        self.assertEqual(panel["n_qualifying"], 14)
        self.assertEqual(panel["exclusions"], {"ok": 14, "same_title": 1, "answer_leaks_h1_or_question": 2,
                                               "not_2hop": 1})
        by_id = {r["id"]: r for r in self.rows}
        for split in ("calib10", "eval120"):
            for rec in panel["splits"][split]:
                row = by_id[rec["id"]]
                docs = [nk.render_doc(p) for p in row["paragraphs"]]
                h1, h2 = rec["h1"], rec["h2"]
                rq = nk.bm25_rank(row["question"], docs)
                self.assertEqual(rq[0], h1)  # K=1
                self.assertNotEqual(rq[0], h2)
                self.assertEqual(nk.bm25_rank(docs[h1], docs, exclude=(h1,))[0], h2)  # nb@1, query-blind
                self.assertNotEqual(row["paragraphs"][h1]["title"].lower(), row["paragraphs"][h2]["title"].lower())
                ans = rec["answers"]
                self.assertTrue(nk.contains_answer(row["paragraphs"][h2]["paragraph_text"], ans))
                for text in (docs[h1], row["question"], docs[rec["rand_nb"]]):
                    self.assertFalse(nk.contains_answer(text, ans))
                self.assertNotIn(rec["rand_nb"], (h1, h2))
        for kind, why in (("same_title", "same_title"), ("leak_h1", "answer_leaks_h1_or_question"),
                          ("leak_question", "answer_leaks_h1_or_question"), ("three_hop", "not_2hop")):
            self.assertEqual(nk.qualify(nk.synthetic_row(42, kind))[1], why)

    def test_deterministic_ties_and_disjoint_splits(self):
        self.assertEqual(nk.bm25_rank("alpha", ["alpha beta", "alpha beta", "gamma"]), [0, 1, 2])
        self.assertEqual(nk.bm25_rank("zzz", ["a b", "c d", "e f"]), [0, 1, 2])  # all-zero scores: index order
        # rand_nb: equal-length answer-free distractors -> smallest index; an answer-bearing one is skipped.
        row = nk.synthetic_row(2)
        h1, h2 = (int(d["paragraph_support_idx"]) for d in row["question_decomposition"])
        others = [j for j in range(8) if j not in (h1, h2)]
        for k, j in enumerate(others):
            row["paragraphs"][j]["title"] = f"Note {k:02d}"
            row["paragraphs"][j]["paragraph_text"] = f"Plain filler paragraph number {k:02d} about weather."
        self.assertEqual(nk.qualify(row)[0]["rand_nb"], others[0])
        row["paragraphs"][others[0]]["paragraph_text"] = f"Plain filler mentioning {row['answer']}."
        self.assertEqual(nk.qualify(row)[0]["rand_nb"], others[1])
        a = nk.build_panel(self.rows, self.ptok.encode, n_eval=8, n_calib=3)
        b = nk.build_panel(copy.deepcopy(self.rows), self.ptok.encode, n_eval=8, n_calib=3)
        self.assertEqual(a["panel_sha256"], b["panel_sha256"])
        ev, cal = [r["id"] for r in a["splits"]["eval120"]], [r["id"] for r in a["splits"]["calib10"]]
        qual = [r["id"] for r in self.rows if nk.qualify(r)[0] is not None]
        self.assertEqual(ev, qual[:8])
        self.assertEqual(len(cal), 3)
        self.assertFalse(set(ev) & set(cal))
        self.assertTrue(set(cal) <= set(qual[8:]))
        lens = sorted(r["char_len_h1_h2"] for r in a["splits"]["calib10"])
        rest = sorted(nk.qualify(r)[0]["char_len_h1_h2"] for r in self.rows if r["id"] in qual[8:])
        self.assertEqual((lens[0], lens[-1]), (rest[0], rest[-1]))  # deciles span shortest..longest
        with self.assertRaises(RuntimeError):
            nk.build_panel(self.rows, None, n_eval=12, n_calib=3)  # 15 > 14 qualifying: never shrink


class CounterfactualTests(unittest.TestCase):
    def _cf(self, answers, h2_title, h2_text, h1_text="Some unrelated first hop.", q="What?"):
        h1 = {"title": "First", "paragraph_text": h1_text}
        h2 = {"title": h2_title, "paragraph_text": h2_text}
        before = (copy.deepcopy(h1), copy.deepcopy(h2))
        cf, target = nk.make_cf_neighbor(h2, h1, q, answers)
        self.assertEqual((h1, h2), before)  # inputs untouched; only the returned h2 copy changes
        self.assertFalse(nk.contains_answer(f"{cf['title']}\n{cf['paragraph_text']}", answers))
        return cf, target

    def test_year_number_entity_aliases(self):
        self.assertEqual([nk.answer_type(x) for x in ("1847", "2099", "999", "3,200", "Paris", "1990s")],
                         ["year", "year", "number", "number", "entity", "entity"])
        cf, t = self._cf(["1847"], "Mill", "The mill opened in 1847 and closed in 1902.")
        self.assertEqual(t, "1793")  # 1847 collides with the gold itself
        self.assertEqual(cf["paragraph_text"], "The mill opened in 1793 and closed in 1902.")
        cf, t = self._cf(["1871"], "Mill", "Built 1871.", h1_text="Founded 1793 near the river.")
        self.assertEqual(t, "1847")
        cf, t = self._cf(["250"], "Club", "The club had 250 members, then 31.")
        self.assertEqual((t, cf["paragraph_text"]), ("4739", "The club had 4739 members, then 31."))
        with self.assertRaisesRegex(ValueError, "substring"):  # "250" survives inside "2500": fail closed
            nk.make_cf_neighbor({"title": "Club", "paragraph_text": "The club had 250 members; 2500 later."},
                                {"title": "F", "paragraph_text": ""}, "q", ["250"])
        cf, t = self._cf(["The Anderson Tapes", "Anderson Tapes"], "The Anderson Tapes (novel)",
                         "The Anderson Tapes is a novel. anderson tapes sold well near Andersonville.",
                         h1_text="Zorvath Kestrel was a reviewer.")
        self.assertEqual(t, "Marveth Lindor")  # Zorvath collides with h1
        self.assertEqual(cf["title"], "Marveth Lindor (novel)")
        self.assertEqual(cf["paragraph_text"], "Marveth Lindor is a novel. Marveth Lindor sold well near Andersonville.")

    def test_failures_are_value_errors(self):
        with self.assertRaises(ValueError):  # gold only inside a larger word: nothing to replace
            nk.make_cf_neighbor({"title": "X", "paragraph_text": "Andersonville only."},
                                {"title": "Y", "paragraph_text": ""}, "q", ["Anderson"])
        with self.assertRaises(ValueError):
            nk.make_cf_neighbor({"title": "X", "paragraph_text": "a"}, {"title": "Y", "paragraph_text": ""}, "q", ["  "])
        self.assertTrue(nk.mentions_answer("A Parisian cafe", ["Paris"]))  # strict leakage: substring anywhere
        self.assertFalse(nk.contains_answer("A Parisian cafe", ["Paris"]))  # h2 presence / replacement: boundary
        row = nk.synthetic_row(5)
        h1 = int(row["question_decomposition"][0]["paragraph_support_idx"])
        row["paragraphs"][h1]["paragraph_text"] += " See " + row["answer"].split()[0] + "Pexitish notes."
        self.assertEqual(nk.qualify(row)[1], "ok")  # first answer word alone is not the answer
        row["paragraphs"][h1]["paragraph_text"] += " Also " + row["answer"].replace(" ", " ") + "ville."
        self.assertEqual(nk.qualify(row)[1], "answer_leaks_h1_or_question")  # answer inside a larger word
        self.assertEqual(nk.clean_answers({"answer": " Paris ", "answer_aliases": ["", "  ", "paris", "City of Light"]}),
                         ["Paris", "City of Light"])

    def test_normalized_scorer_collisions_and_leakage(self):
        gold = ["Zorvath, Kestrel"]
        h2 = {"title": "Founder", "paragraph_text": "The firm was founded by Zorvath, Kestrel in a workshop."}
        cf, t = self._cf(gold, h2["title"], h2["paragraph_text"])
        # "Zorvath Kestrel" is not a raw substring of the gold but normalizes to it: the EM scorer would count it.
        self.assertEqual(nk.normalize_answer("Zorvath Kestrel"), nk.normalize_answer(gold[0]))
        self.assertNotEqual(t, "Zorvath Kestrel")
        self.assertEqual((t, cf["paragraph_text"]), ("Marveth Lindor",
                                                     "The firm was founded by Marveth Lindor in a workshop."))
        # A candidate occurring as a normalized token sequence (not a raw substring) in h1 is skipped too.
        _cf, t = self._cf(gold, h2["title"], h2["paragraph_text"], h1_text="Marveth, Lindor reviewed it.")
        self.assertEqual(t, "Caldris Vane")
        self.assertTrue(nk.mentions_answer("He met the Zorvath, Kestrel twice.", gold))
        self.assertTrue(nk.mentions_answer("He met Zorvath Kestrel twice.", gold))  # normalized only
        self.assertFalse(nk.mentions_answer("He met Zorvath Kestrels twice.", gold))
        self.assertFalse(nk._norm_contains("anything", "The"))  # empty normalized phrase never matches
        row = nk.synthetic_row(5)
        h1 = int(row["question_decomposition"][0]["paragraph_support_idx"])
        first, last = row["answer"].split()
        row["paragraphs"][h1]["paragraph_text"] += f" Ask {first}, {last}."
        self.assertNotIn(row["answer"].lower(), nk.render_doc(row["paragraphs"][h1]).lower())
        self.assertEqual(nk.qualify(row)[1], "answer_leaks_h1_or_question")


class _TinyModelCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ptok = _ptok()
        cls.panel = nk.build_panel(nk.synthetic_rows(8), cls.ptok.encode, n_eval=4, n_calib=2)
        cls.reader = nk.joint_reader(nk.tiny_donor())
        cls.cfg = {"max_new_tokens": 6, "eos_token_id": [2], "pad_token_id": 0}
        cls.rec = cls.panel["splits"]["eval120"][0]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.reader.remove_hooks()


class SlicingTests(_TinyModelCase):
    def test_token_exact_segments_and_pinned_positions(self):
        r = nk.render_arms(self.rec, self.ptok)
        P, h1 = r["P"], r["seg"]["h1"]
        self.assertEqual(r["pre"], self.ptok.encode(self.ptok.header))
        for name, v in r["variants"].items():
            self.assertEqual(v["ids"][:P], r["pre"])
            self.assertEqual(v["ids"][v["h1_start"]:v["h1_end"]], h1)
            self.assertEqual(v["ids"][v["h1_end"]:], r["suf"])
            self.assertEqual(v["prefix"], v["ids"][:v["h1_end"]])
            self.assertEqual(v["pinned"], list(range(P)) + list(range(v["h1_start"], v["h1_end"])))
            self.assertFalse(set(v["pinned"]) & set(range(P, v["h1_start"])))  # zero neighbor tokens kept
            self.assertTrue(v["retok_exact"])
        self.assertEqual(r["nb_trunc"], r["seg"]["nb"][:len(h1)])
        self.assertLessEqual(len(r["nb_trunc"]), len(h1))
        self.assertEqual(r["variants"]["nb_h1"]["ids"][P:r["variants"]["nb_h1"]["h1_start"]], r["seg"]["nb"])
        self.assertEqual(r["lengths"]["delta_cf_toks"], len(r["seg"]["cf"]) - len(r["seg"]["nb"]))

    def test_preamble_kv_zero_leakage(self):
        rt = _RT()
        # Equal-length neighbors (same GEMM shapes): preamble KV must be bit-identical.
        rec = copy.deepcopy(self.rec)
        nb = rec["nb_doc"]["paragraph_text"]
        rec["rand_doc"] = {"title": rec["nb_doc"]["title"],
                           "paragraph_text": " ".join("Lorem" if w.isalpha() else w for w in nb.split(" "))}
        r = nk.render_arms(rec, self.ptok)
        self.assertEqual(len(r["seg"]["rand"]), len(r["seg"]["nb"]))
        self.assertEqual(len(r["seg"]["cf"]), len(r["seg"]["nb"]))
        mems = {n: nk.compile_memory(self.reader, r["variants"][n]["prefix"], r["variants"][n]["pinned"], rt, n)
                for n in ("nb_h1", "rand_h1", "cf_h1")}
        P = r["P"]
        for n in ("rand_h1", "cf_h1"):
            # Layer-0 K/V depend only on the token; deeper h1 slots must carry the (different) neighbor context.
            self.assertTrue(any(not torch.equal(k[:, :, P:], mems["nb_h1"].native_kv[l][0][:, :, P:])
                                for l, (k, _v) in mems[n].native_kv.items() if l > 0))
            self.assertEqual(mems[n].slot_positions.tolist(), r["variants"][n]["pinned"])
            self.assertEqual(mems[n].prefix_len, r["variants"][n]["h1_end"])
            for l, (k, v) in mems[n].native_kv.items():
                self.assertEqual(k.shape[2], P + len(r["seg"]["h1"]))
                self.assertTrue(torch.equal(k[:, :, :P], mems["nb_h1"].native_kv[l][0][:, :, :P]))
                self.assertTrue(torch.equal(v[:, :, :P], mems["nb_h1"].native_kv[l][1][:, :, :P]))
        # Unequal lengths (h1_only included): identical up to FP32 GEMM rounding.
        chk = nk.preamble_and_roundtrip_check(self.reader, nk.render_arms(self.rec, self.ptok), self.cfg, rt, "t")
        self.assertTrue(chk["preamble_kv_ok"] and chk["pinned_budget_ok"] and chk["zero_neighbor_slots_retained"])
        self.assertLessEqual(chk["preamble_kv_max_abs_diff"], 1e-5)

    def test_real_qwen_chat_template_split(self):
        d = nk._discover("Qwen--Qwen3-4B") or nk._discover("Qwen--Qwen3-1.7B")
        if d is None:
            self.skipTest("no cached Qwen3 tokenizer")
        from transformers import AutoTokenizer
        pt = nk.PromptTokenizer(AutoTokenizer.from_pretrained(str(d), local_files_only=True))
        self.assertTrue(pt.header.startswith("<|im_start|>system\n" + nk.SYSTEM_PROMPT))
        self.assertTrue(pt.header.endswith("<|im_start|>user\nContext:\n"))
        self.assertEqual(pt.tail, "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        r = nk.render_arms(self.rec, pt)  # full_text() asserts equality with the template's own rendering
        self.assertTrue(all(r["retok_exact"].values()))


class ParityTests(_TinyModelCase):
    def test_multi_token_parity_and_reload(self):
        rt = _RT()
        r = nk.render_arms(self.rec, self.ptok)
        p = nk.parity_item(self.reader, r, self.cfg, rt, "p")
        self.assertTrue(p["finite"])
        self.assertGreaterEqual(p["teacher_forced_steps"], 4)
        self.assertLess(p["first_token_max_abs_logit_diff"], 1e-4)
        self.assertLess(p["teacher_forced_max_abs_logit_diff"], 1e-4)
        self.assertEqual(p["greedy_token_match_rate"], 1.0)
        self.assertEqual(p["oracle_tokens"], p["joint_tokens"])
        # Query-blind compile -> CPU bytes -> reload gives the identical memory and generation.
        v = r["variants"]["nb_h1"]
        mem = nk.compile_memory(self.reader, v["prefix"], v["pinned"], rt, "c")
        ids = nk._as_ids(r["suf"], "cpu")
        g1 = nk._greedy_generate(self.reader, ids, mem, **nk._gen_kwargs(self.cfg, rt))
        mem2 = nk.memory_from_bytes(nk.memory_to_cpu_bytes(mem), "cpu")
        self.assertTrue(torch.equal(mem2.slot_positions, mem.slot_positions))
        self.assertEqual(mem2.prefix_len, mem.prefix_len)
        g2 = nk._greedy_generate(self.reader, ids, mem2, **nk._gen_kwargs(self.cfg, rt))
        self.assertEqual(g1, g2)
        chk = nk.preamble_and_roundtrip_check(self.reader, r, self.cfg, rt, "rt")
        self.assertTrue(chk["roundtrip_kv_bit_identical"] and chk["roundtrip_same_generation"])
        par = nk.run_parity(self.reader, self.ptok, self.panel["splits"]["eval120"], self.cfg, rt)
        self.assertTrue(par["passed"])
        self.assertEqual(len(par["items"]), 2)


class GateHardeningTests(_TinyModelCase):
    """Streamed preamble gate, strict finiteness / exact-slot checks, tolerance validation and short-EOS forcing."""

    def _patched_compile(self, mutate):
        """compile_memory wrapper applying mutate(name, mem, P) to each compiled variant (by tag suffix)."""
        orig = nk.compile_memory

        def wrapped(reader, prefix, pinned, rt, tag):
            mem = orig(reader, prefix, pinned, rt, tag)
            name = next((n for n in ("h1_only", "nb_h1", "rand_h1", "cf_h1") if tag.endswith(n)), None)
            return mutate(name, mem) or mem if name is not None else mem
        from unittest import mock
        return mock.patch.object(nk, "compile_memory", side_effect=wrapped)

    def test_streamed_one_variant_alive_and_paced(self):
        import gc
        import weakref
        rt, r = _RT(), nk.render_arms(self.rec, self.ptok)
        alive = []

        def track(name, mem):
            gc.collect()
            live = [n for n, ref in alive if ref() is not None]
            self.assertEqual(live, [], f"{live} still alive when {name} was compiled")
            alive.append((name, weakref.ref(mem.native_kv[0][0])))
        with self._patched_compile(track):
            chk = nk.preamble_and_roundtrip_check(self.reader, r, self.cfg, rt, "t")
        self.assertEqual([n for n, _ in alive], ["h1_only", "nb_h1", "rand_h1", "cf_h1"])
        self.assertEqual(rt.breaths, ["parity_reload_orig", "parity_reload", "parity_pre_h1", "parity_pre_nb_h1",
                                      "parity_pre_rand_h1", "parity_pre_cf_h1"])
        self.assertEqual(chk["roundtrip_variant"], "h1_only")
        self.assertTrue(chk["roundtrip_kv_bit_identical"] and chk["roundtrip_same_generation"])
        for name, c in chk["variants"].items():
            self.assertTrue(c["slot_positions_exact"] and c["kv_len_exact"] and c["prefix_len_exact"]
                            and c["neighbor_gap_ok"] and c["kv_finite"], name)
        self.assertTrue(chk["preamble_kv_ok"] and chk["kv_finite"] and chk["pinned_budget_ok"]
                        and chk["zero_neighbor_slots_retained"])

    def test_nonfinite_kv_fails_closed(self):
        r = nk.render_arms(self.rec, self.ptok)
        P = r["P"]

        def nan_h1_slot(name, mem):  # NaN in an h1 slot of cf (outside the compared preamble slice)
            if name == "cf_h1":
                mem.native_kv[1][1][0, 0, P, 0] = float("nan")
        with self._patched_compile(nan_h1_slot):
            chk = nk.preamble_and_roundtrip_check(self.reader, r, self.cfg, _RT(), "t")
        self.assertFalse(chk["variants"]["cf_h1"]["kv_finite"])
        self.assertTrue(math.isfinite(chk["preamble_kv_max_abs_diff"]))
        self.assertFalse(chk["kv_finite"] or chk["preamble_kv_ok"])

        def nan_preamble(name, mem):  # NaN inside the compared slice: must not be dropped by a Python max()
            if name == "rand_h1":
                mem.native_kv[2][0][0, 1, 0, 3] = float("nan")
        with self._patched_compile(nan_preamble):
            chk = nk.preamble_and_roundtrip_check(self.reader, r, self.cfg, _RT(), "t")
        self.assertTrue(math.isnan(chk["variants"]["rand_h1"]["max_abs_diff"]))
        self.assertTrue(math.isnan(chk["preamble_kv_max_rel_diff"]))
        self.assertFalse(chk["preamble_kv_ok"])
        with self._patched_compile(nan_preamble):
            par = nk.run_parity(self.reader, self.ptok, self.panel["splits"]["eval120"], self.cfg, _RT())
        self.assertFalse(par["passed"])

    def test_exact_slots_lengths_prefix_and_gap(self):
        r = nk.render_arms(self.rec, self.ptok)
        P = r["P"]
        cases = {
            "positions": lambda m: setattr(m, "slot_positions", m.slot_positions + 1),
            "prefix_len": lambda m: setattr(m, "prefix_len", m.prefix_len - 1),
            "kv_len": lambda m: m.native_kv.update({1: (m.native_kv[1][0][:, :, :-1], m.native_kv[1][1][:, :, :-1])}),
            "gap": lambda m: setattr(m, "slot_positions", nk.torch.tensor(
                list(range(P)) + [P] + m.slot_positions.tolist()[P + 1:])),
        }
        for what, fn in cases.items():
            for name in ("nb_h1", "rand_h1", "cf_h1"):
                with self.subTest(what=what, variant=name), \
                        self._patched_compile(lambda n, m, fn=fn, name=name: fn(m) if n == name else None):
                    chk = nk.preamble_and_roundtrip_check(self.reader, r, self.cfg, _RT(), "t")
                    self.assertFalse(chk["pinned_budget_ok"] and chk["zero_neighbor_slots_retained"]
                                     and chk["preamble_kv_ok"])
                    self.assertFalse(all(chk["variants"][name][k] for k in (
                        "slot_positions_exact", "kv_len_exact", "prefix_len_exact", "neighbor_gap_ok")))

    def test_tolerances_must_be_finite_positive(self):
        for bad in (float("inf"), float("-inf"), float("nan"), 0.0, -1e-3):
            with self.assertRaises(ValueError):
                nk.check_tol("equiv_tol", bad)
            with self.assertRaises(ValueError):
                nk.run_parity(self.reader, self.ptok, self.panel["splits"]["eval120"], self.cfg, _RT(), equiv_tol=bad)
            with self.assertRaises(ValueError):
                nk.run_parity(self.reader, self.ptok, self.panel["splits"]["eval120"], self.cfg, _RT(),
                              preamble_tol=bad)
        for argv in (["--parity-tol", "inf"], ["--equiv-tol", "nan"], ["--parity-tol", "0"],
                     ["--preamble-kv-tol", "inf"], ["--preamble-kv-tol", "-1"]):
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                nk.main(argv + ["--smoke-tiny"])  # validated before even the smoke path runs
        self.assertEqual(nk.effective_tols("float32", None, 2e-5), (nk.LADDER_TOL["float32"], 2e-5))

    def test_short_eos_still_forces_four_steps(self):
        self.assertEqual(nk.parity_tf_tokens([5], {0, 2, 11}), ([5, 13, 17, 19], 3))
        self.assertEqual(nk.parity_tf_tokens([5, 6, 7, 8, 9], {0, 2}), ([5, 6, 7, 8], 0))
        r = nk.render_arms(self.rec, self.ptok)
        ids = nk._as_ids(r["variants"]["nb_h1"]["ids"], "cpu")
        t0 = nk._greedy_generate(self.reader, ids, None, **nk._gen_kwargs(self.cfg, _RT()))[0]
        cfg = {**self.cfg, "eos_token_id": [2, int(t0)]}  # the first greedy token is now EOS
        p = nk.parity_item(self.reader, r, cfg, _RT(), "eos")
        self.assertEqual(p["oracle_tokens"], [t0])
        self.assertEqual((p["teacher_forced_steps"], p["teacher_forced_probe_tokens"]), (4, 3))
        self.assertTrue(p["finite"])
        self.assertLess(p["teacher_forced_max_abs_logit_diff"], 1e-4)

    def test_nan_logit_diff_rejected(self):
        from unittest import mock
        orig = nk._logits_tail

        def nan_kv(reader, ids, memory, k):
            out = orig(reader, ids, memory, k)
            if memory is not None:
                out[1, 7] = float("nan")
            return out
        with mock.patch.object(nk, "_logits_tail", side_effect=nan_kv):
            p = nk.parity_item(self.reader, nk.render_arms(self.rec, self.ptok), self.cfg, _RT(), "nan")
            par = nk.run_parity(self.reader, self.ptok, self.panel["splits"]["eval120"], self.cfg, _RT())
        self.assertTrue(math.isnan(p["teacher_forced_max_abs_logit_diff"]))
        self.assertFalse(p["finite"])
        self.assertFalse(par["passed"])


class WatchdogTests(_TinyModelCase):
    def test_trip_on_decode_step_2_halts_before_step_3(self):
        trunk = self.reader.base_model.model
        ran = []
        h = trunk.register_forward_hook(lambda m, a, o: ran.append(1))
        try:
            ids = nk._as_ids(nk.render_arms(self.rec, self.ptok)["variants"]["nb_h1"]["ids"], "cpu")
            kw = {"max_new_tokens": 8, "eos_token_id": [2], "pad_token_id": 0}
            ok = _RT()
            nk._greedy_generate(self.reader, ids, None, **kw, rt=ok, tag="ok")
            self.assertEqual(len(ok.labels), len(ran))  # one checkpoint before every forward
            self.assertEqual(ok.labels[0], "ok_fwd0")
            ran.clear()
            # fwd0 = prefill, fwd1 / fwd2 = decode steps 1 / 2; the watchdog trips after decode step 2.
            trip = _RT(trip_suffix="_fwd3")
            with self.assertRaisesRegex(RuntimeError, "Watchdog tripped"):
                nk._greedy_generate(self.reader, ids, None, **kw, rt=trip, tag="trip")
            self.assertEqual(len(ran), 3)  # decode step 3 was never submitted
            self.assertEqual(trip.labels, ["trip_fwd0", "trip_fwd1", "trip_fwd2", "trip_fwd3"])
            self.assertEqual(len(trunk._forward_pre_hooks), 0)  # hook removed even on a trip
        finally:
            h.remove()


def _summary(**kw):
    """Synthetic summarize()-shaped dict; comparisons given as (point, lo, hi)."""
    cmp = {"kv_neighbor_ctx-text_only": (0.15, 0.05, 0.25), "kv_neighbor_ctx-kv_alone": (0.12, 0.04, 0.2),
           "kv_neighbor_ctx-kv_random_ctx": (0.1, 0.02, 0.18),
           "kv_neighbor_ctx-neighbor_text_equal_budget": (0.0, -0.02, 0.05)}
    cmp.update(kw.pop("cmp", {}))
    s = {"arms": {"oracle_text_cf_edit": {"em": kw.pop("cf_oracle", 0.9)},
                  "oracle_text_plus_neighbor": {"em": kw.pop("oracle", 0.7)}},
         "comparisons": {k: {"point": p, "ci_low": lo, "ci_high": hi} for k, (p, lo, hi) in cmp.items()},
         "cf": {"A": kw.pop("A", 40), "p_cf_follow_given_A": kw.pop("pA", 0.7)},
         "validity": {"parity_passed": kw.pop("parity", True)}}
    assert not kw
    return s


class ScoringTests(unittest.TestCase):
    def test_em_f1_normalization(self):
        self.assertEqual(nk.normalize_answer("  The Anderson-Tapes!  "), "andersontapes")
        self.assertEqual(nk.normalize_answer("a  Tale of an Apple"), "tale of apple")
        self.assertEqual(nk.exact_match("the Knowsley.", ["Knowsley", "Metropolitan Borough of Knowsley"]), 1.0)
        self.assertEqual(nk.exact_match("Knowsley borough", ["Knowsley"]), 0.0)
        self.assertAlmostEqual(nk.token_f1("Metropolitan Borough", ["Metropolitan Borough of Knowsley"]), 2 * (1 * 0.5) / 1.5)
        self.assertEqual(nk.token_f1("", ["x"]), 0.0)
        self.assertEqual(nk.token_f1("the", ["a"]), 1.0)  # both normalize empty
        rec = {"answers": ["Paris"], "cf_target": "Zorvath Kestrel"}
        self.assertEqual(nk.score_arm_pred("kv_neighbor_cf_edit", "Paris", rec)["reverted_to_gold"], 1.0)
        self.assertEqual(nk.score_arm_pred("kv_neighbor_cf_edit", "Zorvath Kestrel", rec)["em"], 1.0)
        self.assertEqual(nk.score_arm_pred("kv_alone", "Zorvath Kestrel", rec)["em"], 0.0)

    def test_cluster_bootstrap(self):
        b = nk.cluster_bootstrap([1.0, 0.0], ["a", "a"], n_boot=200)
        self.assertEqual((b["point"], b["ci_low"], b["ci_high"], b["n_clusters"]), (0.5, 0.5, 0.5, 1))
        b = nk.cluster_bootstrap([1.0, 0.0, 1.0, 0.0], ["a", "b", "c", "d"], n_boot=2000)
        self.assertLess(b["ci_low"], 0.5)
        self.assertGreater(b["ci_high"], 0.5)
        self.assertEqual(b, nk.cluster_bootstrap([1.0, 0.0, 1.0, 0.0], ["a", "b", "c", "d"], n_boot=2000))
        self.assertEqual(nk.cluster_bootstrap([], [])["n"], 0)

    def test_all_verdicts_and_precedence(self):
        V = lambda **kw: nk.decide_verdict(_summary(**kw))["verdict"]
        self.assertEqual(V(), "ADVANCE")
        self.assertEqual(V(cf_oracle=0.79), "INVALID_ORACLE")
        self.assertEqual(V(oracle=0.49), "INVALID_ORACLE")
        self.assertEqual(V(parity=False), "INVALID_ORACLE")
        null = {"kv_neighbor_ctx-kv_alone": (0.0, -0.03, 0.03), "kv_neighbor_ctx-text_only": (0.0, -0.03, 0.03)}
        self.assertEqual(V(cmp=null), "KILL_KV_PIVOT_TO_TRAINED")
        routing = {"kv_neighbor_ctx-kv_alone": (0.08, 0.04, 0.12),
                   "kv_neighbor_ctx-neighbor_text_equal_budget": (-0.2, -0.3, -0.1)}
        self.assertEqual(V(cmp=routing), "ROUTING_ONLY")
        self.assertEqual(V(cmp={"kv_neighbor_ctx-kv_alone": (0.05, -0.02, 0.12)}), "INCONCLUSIVE")
        self.assertEqual(V(A=29), "INCONCLUSIVE")
        self.assertEqual(V(pA=0.59), "INCONCLUSIVE")
        # Overlap: ctx-alone CI in (0, 0.03] satisfies ADVANCE, KILL and ROUTING sub-rules at once.
        overlap = {"kv_neighbor_ctx-kv_alone": (0.02, 0.01, 0.03)}
        self.assertEqual(V(cmp=overlap), "ADVANCE")
        self.assertEqual(V(cmp={**overlap, **{"kv_neighbor_ctx-neighbor_text_equal_budget": (-0.2, -0.3, -0.1)}}),
                         "KILL_KV_PIVOT_TO_TRAINED")
        hits = nk.decide_verdict(_summary(cmp=null))["rule_hits"]
        self.assertTrue(hits["ctx_minus_alone_point_le_0.03_and_ci_low_le_0"])

    def test_summarize_cf_conditionals(self):
        def row(i, ctx, cf_or, cf_kv):
            arms = {a: {"em": 0.0, "f1": 0.0} for a in nk.ARMS}
            arms["kv_neighbor_ctx"]["em"] = ctx
            arms["oracle_text_cf_edit"].update(em=cf_or, reverted_to_gold=0.0)
            arms["kv_neighbor_cf_edit"].update(em=cf_kv, reverted_to_gold=1.0 - cf_kv)
            return {"h1_title": f"T{i % 3}", "arms": arms}
        rows = [row(0, 1, 1, 1), row(1, 1, 0, 1), row(2, 1, 1, 0), row(3, 0, 1, 1)]
        s = nk.summarize(rows, n_boot=200)
        self.assertEqual((s["cf"]["A"], s["cf"]["A_and_O"]), (3, 2))
        self.assertAlmostEqual(s["cf"]["p_cf_follow_given_A"], 2 / 3)
        self.assertAlmostEqual(s["cf"]["p_cf_follow_given_A_and_O"], 0.5)
        self.assertAlmostEqual(s["cf"]["cf_em"], 0.75)
        self.assertEqual(s["n_clusters"], 3)
        self.assertAlmostEqual(s["comparisons"]["kv_neighbor_ctx-text_only"]["point"], 0.75)


class ResumeTests(_TinyModelCase):
    FP = {"script_sha256": "x", "model_dir": "m", "split": "eval120", "panel_sha256": "p", "max_new_tokens": 6,
          "device": "cpu", "dtype": "torch.float32"}

    def test_torn_tail_mismatch_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.jsonl"
            nk.append_jsonl(p, {"type": "header", "run_fingerprint": self.FP, "parity": {"passed": True}})
            for i in range(2):
                nk.append_jsonl(p, {"type": "row", "id": f"q{i}", "run_fingerprint": self.FP})
            good = p.read_bytes()
            with open(p, "ab") as fh:
                fh.write(b'{"type": "row", "id": "q2", "run_fi')
            headers, rows = nk.load_resume(p, self.FP)
            self.assertEqual(([h["parity"] for h in headers], sorted(rows)), ([{"passed": True}], ["q0", "q1"]))
            self.assertEqual(p.read_bytes(), good)  # torn tail truncated, so the next append starts clean
            with self.assertRaisesRegex(RuntimeError, "fingerprint mismatch"):
                nk.load_resume(p, {**self.FP, "max_new_tokens": 20})
            p.write_bytes(good.replace(b'"id":"q0"', b'"id":"q0"}}}', 1) + b"\n")
            with self.assertRaisesRegex(RuntimeError, "corrupt"):
                nk.load_resume(p, self.FP)

    def test_parity_failure_halts_before_scoring(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as d,                 mock.patch.object(nk, "run_parity", return_value={"passed": False, "checks": None, "items": []}):
            p = Path(d) / "f.jsonl"
            res = nk.run_split(self.reader, self.ptok, self.panel["splits"]["eval120"], split="eval120", cfg=self.cfg,
                               rt=_RT(), jsonl=p, fingerprint=self.FP, resume=False, n_boot=200)
            self.assertEqual((res["verdict"]["verdict"], res["n_new_this_run"], res["summary"]),
                             ("INVALID_ORACLE", 0, None))
            self.assertEqual([json.loads(l)["type"] for l in p.read_text().splitlines()], ["header"])

    def test_run_split_resume_skips_completed(self):
        rt = _RT()
        recs = self.panel["splits"]["eval120"]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.jsonl"
            kw = dict(split="eval120", cfg=self.cfg, rt=rt, jsonl=p, fingerprint=self.FP, n_boot=200)
            first = nk.run_split(self.reader, self.ptok, recs, resume=False, **kw)
            self.assertEqual((first["n_items"], first["n_new_this_run"]), (4, 4))
            self.assertFalse(first["verdict"]["final"])
            self.assertTrue(all(set(r) == set(nk.ARMS) for r in
                                [json.loads(l)["arms"] for l in p.read_text().splitlines()[1:]]))
            with self.assertRaises(RuntimeError):
                nk.run_split(self.reader, self.ptok, recs, resume=False, **kw)
            lines = p.read_bytes().split(b"\n")
            p.write_bytes(b"\n".join(lines[:-2]) + b"\n" + lines[-2][:25])  # last row torn mid-write
            again = nk.run_split(self.reader, self.ptok, recs, resume=True, **kw)
            self.assertEqual(again["n_new_this_run"], 1)
            self.assertEqual(again["summary"], first["summary"])
            third = nk.run_split(self.reader, self.ptok, recs, resume=True, **kw)
            self.assertEqual(third["n_new_this_run"], 0)
            self.assertEqual(third["prior_parity_passed"], [True, True])  # parity re-runs on every invocation
            kinds = [json.loads(l)["type"] for l in p.read_text().splitlines()]
            self.assertEqual((kinds.count("row"), kinds.count("header")), (4, 3))  # no duplicate rows
            calib = nk.run_split(self.reader, self.ptok, self.panel["splits"]["calib10"], resume=False,
                                 **{**kw, "split": "calib10", "jsonl": Path(d) / "c.jsonl"})
            self.assertIn(nk.DIAG_ARM, calib["summary"]["arms"])


class FingerprintAndAdmissionTests(_TinyModelCase):
    def _fp(self, model_dir, **kw):
        base = dict(model_dir=model_dir, split="eval120", panel_sha="p", max_new_tokens=6, device="cpu",
                    dtype=torch.float32, equiv_tol=1e-3, preamble_kv_tol=1e-5)
        return nk.run_fingerprint(**{**base, **kw})

    def test_fingerprint_rejects_tolerance_and_model_identity_change(self):
        with tempfile.TemporaryDirectory() as d:
            md = Path(d) / "model"
            md.mkdir()
            (md / "config.json").write_text('{"torch_dtype": "bfloat16"}', encoding="utf-8")
            (md / "tokenizer.json").write_text("{}", encoding="utf-8")
            fp = self._fp(md)
            self.assertEqual(sorted(fp["model_identity"]), ["config.json", "tokenizer.json"])
            self.assertEqual((fp["equiv_tol"], fp["preamble_kv_tol"]), (1e-3, 1e-5))
            p = Path(d) / "r.jsonl"
            nk.append_jsonl(p, {"type": "header", "run_fingerprint": fp, "parity": {"passed": False}})
            self.assertEqual(len(nk.load_resume(p, self._fp(md))[0]), 1)
            for changed in (self._fp(md, equiv_tol=2e-3), self._fp(md, preamble_kv_tol=1e-4)):
                with self.assertRaisesRegex(RuntimeError, "fingerprint mismatch"):  # stale failed header rejected
                    nk.load_resume(p, changed)
            (md / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "fingerprint mismatch"):
                nk.load_resume(p, self._fp(md))
            # run_split refuses a fingerprint whose tolerances differ from the ones it would gate with.
            with self.assertRaisesRegex(ValueError, "tolerances"):
                nk.run_split(self.reader, self.ptok, self.panel["splits"]["eval120"], split="eval120", cfg=self.cfg,
                             rt=_RT(), jsonl=Path(d) / "x.jsonl", fingerprint=self._fp(md, equiv_tol=5e-3),
                             resume=False, equiv_tol=1e-3, preamble_tol=1e-5, n_boot=200)

    def test_panel_sha_covers_full_content(self):
        splits = copy.deepcopy(self.panel["splits"])
        h = nk.panel_sha256(splits)
        for path in (("question",), ("cf_doc", "paragraph_text"), ("rand_doc", "title"), ("nb_doc", "paragraph_text"),
                     ("h1_doc", "title"), ("cf_target",)):
            s = copy.deepcopy(splits)
            obj = s["eval120"][0]
            for k in path[:-1]:
                obj = obj[k]
            obj[path[-1]] += " x"
            self.assertNotEqual(nk.panel_sha256(s), h, path)
        s = copy.deepcopy(splits)
        s["eval120"][0]["answers"].append("New Alias")
        self.assertNotEqual(nk.panel_sha256(s), h)

    def test_workload_bounds_and_admission(self):
        from types import SimpleNamespace
        from unittest import mock
        for bad in ("65", "0", "1000"):
            with self.subTest(n=bad), self.assertRaisesRegex(ValueError, "max_new_tokens"):
                nk.main(["--max-new-tokens", bad, "--smoke-tiny"])
        self.assertEqual(nk.check_max_new_tokens(64), 64)
        recs = self.panel["splits"]["eval120"]
        m = nk.max_panel_prompt_tokens(recs, self.ptok)
        self.assertLessEqual(m, nk.MAX_PROMPT_TOKENS)
        with self.assertRaisesRegex(ValueError, "workload bound"):
            nk.max_panel_prompt_tokens(recs, self.ptok, limit=m - 1)
        # Host RAM: used + estimated load must stay < 50 GiB before from_pretrained.
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(nk.est_cpu_load_gb(d, "cuda", torch.bfloat16), nk.HOST_LOAD_FALLBACK_GB)
            self.assertEqual(nk.est_cpu_load_gb(d, "cpu", torch.float32), 2 * nk.HOST_LOAD_FALLBACK_GB)
            (Path(d) / "model.safetensors").write_bytes(b"\0" * 2 ** 20)
            self.assertAlmostEqual(nk.est_cpu_load_gb(d, "cuda", torch.bfloat16), 2 ** -10)
            with mock.patch.object(nk, "_host_ram_gb", return_value=(49.999, 10.0)):  # + 2 MiB FP32 upcast >= 50
                with self.assertRaisesRegex(RuntimeError, "fail-closed before from_pretrained"):
                    nk.check_load_headroom(d, "cpu", torch.float32)
            with mock.patch.object(nk, "_host_ram_gb", return_value=(10.0, 40.0)):
                self.assertEqual(nk.check_load_headroom(d, "cuda", torch.bfloat16)[0], 10.0)
        qwen4b = SimpleNamespace(num_hidden_layers=36, num_key_value_heads=8, num_attention_heads=32, head_dim=128,
                                 hidden_size=2560, intermediate_size=9728, vocab_size=151936)
        need = nk.admit_vram_gb(int(4.02e9), qwen4b, 2048, 64)
        self.assertGreaterEqual(need, 10.0)
        self.assertEqual(nk.admit_vram_gb(int(4.02e9), qwen4b, 64, 1), 10.0)  # class floor
        self.assertGreater(need, 10.0)  # full 2048 + 64 workload exceeds the bare class floor

    def test_main_cpu_end_to_end_exit_codes(self):
        """main() on CPU with the tiny donor: from_pretrained inside the guarded block, exit 0 on a passing parity gate,
        exit 2 (receipt still written) when it fails."""
        from functools import partial
        from unittest import mock
        real_build = nk.build_panel
        with tempfile.TemporaryDirectory() as d:
            md = Path(d) / "model"
            md.mkdir()
            (md / "config.json").write_text('{"torch_dtype": "float32"}', encoding="utf-8")
            mj = Path(d) / "musique.jsonl"
            mj.write_text("".join(json.dumps(r) + "\n" for r in nk.synthetic_rows(8)), encoding="utf-8")
            common = [mock.patch("transformers.AutoTokenizer.from_pretrained", side_effect=lambda *a, **k:
                                 nk.SmokeTokenizer()),
                      mock.patch("transformers.AutoModelForCausalLM.from_pretrained", side_effect=lambda *a, **k:
                                 nk.tiny_donor()),
                      mock.patch.object(nk, "build_panel", side_effect=partial(real_build, n_eval=4, n_calib=2)),
                      mock.patch("atlas.benchmarks.eval_gated_reader_swap._host_ram_gb", return_value=(0.0, 64.0)),
                      mock.patch.object(nk, "_host_ram_gb", return_value=(0.0, 64.0))]
            argv = ["--split", "eval120", "--model-dir", str(md), "--musique-jsonl", str(mj), "--max-new-tokens", "4",
                    "--limit", "1"]
            with contextlib.ExitStack() as st:
                for c in common:
                    st.enter_context(c)
                st.enter_context(contextlib.redirect_stdout(io.StringIO()))
                ok_out = Path(d) / "ok.json"
                self.assertEqual(nk.main(argv + ["--out", str(ok_out)]), 0)
                res = json.loads(ok_out.read_text(encoding="utf-8"))
                self.assertTrue(res["parity"]["passed"])
                self.assertEqual(res["run_fingerprint"]["model_identity"].keys(), {"config.json"})
                self.assertGreaterEqual(res["config"]["max_panel_prompt_tokens"], 1)
                with mock.patch.object(nk, "run_parity", return_value={"passed": False, "checks": None, "items": []}):
                    bad_out = Path(d) / "bad.json"
                    self.assertEqual(nk.main(argv + ["--out", str(bad_out)]), 2)
                self.assertFalse(json.loads(bad_out.read_text(encoding="utf-8"))["parity"]["passed"])
                boom = mock.patch("transformers.AutoModelForCausalLM.from_pretrained",
                                  side_effect=RuntimeError("load failed"))
                with boom, mock.patch.object(nk, "_clear_exc_chain") as clear, self.assertRaises(RuntimeError):
                    nk.main(argv + ["--out", str(Path(d) / "boom.json")])
                clear.assert_called_once()  # from_pretrained runs inside the _clear_exc_chain guard


class SmokeTests(unittest.TestCase):
    def test_smoke_tiny_cli(self):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
        proc = subprocess.run([sys.executable, "-B", "-m", "atlas.benchmarks.eval_neighbor_ctx_kv", "--smoke-tiny"],
                              cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        res = json.loads(proc.stdout)
        for split in ("calib10", "eval120"):
            s = res["splits"][split]
            self.assertTrue(s["parity_passed"])
            self.assertEqual((s["resume_new_rows"], s["resume_identical"]), (0, True))
        self.assertIn(nk.DIAG_ARM, res["splits"]["calib10"]["arms_em"])

    def test_real_musique_qualifying_count(self):
        path = nk.discover_musique()
        if path is None:
            self.skipTest("musique_ans_v1.0_dev.jsonl not cached")
        rows = nk.load_musique(path)
        n = sum(nk.qualify(r)[0] is not None for r in rows)
        self.assertGreaterEqual(n, nk.N_EVAL + nk.N_CALIB)
        panel = nk.build_panel(rows)
        self.assertEqual((len(panel["splits"]["eval120"]), len(panel["splits"]["calib10"])), (120, 10))


if __name__ == "__main__":
    unittest.main()
