"""Comprehensive unit and integration test suite for Atlas Library v1."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Barrier
import unittest

import numpy as np

ATLAS_LANE = Path(__file__).resolve().parents[1]
if str(ATLAS_LANE) not in sys.path:
    sys.path.insert(0, str(ATLAS_LANE))

import atlas as atlas_pkg
from atlas.core import (
    _authority_gap_messages,
    Atlas,
    ENC_FULL_ROOT,
    IntegrityError,
    StalePinError,
    UnavailablePointerError,
)
from atlas.encoders import BaseEncoder, l2_normalize_np
from atlas.envelopes import normalize_date, sanitize_display_title

RFC_FIXTURE = Path("C:/Users/devan/lsr_atlas_data/e2e0/rfc-stage1a-20261201T145600Z")
PYTHON_EXE = sys.executable


class DeterministicTopicEncoder(BaseEncoder):
    """Fast, deterministic semantic-like synthetic encoder for pure-unit testing (dim=64)."""

    name = "synthetic_64"
    dim = 64

    _TOPICS = {
        "cache": 0, "invalidation": 0, "post": 0, "location": 0, "rfc": 0, "http": 0, "origin": 1, "scheme": 1,
        "kyc": 4, "rbi": 4, "customer": 4, "verification": 4, "aadhaar": 4, "bank": 5, "circular": 5, "withdrawn": 5,
        "quantum": 10, "superconductor": 10, "cryogenics": 10, "qubit": 10,
        "python": 16, "queue": 16, "gpu": 16, "thermal": 16, "guard": 16, "worker": 16,
        "outage": 22, "incident": 22, "shard": 22, "rollback": 22, "postmortem": 22,
        "astronomy": 30, "exoplanet": 30, "telescope": 30,
    }

    def _encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = [t.lower().strip(".,:;!?()[]{}\"'") for t in text.split()]
            for tok in tokens:
                if not tok:
                    continue
                if tok in self._TOPICS:
                    out[i, self._TOPICS[tok]] += 3.0
                # Deterministic subword hash into high dimensions so distinct words separate cleanly.
                h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
                slot = 32 + (h % 32)
                sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
                out[i, slot] += 0.4 * sign
            if float(np.linalg.norm(out[i])) < 1e-8:
                out[i, 63] = 1.0
        return l2_normalize_np(out)

    def encode_queries(self, queries):
        return self._encode(queries)

    def encode_units(self, texts):
        return self._encode(texts)


class TestSampledAuthorityGaps(unittest.TestCase):
    def run_statuses(self, statuses):
        return _authority_gap_messages([{"region_id": "R001", "statuses": statuses}])

    def test_no_markers(self):
        for statuses in ({}, {"active": 1}, {"recorded": 1}, {"unspecified": 1},
                         {"draft": 1}, {"withdrawn": 0}, {"unwithdrawn": 1}):
            self.assertEqual(self.run_statuses(statuses), [])

    def test_mixed(self):
        self.assertIn("withdrawn", self.run_statuses({"active": 1, "withdrawn": 1})[0])

    def test_derived(self):
        self.assertIn("active; superseded (derived)",
                      self.run_statuses({"active; superseded (derived)": 2})[0])

    def test_case(self):
        self.assertIn("REPEALED", self.run_statuses({"REPEALED": 1})[0])

    def test_no_absence_claim(self):
        for statuses in ({"withdrawn": 1, "unspecified": 2}, {"not withdrawn": 1},
                         {"superseded": 2}):
            msg = self.run_statuses(statuses)[0]
            self.assertNotIn("only", msg)
            self.assertIn("not a finding about replacement availability", msg)


    def test_exact_witness_preserved(self):
        witness = {"doc_id": "notice", "pointer": "notice@0-15"}
        for statuses in ({"active": 1, "withdrawn": 1}, {"active": 1}, {"superseded": 1}):
            msg = _authority_gap_messages([{"region_id": "R001", "statuses": statuses,
                                            "authority_witnesses": [witness]}])[0]
            self.assertIn("notice@0-15", msg)
            self.assertIn("not a finding about replacement availability", msg)

    def test_region_status_does_not_measure_successor_coverage(self):
        self.assertNotIn("not found", self.run_statuses({"withdrawn": 1})[0])


class TestDateNormalization(unittest.TestCase):
    def test_dates_never_truncate_month_names(self) -> None:
        self.assertEqual(normalize_date("November 16, 2021"), "2021-11-16")
        self.assertEqual(normalize_date("April 08, 2024"), "2024-04-08")
        self.assertEqual(normalize_date("14 Aug 2025"), "2025-08-14")
        self.assertEqual(normalize_date("2023-04-18T23:45:00-04:00"), "2023-04-18")
        self.assertEqual(normalize_date("June 2022"), "2022-06")
        self.assertEqual(normalize_date(""), "")

    def test_invalid_calendar_dates_rejected(self) -> None:
        self.assertEqual(normalize_date("2025-02-30"), "")
        self.assertEqual(normalize_date("2025-13-01"), "")
        self.assertEqual(normalize_date("February 31, 2025"), "")
        self.assertEqual(normalize_date("2024-02-29"), "2024-02-29")
        self.assertEqual(normalize_date("2025-02-29"), "")


class TestAtlasCoreSynthetic(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="atlas_test_"))
        self.enc = DeterministicTopicEncoder()
        self.docs = [
            {
                "doc_id": "rbi-kyc-2016",
                "title": "Master Direction - Know Your Customer (KYC) Direction, 2016",
                "type": "RBI direction",
                "date": "2016-02-25",
                "status": "active",
                "ref_no": "DBR.AML.BC.No.81",
                "text": (
                    "Customer KYC verification is mandatory before account opening.\n"
                    "Banks must perform periodic KYC customer updates based on risk category.\n"
                    "Valid customer identification documents must be verified by the bank."
                ),
            },
            {
                "doc_id": "rbi-rtgs-2020",
                "title": "24x7 Availability of RTGS System",
                "type": "RBI notification",
                "date": "2020-12-14",
                "status": "withdrawn",
                "ref_no": "RBI/2020-21/70",
                "text": (
                    "RBI circular on bank payment circular withdrawn with effect from October 2024.\n"
                    "Withdrawn circular on bank customer payment operations."
                ),
            },
            {
                "doc_id": "rfc-7234-44",
                "title": "RFC 7234 section 4.4",
                "type": "RFC section",
                "date": "2014-06",
                "status": "superseded",
                "ref_no": "RFC 7234",
                "text": (
                    "A cache must invalidate the request target URI after a POST response.\n"
                    "HTTP cache invalidation also covers the Location URI with matching host."
                ),
            },
            {
                "doc_id": "rfc-9111-44",
                "title": "RFC 9111 section 4.4",
                "type": "RFC section",
                "date": "2022-06",
                "status": "active",
                "ref_no": "RFC 9111",
                "text": (
                    "RFC 9111 HTTP cache invalidation requires invalidating target URI after POST.\n"
                    "HTTP cache may invalidate Location URI only when origin scheme and host match."
                ),
            },
            {
                "doc_id": "ops-gpu-guard",
                "title": "gpu_queue.py",
                "type": "python module",
                "date": "2026-11-17",
                "status": "active",
                "text": (
                    "Python GPU queue worker monitors thermal guard limits on GPU runs.\n"
                    "Thermal guard pauses python GPU worker jobs at 88 C and resumes at 83 C."
                ),
            },
            {
                "doc_id": "inc-2023-04-18",
                "title": "2023-04-18 shard-keeper outage",
                "type": "diary entry",
                "date": "2023-04-18",
                "status": "recorded",
                "text": (
                    "Incident INC-2023-04-18-001 shard-keeper outage required a careful rollback.\n"
                    "Postmortem incident review fixed shard alert routing after the outage."
                ),
            },
        ]

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_build_map_open_verify_and_custom_summarizer(self) -> None:
        out_dir = self.tmp / "a1"
        a = atlas_pkg.build(
            self.docs,
            out_dir,
            corpus_id="synth_multi",
            encoder="synthetic_64",
            custom_encoder=self.enc,
            custom_dim=64,
            k_fine=4,
            k_coarse=2,
        )
        try:
            self.assertEqual(a.generation, 0)
            self.assertEqual(len(a.pin), 64)
            ver = a.verify(check_source_blobs=True)
            self.assertTrue(ver["verified"])
            self.assertEqual(ver["active_docs"], 6)

            # Query with deterministic summarizer
            omap = a.map("HTTP cache invalidation after POST for Location URI under RFC 9111", k_regions=3)
            self.assertGreaterEqual(len(omap.regions), 1)
            self.assertIn("ATLAS ORIENTATION MAP", omap.text)
            self.assertEqual(omap.absence.epistemic_status, "OPEN_UNCALIBRATED")
            top_doc_ids = {rep["doc_id"] for r in omap.regions[:2] for rep in r.representatives}
            self.assertTrue({"rfc-9111-44", "rfc-7234-44"} & top_doc_ids)

            # Open verified pointer directly from map output
            ptr = omap.regions[0].pointers[0]
            opened = a.open(ptr)
            self.assertTrue(len(opened.text) > 0)
            self.assertEqual(opened.version_pin, a.pin)
            self.assertEqual(opened.span_sha256, hashlib.sha256(opened.text.encode("utf-8")).hexdigest())

            # Test custom LLM summarizer receives ONLY latent facts (never raw corpus text)
            seen_payloads = []

            def fake_llm(facts):
                seen_payloads.append(facts)
                return {
                    "region_labels": {r["region_id"]: f"Custom {r['region_id']}" for r in facts["regions"]},
                    "summary": "Custom LLM orientation summary from latent facts only.",
                    "llm_model": "fake-hydrogen",
                }

            omap_llm = a.map("python gpu queue thermal guard", k_regions=2, summarizer=fake_llm)
            self.assertEqual(omap_llm.summary, "Custom LLM orientation summary from latent facts only.")
            self.assertEqual(omap_llm.stats["llm_model"], "fake-hydrogen")
            self.assertTrue(omap_llm.regions[0].label.startswith("Custom R"))
            # Ensure no full document body leaked into LLM payload
            serialized = json.dumps(seen_payloads[0])
            self.assertNotIn("pauses python GPU worker jobs at 88 C", serialized)
        finally:
            a.close()

    def test_source_disconnected_restart_purity(self) -> None:
        out_dir = self.tmp / "a_restart"
        a = Atlas.build(
            self.docs,
            out_dir,
            corpus_id="restart_check",
            encoder="synthetic_64",
            custom_encoder=self.enc,
            custom_dim=64,
            k_fine=4,
            k_coarse=2,
        )
        m1 = a.map("shard-keeper outage rollback incident", k_regions=3)
        blob_rel = a.manifest["segments"][0]["docs_bin_path"]
        a.close()

        # Physically remove raw source bytes (docs.bin) to prove map() never touches corpus text.
        (out_dir / blob_rel).unlink()

        a2 = Atlas.load(out_dir, verify_hashes=True, verify_source_blobs=False, encoder=self.enc)
        try:
            m2 = a2.map("shard-keeper outage rollback incident", k_regions=3)
            self.assertEqual([r.to_dict() for r in m1.regions], [r.to_dict() for r in m2.regions])
            self.assertEqual(m1.absence.to_dict(), m2.absence.to_dict())
            self.assertEqual(m1.text, m2.text)
            # Opening a pointer must fail closed when raw source bytes are missing!
            with self.assertRaises(FileNotFoundError):
                a2.open(m2.regions[0].pointers[0])
        finally:
            a2.close()

    def test_tamper_detection_fails_closed(self) -> None:
        out_dir = self.tmp / "a_tamper"
        a = Atlas.build(
            self.docs,
            out_dir,
            corpus_id="tamper_check",
            encoder="synthetic_64",
            custom_encoder=self.enc,
            custom_dim=64,
            k_fine=4,
            k_coarse=2,
        )
        _ = a.map("python gpu thermal guard", k_regions=1).regions[0].pointers[0]
        blob_path = out_dir / a.manifest["segments"][0]["docs_bin_path"]
        vec_path = out_dir / a.manifest["segments"][0]["vectors_path"]
        env_path = out_dir / "snapshots" / a.manifest["snapshot_id"] / "envelopes.json"
        a.close()

        # Mutate 1 byte in docs.bin -> open() MUST raise IntegrityError
        raw = bytearray(blob_path.read_bytes())
        raw[0] ^= 0x01
        blob_path.write_bytes(bytes(raw))

        a2 = Atlas.load(out_dir, verify_hashes=True, verify_source_blobs=False, encoder=self.enc)
        try:
            with self.assertRaises(IntegrityError):
                a2.verify(check_source_blobs=True)
            # Opening the affected document fails SHA-256 verification
            with self.assertRaises(IntegrityError):
                a2.open("rbi-kyc-2016")
        finally:
            a2.close()

        # Mutate 1 byte in vectors.npy -> Atlas.load(verify_hashes=True) and CLI map MUST fail closed!
        vraw = bytearray(vec_path.read_bytes())
        vraw[-1] ^= 0x01
        vec_path.write_bytes(bytes(vraw))
        with self.assertRaises(IntegrityError):
            Atlas.load(out_dir, verify_hashes=True, encoder=self.enc)

        env = dict(os.environ, PYTHONPATH=str(ATLAS_LANE))
        proc_map = subprocess.run(
            [PYTHON_EXE, "-m", "atlas", "map", str(out_dir), "python thermal"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc_map.returncode, 0)

        # Mutate 1 byte in envelopes.json -> CLI open & info MUST fail closed by default!
        eraw = bytearray(env_path.read_bytes())
        eraw[-2] ^= 0x01
        env_path.write_bytes(bytes(eraw))
        for cmd in (
            [PYTHON_EXE, "-m", "atlas", "info", str(out_dir)],
            [PYTHON_EXE, "-m", "atlas", "open", str(out_dir), "ops-gpu-guard"],
        ):
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            self.assertNotEqual(proc.returncode, 0, msg=f"Tampered CLI command unexpectedly passed: {cmd}")

    def test_update_add_remove_restore_withdrawal_ledger_and_history(self) -> None:
        out_dir = self.tmp / "a_upd"
        a0 = Atlas.build(
            self.docs,
            out_dir,
            corpus_id="upd_test",
            encoder="synthetic_64",
            custom_encoder=self.enc,
            custom_dim=64,
            k_fine=4,
            k_coarse=2,
        )
        pin0 = a0.pin
        self.assertEqual(a0.stats()["active_docs"], 6)

        # 1. Remove rfc-9111-44 -> must become unopenable at gen1, appear in withdrawal ledger, and remain openable at pin0!
        a1 = a0.update(remove=["rfc-9111-44"], event="withdraw_rfc_9111")
        pin1 = a1.pin
        self.assertEqual(a1.generation, 1)
        self.assertNotEqual(pin1, pin0)
        self.assertEqual(a1.stats()["active_docs"], 5)
        self.assertEqual(a1.stats()["withdrawn_docs"], 1)
        with self.assertRaises(UnavailablePointerError):
            a1.open("rfc-9111-44")
        # Historical open at pin0 still succeeds and verifies bytes!
        hist_span = a1.open("rfc-9111-44", pin=pin0[:12])
        self.assertIn("RFC 9111", hist_span.text)
        self.assertEqual(hist_span.version_pin, pin0)

        # Query at pin1 surfaces rfc-9111-44 in withdrawal ledger (ID only)
        m1 = a1.map("RFC 9111 HTTP cache invalidation POST Location origin", k_regions=3)
        withdrawn_ids = [w["doc_id"] for w in m1.absence.withdrawn_nearby]
        self.assertIn("rfc-9111-44", withdrawn_ids)

        # 2. Add a brand new topic document -> latent regions incorporate it without full rebuild of base
        a2 = a1.update(
            add=[
                {
                    "doc_id": "astro-2026",
                    "title": "Exoplanet Telescope Survey 2026",
                    "type": "research note",
                    "date": "2026-03-10",
                    "status": "active",
                    "text": "Astronomy telescope exoplanet survey discovered three new exoplanets in 2026.",
                }
            ],
            event="add_astro",
        )
        self.assertEqual(a2.generation, 2)
        self.assertEqual(a2.stats()["active_docs"], 6)
        m2 = a2.map("astronomy exoplanet telescope survey 2026", k_regions=2)
        found_docs = {rep["doc_id"] for r in m2.regions for rep in r.representatives}
        self.assertIn("astro-2026", found_docs)
        sp_new = a2.open("astro-2026")
        self.assertIn("exoplanets", sp_new.text)

        # 3. Restore rfc-9111-44 -> creates fresh generation 3 and clears it from withdrawal ledger
        a3 = a2.update(
            add=[d for d in self.docs if d["doc_id"] == "rfc-9111-44"],
            event="restore_rfc_9111",
        )
        self.assertEqual(a3.generation, 3)
        self.assertEqual(a3.stats()["withdrawn_docs"], 0)
        self.assertIn("RFC 9111", a3.open("rfc-9111-44").text)
        self.assertEqual(len(a3.history()), 4)

        # 4. Stale expected_pin must fail CAS cleanly
        with self.assertRaises(StalePinError):
            a0.update(remove=["ops-gpu-guard"])

        for obj in (a0, a1, a2, a3):
            obj.close()

    def test_concurrent_cas_race(self) -> None:
        out_dir = self.tmp / "a_race"
        a0 = Atlas.build(
            self.docs,
            out_dir,
            corpus_id="race_test",
            encoder="synthetic_64",
            custom_encoder=self.enc,
            custom_dim=64,
            k_fine=3,
            k_coarse=1,
        )
        pin0 = a0.pin
        a0.close()

        barrier = Barrier(2)

        def worker(idx: int) -> str:
            a = Atlas.load(out_dir, pin=pin0, encoder=self.enc)
            try:
                barrier.wait(timeout=10)
                upd = a.update(
                    add=[{
                        "doc_id": f"race-doc-{idx}",
                        "title": f"Race Doc {idx}",
                        "text": f"Quantum superconductor qubit calibration note {idx}.",
                    }],
                    expected_pin=pin0,
                )
                upd.close()
                return "committed"
            except StalePinError:
                return "stale"
            finally:
                a.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = sorted(pool.map(worker, (1, 2)))
        self.assertEqual(results, ["committed", "stale"])

    def test_absence_detection_and_safety_filters(self) -> None:
        out_dir = self.tmp / "a_abs"
        a = Atlas.build(
            self.docs,
            out_dir,
            corpus_id="abs_test",
            encoder="synthetic_64",
            custom_encoder=self.enc,
            custom_dim=64,
            k_fine=4,
            k_coarse=2,
        )
        try:
            # Completely out-of-domain query -> sparse_or_absent / weak alignment
            m_ood = a.map("quantum superconductor cryogenics qubit decoherence 2029", k_regions=3)
            self.assertIn(m_ood.absence.coverage_tier, {"sparse_or_absent", "weak"})
            self.assertTrue(len(m_ood.absence.temporal_gaps) >= 1)

            # Authority gap: querying the withdrawn RTGS doc surfaces withdrawn status
            m_rtgs = a.map("RBI bank payment circular withdrawn", k_regions=3)
            has_withdrawn_status = any("withdrawn" in r.statuses for r in m_rtgs.regions)
            self.assertTrue(has_withdrawn_status)

            # Safety filters block confirm/holdout/sealed titles and private keys, while allowing "Credential Reissue"
            with self.assertRaises(ValueError):
                a.update(add=[{"doc_id": "bad1", "title": "Counterparty Confirmation Notice", "text": "hello world"}])
            with self.assertRaises(ValueError):
                a.update(add=[{"doc_id": "bad2", "title": "Safe Title", "text": "token AKIA1234567890ABCDEF"}])
            ok = a.update(add=[{"doc_id": "ok-cred", "title": "SOP - Credential Reissue", "text": "Bank customer verification for card reissue."}])
            self.assertEqual(ok.stats()["active_docs"], 7)
            ok.close()
        finally:
            a.close()

    def test_corpus_dir_and_cli_roundtrip(self) -> None:
        src_dir = self.tmp / "raw_corpus"
        src_dir.mkdir()
        (src_dir / "policy.md").write_text(
            "Document date: 2025-05-01\nStatus: active\nCustomer KYC verification rules.\n", encoding="utf-8"
        )
        (src_dir / "notes.txt").write_text(
            "Python thermal guard pauses GPU jobs cleanly.\n", encoding="utf-8"
        )
        # Forbidden filename must be skipped silently by directory walker
        (src_dir / "holdout_secret.txt").write_text("do not ingest this holdout file\n", encoding="utf-8")

        out_dir = self.tmp / "a_dir"
        a = Atlas.build(
            src_dir,
            out_dir,
            encoder="synthetic_64",
            custom_encoder=self.enc,
            custom_dim=64,
            k_fine=2,
            k_coarse=1,
        )
        try:
            self.assertEqual(a.stats()["active_docs"], 2)
            self.assertNotIn("holdout_secret.txt", a.env_by_doc_id)
        finally:
            a.close()

        # Verify CLI info / verify / history / open subprocess invocation
        env = dict(os.environ, PYTHONPATH=str(ATLAS_LANE))
        for cmd in (
            [PYTHON_EXE, "-m", "atlas", "info", str(out_dir)],
            [PYTHON_EXE, "-m", "atlas", "verify", str(out_dir)],
            [PYTHON_EXE, "-m", "atlas", "history", str(out_dir)],
            [PYTHON_EXE, "-m", "atlas", "open", str(out_dir), "policy.md", "--json"],
        ):
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=f"CLI failed: {cmd}\nSTDERR: {proc.stderr}")
            parsed = json.loads(proc.stdout)
            self.assertIsInstance(parsed, (dict, list))

        # CLI --max-bytes guard rejects documents larger than max_bytes
        proc_max = subprocess.run(
            [PYTHON_EXE, "-m", "atlas", "open", str(out_dir), "policy.md", "--max-bytes", "8"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc_max.returncode, 0)

    def test_parent_child_independent_close_orders(self) -> None:
        out_dir = self.tmp / "a_close_order"
        a0 = Atlas.build(
            self.docs,
            out_dir,
            corpus_id="close_order",
            encoder="synthetic_64",
            custom_encoder=self.enc,
            custom_dim=64,
            k_fine=4,
            k_coarse=2,
        )
        # 1. Removal-only update: close parent FIRST, child must still map() and open() cleanly.
        a1 = a0.update(remove=["rbi-rtgs-2020"], event="rm_one")
        a0.close()
        m1 = a1.map("HTTP cache invalidation RFC 9111", k_regions=2)
        self.assertGreaterEqual(len(m1.regions), 1)
        self.assertIn("RFC 9111", a1.open("rfc-9111-44").text)

        # 2. Additive update: close child FIRST, parent must still map() and open() cleanly.
        a2 = a1.update(
            add=[{"doc_id": "astro-close", "title": "Astro Note", "text": "Astronomy telescope exoplanet survey note."}],
            event="add_one",
        )
        a2.close()
        m1_again = a1.map("python gpu queue thermal guard", k_regions=2)
        self.assertGreaterEqual(len(m1_again.regions), 1)
        self.assertIn("thermal", a1.open("ops-gpu-guard").text.lower())
        a1.close()

    def test_concurrent_initial_build_race_and_safe_overwrite(self) -> None:
        out_dir = self.tmp / "a_init_race"
        barrier = Barrier(2)

        def build_worker(idx: int) -> str:
            docs = list(self.docs) + [
                {"doc_id": f"init-extra-{idx}", "title": f"Extra {idx}", "text": f"Quantum qubit test doc {idx}."}
            ]
            barrier.wait(timeout=10)
            try:
                a = Atlas.build(
                    docs,
                    out_dir,
                    corpus_id="init_race",
                    encoder="synthetic_64",
                    custom_encoder=self.enc,
                    custom_dim=64,
                    k_fine=3,
                    k_coarse=1,
                )
                a.close()
                return "built"
            except (FileExistsError, StalePinError):
                return "lost"

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = sorted(pool.map(build_worker, (1, 2)))
        self.assertEqual(outcomes, ["built", "lost"])
        with Atlas.load(out_dir, verify_hashes=True, encoder=self.enc) as live:
            self.assertTrue(live.verify(check_source_blobs=True)["verified"])
            orig_pin = live.pin

        # Failed overwrite=True MUST leave existing live atlas completely untouched!
        with self.assertRaises(ValueError):
            Atlas.build(
                [{"doc_id": "bad_only", "title": "Confirm Notice", "text": "disallowed"}],
                out_dir,
                corpus_id="init_race",
                encoder="synthetic_64",
                custom_encoder=self.enc,
                custom_dim=64,
                overwrite=True,
            )
        with Atlas.load(out_dir, verify_hashes=True, encoder=self.enc) as still_live:
            self.assertEqual(still_live.pin, orig_pin)
            self.assertTrue(still_live.verify(check_source_blobs=True)["verified"])

        # Valid overwrite=True atomically swaps to new atlas.
        with Atlas.build(
            self.docs[:3],
            out_dir,
            corpus_id="init_race_v2",
            encoder="synthetic_64",
            custom_encoder=self.enc,
            custom_dim=64,
            k_fine=2,
            k_coarse=1,
            overwrite=True,
        ) as replaced:
            self.assertEqual(replaced.corpus_id, "init_race_v2")
            self.assertEqual(replaced.stats()["active_docs"], 3)
            self.assertTrue(replaced.verify(check_source_blobs=True)["verified"])

    def test_pointer_uri_corpus_pin_and_span_sha_validation(self) -> None:
        out_dir = self.tmp / "a_ptr_val"
        a0 = Atlas.build(
            self.docs,
            out_dir,
            corpus_id="ptr_corpus",
            encoder="synthetic_64",
            custom_encoder=self.enc,
            custom_dim=64,
            k_fine=4,
            k_coarse=2,
        )
        m0 = a0.map("HTTP cache invalidation RFC 9111 POST Location", k_regions=2)
        rep = next(
            r for reg in m0.regions for r in reg.representatives if r["doc_id"] == "rfc-9111-44"
        )
        uri0 = rep["pointer_uri"]
        sp0 = a0.open(uri0)
        self.assertIn(a0.pin, uri0)

        # Withdraw rfc-9111-44 at gen1
        a1 = a0.update(remove=["rfc-9111-44"], event="withdraw_9111")
        try:
            # Cross-corpus URI rejected
            bad_corpus_uri = uri0.replace("atlas://ptr_corpus@", "atlas://other_corpus@")
            with self.assertRaises(ValueError):
                a1.open(bad_corpus_uri)
            # Conflicting explicit pin vs URI pin rejected
            with self.assertRaises(ValueError):
                a1.open(uri0, pin=a1.pin)
            # Short (<8 char) pin rejected
            with self.assertRaises(ValueError):
                a1.open("rfc-9111-44", pin=a0.pin[:4])
            # Historical URI opens gen0 directly through both a1.open() and top-level atlas.open(out_dir, uri0)
            reopened = a1.open(uri0)
            self.assertEqual(reopened.version_pin, a0.pin)
            self.assertEqual(reopened.text, sp0.text)
            top_opened = atlas_pkg.open(out_dir, uri0)
            self.assertEqual(top_opened.version_pin, a0.pin)
            self.assertEqual(top_opened.text, sp0.text)

            # Pre-expansion span_sha256 verified BEFORE context_bytes expansion, and max_bytes checks requested slice!
            sp_ctx = a1.open(
                {"pointer_uri": uri0, "span_sha256": sp0.span_sha256},
                context_bytes=120,
            )
            self.assertGreaterEqual(len(sp_ctx.text), len(sp0.text))
            sp_slice_ok = a0.open("rfc-9111-44@0-16", max_bytes=32)
            self.assertEqual(len(sp_slice_ok.text.encode("utf-8")), 16)
            with self.assertRaises(ValueError):
                a0.open("rfc-9111-44@0-16", max_bytes=8)
            with self.assertRaises(IndexError):
                a0.bank_isolated.take_rows(np.asarray([-1], dtype=np.int64))
            with self.assertRaises(IntegrityError):
                a1.open(
                    {"pointer_uri": uri0, "span_sha256": "0" * 64},
                    context_bytes=120,
                )
            # Half-specified byte span, bool/float offsets, and conflicting pointer_uri vs pointer rejected!
            with self.assertRaises(ValueError):
                a0.open({"doc_id": "rfc-9111-44", "start_byte": 0, "span_sha256": "0" * 64})
            with self.assertRaises(ValueError):
                a0.open({"doc_id": "rfc-9111-44", "start_byte": True, "end_byte": 10})
            with self.assertRaises(ValueError):
                a0.open({"doc_id": "rfc-9111-44", "start_byte": 0.5, "end_byte": 10})
            with self.assertRaises(ValueError):
                a0.open({"pointer_uri": uri0, "pointer": "ops-gpu-guard@0-10"})
            with self.assertRaises(ValueError):
                a0.open({"pointer_uri": uri0, "pointer": uri0.replace(a0.pin, a1.pin)})
        finally:
            a1.close()
            a0.close()

    def test_pure_latent_representative_order_and_status_contrasts(self) -> None:
        # Four docs in the SAME topic cluster (k_fine=1), differing ONLY in status of the lowest-scoring doc.
        base_docs = [
            {"doc_id": "d1", "title": "KYC Rule 1", "status": "active", "text": "Customer KYC bank verification compliance policy alpha."},
            {"doc_id": "d2", "title": "KYC Rule 2", "status": "active", "text": "Customer KYC bank verification compliance policy beta."},
            {"doc_id": "d3", "title": "KYC Rule 3", "status": "active", "text": "Customer KYC bank verification compliance policy gamma."},
            {"doc_id": "d4", "title": "KYC Rule 4", "status": "active", "text": "Bank customer document check note delta."},
        ]
        alt_docs = [dict(d) for d in base_docs]
        alt_docs[3]["status"] = "withdrawn"

        a_base = Atlas.build(
            base_docs, self.tmp / "ord_base", corpus_id="ord_base", encoder="synthetic_64",
            custom_encoder=self.enc, custom_dim=64, k_fine=1, k_coarse=1,
        )
        a_alt = Atlas.build(
            alt_docs, self.tmp / "ord_alt", corpus_id="ord_alt", encoder="synthetic_64",
            custom_encoder=self.enc, custom_dim=64, k_fine=1, k_coarse=1,
        )
        try:
            q = "Customer KYC bank verification compliance policy alpha beta gamma"
            m_base = a_base.map(q, k_regions=1, max_representatives=2)
            m_alt = a_alt.map(q, k_regions=1, max_representatives=2)
            # Representatives order MUST be 100% invariant to document status metadata!
            self.assertEqual(
                [r["doc_id"] for r in m_base.regions[0].representatives],
                [r["doc_id"] for r in m_alt.regions[0].representatives],
            )
            # Withdrawn lower-scoring doc surfaces in status_contrasts, NOT by displacing top representatives.
            self.assertEqual(m_base.regions[0].status_contrasts, [])
            self.assertEqual([c["doc_id"] for c in m_alt.regions[0].status_contrasts], ["d4"])
        finally:
            a_base.close()
            a_alt.close()

    def test_strict_validation_and_rfc_supersession_update(self) -> None:
        out_dir = self.tmp / "a_strict"
        a0 = Atlas.build(
            [
                {
                    "doc_id": "rfc-7234-sec",
                    "title": "RFC 7234 section 4.4",
                    "text": "RFC 7234 HTTP cache invalidation host rule.",
                },
                {
                    "doc_id": "rfc-9111-sec",
                    "title": "RFC 9111 section 4.4",
                    "text": "RFC 9111 HTTP cache invalidation origin scheme and host rule.",
                },
            ],
            out_dir,
            corpus_id="rfc_strict_test",
            encoder="synthetic_64",
            custom_encoder=self.enc,
            custom_dim=64,
            k_fine=2,
            k_coarse=1,
        )
        try:
            self.assertEqual(a0.env_by_doc_id["rfc-7234-sec"].status, "active")
            # Strict enum/range/bank guards
            with self.assertRaises(ValueError):
                a0.map("HTTP cache", bank="both")
            with self.assertRaises(ValueError):
                a0.map("HTTP cache", scan_mode="bogus")
            with self.assertRaises(ValueError):
                a0.map("HTTP cache", k_regions=0)
            with self.assertRaises(ValueError):
                a0.map("HTTP cache", max_representatives=0)
            with self.assertRaises(StalePinError):
                a0.update(remove=["rfc-7234-sec"], expected_pin="0" * 64)
            # Zero-unit replacement document and blank Path replacement MUST fail before retiring existing doc!
            with self.assertRaises(ValueError):
                a0.update(add=[{"doc_id": "rfc-7234-sec", "title": "RFC 7234", "text": "... --- !!!"}])
            blank_file = self.tmp / "blank.txt"
            blank_file.write_text("   \n\t ", encoding="utf-8")
            with self.assertRaises(ValueError):
                a0.update(add=[blank_file], remove=["rfc-7234-sec"])
            self.assertEqual(a0.stats()["active_docs"], 2)

            # Adding an Obsoletes: 7234 witness flips surviving RFC 7234 from active -> superseded AND links authority witness!
            a1 = a0.update(
                add=[{
                    "doc_id": "supersession",
                    "title": "RFC 9111 header",
                    "text": "RFC 9111 HTTP Caching\nObsoletes: 7234\nJune 2022\n",
                }],
                event="add_supersession",
            )
            try:
                self.assertEqual(a1.env_by_doc_id["rfc-7234-sec"].status, "superseded")
                self.assertIn("supersession", a1.env_by_doc_id["rfc-7234-sec"].superseded_by)
                m_auth = a1.map("RFC 7234 HTTP cache invalidation host rule", k_regions=2)
                all_aw = [w["doc_id"] for r in m_auth.regions for w in r.authority_witnesses]
                self.assertIn("supersession", all_aw)
                # Non-reinstatement invariant: removing a supersession witness NEVER reinstates a superseded RFC to active!
                a2 = a1.update(remove=["supersession"], event="remove_supersession")
                try:
                    self.assertEqual(a2.env_by_doc_id["rfc-7234-sec"].status, "superseded")
                    self.assertEqual(a2.env_by_doc_id["rfc-7234-sec"].superseded_by, ())
                finally:
                    a2.close()
            finally:
                a1.close()

            # Failed initial build must NOT leave uncommitted atlas.sqlite3 blocking retry!
            retry_dir = self.tmp / "a_retry"
            with self.assertRaises(ValueError):
                Atlas.build(
                    [{"doc_id": "bad", "title": "Confirm Notice", "text": "disallowed"}],
                    retry_dir,
                    corpus_id="retry_test",
                    encoder="synthetic_64",
                    custom_encoder=self.enc,
                    custom_dim=64,
                )
            with Atlas.build(
                self.docs[:2],
                retry_dir,
                corpus_id="retry_test",
                encoder="synthetic_64",
                custom_encoder=self.enc,
                custom_dim=64,
                k_fine=2,
                k_coarse=1,
            ) as retried:
                self.assertEqual(retried.stats()["active_docs"], 2)
                self.assertEqual(len(retried.history()), 1)
        finally:
            a0.close()

    def test_iteration2_map_many_clean_labels_and_hedged_gaps(self) -> None:
        # 1. Clean title sanitizer never emits raw hex hash titles (even without ref_no or date).
        cleaned = sanitize_display_title(
            "6T_2207202640ED4D36A4814429978D3E30FDED7",
            doc_type="RBI bulletin",
            date="2022-07-22",
        )
        self.assertIn("RBI bulletin", cleaned)
        self.assertNotIn("40ED4D36A4814429978D3E30FDED7", cleaned)
        cleaned_bare = sanitize_display_title("0123456789abcdef0123456789ab.PDF", doc_type="RBI bulletin")
        self.assertEqual(cleaned_bare, "RBI bulletin")

        # 2. map_many() batches multiple phrasings in ONE call with <=1 LLM call and separate map_cost!
        out_dir = self.tmp / "a_multi"
        with Atlas.build(
            self.docs,
            out_dir,
            corpus_id="multi_test",
            encoder="synthetic_64",
            custom_encoder=self.enc,
            custom_dim=64,
            k_fine=4,
            k_coarse=2,
        ) as a:
            llm_calls = []

            def fake_multi_llm(facts):
                llm_calls.append(facts)
                return {
                    "region_labels": {r["region_id"]: f"Topic {r['region_id']}" for r in facts["consensus_regions"]},
                    "summary": "Combined multi-phrasing orientation summary from latent facts only.",
                    "llm_model": "fake-hydrogen-multi",
                }

            mm = a.map_many(
                [
                    "HTTP POST cache invalidation RFC 9111",
                    "Location URI origin scheme host invalidation",
                    "RFC 7234 section 4.4 historical invalidation rule",
                ],
                k_regions=3,
                summarizer=fake_multi_llm,
            )
            self.assertEqual(len(mm.maps), 3)
            self.assertEqual(len(llm_calls), 1)
            self.assertEqual(mm.map_cost["queries_batched"], 3)
            self.assertEqual(mm.map_cost["llm_calls"], 1)
            self.assertEqual(mm.map_cost["bytes_read_from_text"], 0)
            self.assertGreaterEqual(len(mm.consensus_regions), 1)
            self.assertGreaterEqual(len(mm.coarse_overview), 1)
            self.assertIn("ATLAS MULTI-PHRASING ORIENTATION", mm.text)

            # 3. Hedged gaps always carry gap_confidence and NEVER assert corpus-wide absence.
            m_ood = a.map("quantum superconductor cryogenics 2029", k_regions=2)
            self.assertIn(m_ood.absence.gap_confidence, {"low", "medium", "high"})
            self.assertTrue(all("not found in the top" in g.lower() for g in m_ood.absence.temporal_gaps))
            self.assertIn("never proves corpus-wide absence", m_ood.text.lower())


class TestRealCorporaIntegration(unittest.TestCase):
    """Real end-to-end integration tests across precomputed enc_full banks and RFC docs."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="atlas_real_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    @unittest.skipUnless((ENC_FULL_ROOT / "dolphin_morgan" / "nomic_isolated" / "vectors.npy").is_file(), "dolphin_morgan bank missing")
    def test_dolphin_morgan_isolated_and_late(self) -> None:
        out_dir = self.tmp / "dolphin_morgan"
        a = Atlas.build(
            "dolphin_morgan",
            out_dir,
            encoder="nomic_isolated",
            include_late=True,
            verify_source_hashes=True,
        )
        try:
            st = a.stats()
            self.assertEqual(st["active_docs"], 3400)
            self.assertTrue(st["has_late_bank"])
            m_iso = a.map("meeting schedule dentist appointment", k_regions=3, bank="isolated")
            m_late = a.map("meeting schedule dentist appointment", k_regions=3, bank="late")
            m_both = a.map("meeting schedule dentist appointment", k_regions=3, bank="both")
            self.assertEqual(m_iso.bank, "isolated")
            self.assertEqual(m_late.bank, "late")
            self.assertEqual(m_both.bank, "both")
            opened = a.open(m_iso.regions[0].pointers[0])
            self.assertTrue(len(opened.text) > 0)
        finally:
            a.close()

    @unittest.skipUnless((RFC_FIXTURE / "sources" / "SOURCES.json").is_file(), "RFC fixture missing")
    def test_rfc_docs_build_and_g4_withdrawal_lifecycle(self) -> None:
        out_dir = self.tmp / "rfc"
        a0 = Atlas.build(RFC_FIXTURE / "sources", out_dir, encoder="bge_isolated")
        try:
            st0 = a0.stats()
            self.assertEqual(st0["active_docs"], 12)
            self.assertEqual(a0.env_by_doc_id["old-rule"].status, "superseded")
            self.assertEqual(a0.env_by_doc_id["new-rule"].status, "active")

            m0 = a0.map("HTTP POST 200 cache invalidation Location URI origin RFC 9111", k_regions=3)
            self.assertGreaterEqual(len(m0.regions), 1)
            opened = a0.open(m0.regions[0].pointers[0])
            self.assertTrue(len(opened.text) > 0)

            # Simulate G4 withdrawal of new-rule while supersession witness stays active!
            a1 = a0.update(remove=["new-rule"], event="G4_withdraw_new_rule")
            try:
                m1 = a1.map("HTTP POST 200 cache invalidation Location URI origin RFC 9111", k_regions=3)
                self.assertIn("new-rule", [w["doc_id"] for w in m1.absence.withdrawn_nearby])
                self.assertEqual(a1.env_by_doc_id["old-rule"].status, "superseded")
                all_aw_g4 = [w for r in m1.regions for w in r.authority_witnesses]
                sup_w = next(w for w in all_aw_g4 if w["doc_id"] == "supersession")
                # Opening the surfaced authority witness pointer MUST include the exact Obsoletes: 7234 line!
                self.assertIn("Obsoletes:", a1.open(sup_w["pointer"]).text)
                with self.assertRaises(UnavailablePointerError):
                    a1.open("new-rule")
                # Historical pin G0/gen0 still opens new-rule cleanly!
                self.assertIn("4.4", a1.open("new-rule", pin=a0.pin).text)
            finally:
                a1.close()
        finally:
            a0.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
