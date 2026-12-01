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
from atlas.envelopes import normalize_date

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


class TestDateNormalization(unittest.TestCase):
    def test_dates_never_truncate_month_names(self) -> None:
        self.assertEqual(normalize_date("November 16, 2021"), "2021-11-16")
        self.assertEqual(normalize_date("April 08, 2024"), "2024-04-08")
        self.assertEqual(normalize_date("14 Aug 2025"), "2025-08-14")
        self.assertEqual(normalize_date("2023-04-18T23:45:00-04:00"), "2023-04-18")
        self.assertEqual(normalize_date("June 2022"), "2022-06")
        self.assertEqual(normalize_date(""), "")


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
        a.close()

        # Physically remove raw source bytes (docs.bin) to prove map() never touches corpus text.
        (out_dir / "base" / "docs.bin").unlink()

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
        ptr = a.map("python gpu thermal guard", k_regions=1).regions[0].pointers[0]
        a.close()

        # Mutate 1 byte in docs.bin -> open() MUST raise IntegrityError
        blob_path = out_dir / "base" / "docs.bin"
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

        # Mutate 1 byte in vectors.npy -> Atlas.load(verify_hashes=True) MUST raise IntegrityError
        vec_path = out_dir / "base" / "vectors.npy"
        vraw = bytearray(vec_path.read_bytes())
        vraw[-1] ^= 0x01
        vec_path.write_bytes(bytes(vraw))
        with self.assertRaises(IntegrityError):
            Atlas.load(out_dir, verify_hashes=True, encoder=self.enc)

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
