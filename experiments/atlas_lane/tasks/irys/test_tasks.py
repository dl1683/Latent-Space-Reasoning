"""Comprehensive unit, synthetic-fixture, security, privacy, and integration tests
for the E2E Stage-2 ant-irys task set."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

HERE = Path(__file__).resolve().parent
ATLAS_ROOT = HERE.parents[1]
BENCH_SCHEMA_PATH = (ATLAS_ROOT / "bench" / "schema.py").resolve()
E2E_GRADE_PATH = (ATLAS_ROOT / "e2e0" / "e2e_grade.py").resolve()

if __package__:
    from . import rubrics, tasks
else:
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import rubrics  # type: ignore[import-not-found]
    import tasks  # type: ignore[import-not-found]


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_pdf_text(path: Path, pages: list[str]) -> None:
    import fitz

    doc = fitz.open()
    for text in pages:
        page = doc.new_page(width=612, height=792)
        if text:
            page.insert_text((72, 100), text, fontsize=18)
    doc.save(path)
    doc.close()


def _make_pdf_raster_pages(path: Path, page_specs: list[tuple[str, bool]]) -> None:
    """Create a PDF where each entry is (text, rasterize_as_image_only)."""
    import fitz

    out = fitz.open()
    for text, as_image in page_specs:
        if as_image:
            tmp = fitz.open()
            tp = tmp.new_page(width=612, height=300)
            tp.insert_text((48, 120), text, fontsize=22)
            pix = tp.get_pixmap(dpi=150)
            png_bytes = pix.tobytes("png")
            tmp.close()

            page = out.new_page(width=612, height=300)
            page.insert_image(page.rect, stream=png_bytes)
        else:
            page = out.new_page(width=612, height=300)
            page.insert_text((48, 120), text, fontsize=18)
    out.save(path)
    out.close()


def _build_synthetic_projects(root: Path) -> tuple[Path, Path]:
    """Build a self-contained synthetic ant-irys layout with repo + private PDF archive."""
    projects = root / "projects"
    anim_root = root / "private_anim_docs"
    anim_root.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic gemini-cli repo snapshot
    repo_base = projects / "ant-irys" / "results" / "ad_hoc_repo_eval" / "tasks" / "gemini-cli-agent-tooling"
    snap_dir = repo_base / "source_documents"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "README.md").write_text("# Synthetic Gemini CLI\nTool loop uses max_turns=8.\n", encoding="utf-8")
    (snap_dir / "tools.txt").write_text("SOURCE_PATH: synthetic/tools.ts\nexport const TOOL_TIMEOUT_MS = 15000;\n", encoding="utf-8")
    # Include a holdout file that must NEVER be read or admitted.
    (snap_dir / "secret_holdout_check.txt").write_text("SHOULD NEVER BE OPENED\n", encoding="utf-8")

    repo_qbank = [
        {
            "id": 1,
            "type": "extraction",
            "difficulty": "standard",
            "question": "What are max_turns and TOOL_TIMEOUT_MS in this snapshot?",
            "requires_documents": ["README.md", "tools.txt"],
        },
        {
            "id": 2,
            "type": "gap-identification",
            "difficulty": "expert",
            "question": "Check the forbidden holdout file.",
            "requires_documents": ["secret_holdout_check.txt"],
        },
        {
            "id": 3,
            "type": "analysis",
            "difficulty": "analytical",
            "question": "Reserve question not present in smoke tasks.",
            "requires_documents": ["README.md"],
        },
    ]
    (repo_base / "questions.json").write_text(json.dumps(repo_qbank, indent=2), encoding="utf-8")
    (repo_base / "gold_standard.md").write_text(
        "# Gold Standard\n\n"
        "## 1. Synthetic Q1\nSENTINEL_GOLD_EXEMPLAR_PHRASE_XYZ: max_turns is 8 and TOOL_TIMEOUT_MS is 15000.\n\n"
        "## 2. Synthetic Q2\nExcluded holdout exemplar.\n",
        encoding="utf-8",
    )

    smoke_root = projects / "ant-irys" / "results" / "smoke_v3" / "ad_hoc"
    for q in repo_qbank[:2]:
        tdir = smoke_root / "tasks" / "gemini-cli" / f"q{q['id']}"
        tdir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(snap_dir, tdir / "source_documents")
        task_obj = {
            "task_id": f"gemini-cli/q{q['id']}",
            "instructions": q["question"],
            "metadata": {
                "question_id": q["id"],
                "type": q["type"],
                "difficulty": q["difficulty"],
                "requires_documents": q["requires_documents"],
            },
        }
        (tdir / "task.json").write_text(json.dumps(task_obj, indent=2), encoding="utf-8")

    # 2. Synthetic private animations PDF archive (text + pure-image OCR + thin-cover OCR + KEY_MATERIAL + ~$lock)
    _make_pdf_text(anim_root / "01-normal-article.pdf", ["Alpha benchmark result is 42 percent accuracy."])
    _make_pdf_raster_pages(
        anim_root / "02-scanned-slide.pdf",
        [("BETA SCANNED SLIDE VALUE 771", True)],
    )
    _make_pdf_raster_pages(
        anim_root / "03-thin-cover-scan.pdf",
        [
            ("Thin Cover Page Only", False),
            ("GAMMA SCANNED PAGE TWO 882", True),
            ("DELTA SCANNED PAGE THREE 993", True),
            ("EPSILON SCANNED PAGE FOUR 445", True),
        ],
    )
    synth_key_token = "AK" + "IA" + "23456789ABCDEFGH"
    _make_pdf_raster_pages(
        anim_root / "04-key-material-scan.pdf",
        [(synth_key_token, True)],
    )
    (anim_root / "~$temp-lock.pdf").write_bytes(b"not a pdf")

    anim_qbank = [
        {
            "id": 1,
            "type": "cross-document",
            "difficulty": "analytical",
            "cross_domain_angle": "PRIVATE_ANGLE_DO_NOT_PUBLISH",
            "question": "Synthesize normal, pure-scanned, and thin-cover scanned articles.",
            "requires_documents": [
                "01-normal-article.pdf",
                "02-scanned-slide.pdf",
                "03-thin-cover-scan.pdf",
            ],
        }
    ]
    anim_qbank_path = projects / "ant-irys" / "results" / "ad_hoc_repo_eval" / "questions.json"
    anim_qbank_path.write_text(json.dumps(anim_qbank, indent=2), encoding="utf-8")

    anim_tdir = smoke_root / "tasks" / "animations" / "q1"
    anim_tdir.mkdir(parents=True, exist_ok=True)
    (anim_tdir / "task.json").write_text(
        json.dumps(
            {
                "task_id": "animations/q1",
                "docs_path": str(anim_root),
                "instructions": anim_qbank[0]["question"],
                "metadata": {
                    "question_id": 1,
                    "type": anim_qbank[0]["type"],
                    "difficulty": anim_qbank[0]["difficulty"],
                    "cross_domain_angle": anim_qbank[0]["cross_domain_angle"],
                    "requires_documents": anim_qbank[0]["requires_documents"],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (smoke_root / "manifest.json").write_text(
        json.dumps({"tasks": [{"task_id": "gemini-cli/q1"}, {"task_id": "animations/q1"}]}, indent=2),
        encoding="utf-8",
    )
    return projects, anim_root


class TestSyntheticSecurityAndContracts(unittest.TestCase):
    """Self-contained tests independent of local owner files."""

    def test_schema_import_isolation_with_unrelated_preloaded_schema(self) -> None:
        bench_schema = _load_module_from_path("test_bench_schema_ref", BENCH_SCHEMA_PATH)
        prev_schema = sys.modules.get("schema")
        prev_cached = sys.modules.pop("atlas_lane_bench_schema", None)
        try:
            dummy = types.ModuleType("schema")
            dummy.__file__ = str(Path(tempfile.gettempdir()) / "unrelated_schema.py")
            sys.modules["schema"] = dummy
            reloaded = _load_module_from_path("test_isolated_irys_tasks", HERE / "tasks.py")
            self.assertIsNot(reloaded.schema, dummy)
            self.assertEqual(Path(reloaded.schema.__file__).resolve(), BENCH_SCHEMA_PATH)
            self.assertEqual(reloaded.Corpus.__name__, bench_schema.Corpus.__name__)
        finally:
            if prev_schema is not None:
                sys.modules["schema"] = prev_schema
            else:
                sys.modules.pop("schema", None)
            if prev_cached is not None:
                sys.modules["atlas_lane_bench_schema"] = prev_cached
            sys.modules.pop("test_isolated_irys_tasks", None)

    def test_refuse_stage_root_inside_git_repo(self) -> None:
        with self.assertRaisesRegex(ValueError, "inside git checkout"):
            tasks.stage_all(stage_root=HERE / "_forbidden_in_repo_stage", sources=["gemini-cli"])

    def test_relpath_and_windows_junction_rejection(self) -> None:
        for bad in ("../escape.txt", "/abs/path.txt", "C:/win/abs.txt", "sub/~$lock.pdf", "a/holdout_x.py", "a/secrets.json"):
            with self.assertRaises(ValueError, msg=bad):
                tasks._validate_relpath(bad)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            allowed_dir = root / "corpus"
            outside_dir = root / "outside"
            allowed_dir.mkdir()
            outside_dir.mkdir()
            (outside_dir / "leak.txt").write_text("outside data", encoding="utf-8")

            link_dir = allowed_dir / "linked"
            created = False
            try:
                os.symlink(outside_dir, link_dir, target_is_directory=True)
                created = True
            except OSError:
                if os.name == "nt":
                    cp = subprocess.run(
                        ["cmd", "/c", "mklink", "/J", str(link_dir), str(outside_dir)],
                        capture_output=True,
                        text=True,
                    )
                    created = cp.returncode == 0
            self.assertTrue(created, "Could not create symlink or Windows junction for traversal test")
            self.assertTrue(tasks.is_link(link_dir))
            with self.assertRaisesRegex(ValueError, "symlink|junction|Refused"):
                tasks._safe_resolve_under("linked/leak.txt", allowed_dir)

    def test_synthetic_stage_ocr_cache_parity_and_key_material_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            projects, anim_root = _build_synthetic_projects(tmp_path)
            stage_root = tmp_path / "stage_out"
            man_path = tmp_path / "git_sim" / "manifest.json"
            pins_dir = tmp_path / "git_sim" / "pins"

            # Cold OCR stage
            m_cold = tasks.stage_all(
                projects_root=projects,
                animations_root=anim_root,
                stage_root=stage_root,
                manifest_path=man_path,
                pins_dir=pins_dir,
                workers=1,
                sources=["gemini-cli", "animations"],
            )
            self.assertEqual(m_cold["counts"]["corpora"], 2)
            self.assertEqual(m_cold["counts"]["admitted_tasks"], 2)
            self.assertEqual(m_cold["counts"]["excluded_tasks"], 1)
            self.assertEqual(m_cold["excluded_tasks"][0]["id"], "gemini-cli/q2")
            self.assertEqual(m_cold["excluded_tasks"][0]["reason"], "requires_forbidden_path")
            self.assertNotIn("secret_holdout_check", man_path.read_text(encoding="utf-8"))
            self.assertNotIn("PRIVATE_ANGLE_DO_NOT_PUBLISH", man_path.read_text(encoding="utf-8"))
            self.assertNotIn("01-normal-article.pdf", man_path.read_text(encoding="utf-8"))
            self.assertFalse((pins_dir / "animations.json").exists())
            self.assertTrue((pins_dir / "gemini-cli.json").exists())
            self.assertNotIn("secret_holdout_check", (pins_dir / "gemini-cli.json").read_text(encoding="utf-8"))

            # Verify KEY_MATERIAL scanned PDF was excluded AND never written into _ocr_cache!
            anim_cmeta = m_cold["corpora"]["animations"]
            self.assertEqual(anim_cmeta["doc_count"], 3)
            self.assertEqual(anim_cmeta["ocr_doc_count"], 2)
            self.assertEqual(anim_cmeta["excluded_files_summary"]["by_reason"].get("excluded_key_material"), 1)
            self.assertEqual(anim_cmeta["excluded_files_summary"]["by_reason"].get("forbidden_or_temp_or_link"), 1)
            ocr_cache = stage_root / "_ocr_cache"
            self.assertTrue(ocr_cache.is_dir())
            synth_key_token = "AK" + "IA" + "23456789ABCDEFGH"
            for cf in ocr_cache.glob("*.json"):
                self.assertNotIn(synth_key_token, cf.read_text(encoding="utf-8"))

            # Warm OCR re-stage must produce identical hashes.
            m_warm = tasks.stage_all(
                projects_root=projects,
                animations_root=anim_root,
                stage_root=stage_root,
                manifest_path=man_path,
                pins_dir=pins_dir,
                workers=1,
                sources=["gemini-cli", "animations"],
            )
            self.assertEqual(
                m_cold["corpora"]["animations"]["snapshot_sha256"],
                m_warm["corpora"]["animations"]["snapshot_sha256"],
            )
            self.assertEqual(
                m_cold["corpora"]["animations"]["staged_documents_sha256"],
                m_warm["corpora"]["animations"]["staged_documents_sha256"],
            )

            # Full Document, Task, and Unit parity between staged and live (including OCR docs!).
            c_staged = tasks.load_corpus(
                "animations",
                source_mode="staged",
                projects_root=projects,
                animations_root=anim_root,
                stage_root=stage_root,
                manifest_path=man_path,
                pins_dir=pins_dir,
                verify_hashes=True,
            )
            c_live = tasks.load_corpus(
                "animations",
                source_mode="live",
                projects_root=projects,
                animations_root=anim_root,
                stage_root=stage_root,
                manifest_path=man_path,
                pins_dir=pins_dir,
                verify_hashes=True,
            )
            self.assertEqual(set(c_staged.documents), set(c_live.documents))
            self.assertIn("771", c_staged.documents["02-scanned-slide.pdf"].text)
            self.assertIn("Thin Cover Page", c_staged.documents["03-thin-cover-scan.pdf"].text)
            self.assertIn("882", c_staged.documents["03-thin-cover-scan.pdf"].text)
            for did in c_staged.documents:
                self.assertEqual(c_staged.documents[did].text, c_live.documents[did].text)
            self.assertEqual(list(tasks.iter_units(c_staged)), list(tasks.iter_units(c_live)))

            # Blind load with verify_live_sources=True must NOT read gold_standard.md!
            gold_file = projects / "ant-irys/results/ad_hoc_repo_eval/tasks/gemini-cli-agent-tooling/gold_standard.md"
            orig_gold = gold_file.read_bytes()
            gold_file.write_bytes(b"# Tampered gold\n## 1. X\nTampered\n")
            c_blind = tasks.load_corpus(
                "gemini-cli",
                source_mode="staged",
                include_exemplars=False,
                verify_live_sources=True,
                verify_hashes=True,
                projects_root=projects,
                animations_root=anim_root,
                stage_root=stage_root,
                manifest_path=man_path,
                pins_dir=pins_dir,
            )
            self.assertEqual(len(c_blind.tasks), 1)
            # Enabling include_exemplars or check_gold MUST detect the gold tamper.
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                tasks.load_corpus(
                    "gemini-cli",
                    source_mode="staged",
                    include_exemplars=True,
                    verify_hashes=True,
                    projects_root=projects,
                    animations_root=anim_root,
                    stage_root=stage_root,
                    manifest_path=man_path,
                    pins_dir=pins_dir,
                )
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                tasks.verify_corpus_pin(
                    "gemini-cli",
                    projects_root=projects,
                    animations_root=anim_root,
                    stage_root=stage_root,
                    manifest_path=man_path,
                    pins_dir=pins_dir,
                    check_gold=True,
                )
            gold_file.write_bytes(orig_gold)

            # Verify agent vs grader isolation even when loaded with include_exemplars=True.
            c_with_ex = tasks.load_corpus(
                "gemini-cli",
                include_exemplars=True,
                projects_root=projects,
                animations_root=anim_root,
                stage_root=stage_root,
                manifest_path=man_path,
                pins_dir=pins_dir,
            )
            agent_spec = tasks.to_e2e_agent_spec(c_with_ex, external_transport=False)
            agent_blob = json.dumps(agent_spec)
            self.assertNotIn("SENTINEL_GOLD_EXEMPLAR_PHRASE_XYZ", agent_blob)
            self.assertNotIn("rubric", agent_spec["tasks"][0])
            self.assertNotIn("evidence", agent_spec["tasks"][0])
            self.assertNotIn("exemplar", agent_spec["tasks"][0])

            grader_spec = tasks.to_e2e_grader_spec(
                c_with_ex,
                corpus_snapshot_sha256=m_cold["corpora"]["gemini-cli"]["snapshot_sha256"],
                external_transport=False,
            )
            self.assertIn("SENTINEL_GOLD_EXEMPLAR_PHRASE_XYZ", grader_spec["tasks"][0]["exemplar"]["text"])

            # Verify external transport refusal for non-external corpora.
            with self.assertRaises(PermissionError):
                tasks.to_e2e_agent_spec(c_with_ex, external_transport=True)
            with self.assertRaises(PermissionError):
                tasks.to_e2e_grader_spec(
                    c_with_ex,
                    corpus_snapshot_sha256=m_cold["corpora"]["gemini-cli"]["snapshot_sha256"],
                    external_transport=True,
                )
            with self.assertRaises(PermissionError):
                tasks.to_e2e_agent_spec(c_staged, external_transport=True)

    def test_failed_stage_preserves_prior_manifest_and_subset_restage_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            projects, anim_root = _build_synthetic_projects(tmp_path)
            stage_root = tmp_path / "stage_out"
            man_path = tmp_path / "git_sim" / "manifest.json"
            pins_dir = tmp_path / "git_sim" / "pins"

            tasks.stage_all(
                projects_root=projects,
                animations_root=anim_root,
                stage_root=stage_root,
                manifest_path=man_path,
                pins_dir=pins_dir,
                workers=1,
                sources=["gemini-cli", "animations"],
            )
            before_manifest = man_path.read_bytes()
            before_pin = (pins_dir / "gemini-cli.json").read_bytes()

            # Break animations task so staging fails midway; prior manifest and pin must remain untouched.
            anim_tj = projects / "ant-irys/results/smoke_v3/ad_hoc/tasks/animations/q1/task.json"
            orig_anim_tj = anim_tj.read_bytes()
            bad_obj = json.loads(orig_anim_tj.decode("utf-8"))
            bad_obj["instructions"] = "Mismatched question text"
            anim_tj.write_text(json.dumps(bad_obj), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                tasks.stage_all(
                    projects_root=projects,
                    animations_root=anim_root,
                    stage_root=stage_root,
                    manifest_path=man_path,
                    pins_dir=pins_dir,
                    workers=1,
                    sources=["gemini-cli", "animations"],
                )
            self.assertEqual(man_path.read_bytes(), before_manifest)
            self.assertEqual((pins_dir / "gemini-cli.json").read_bytes(), before_pin)
            anim_tj.write_bytes(orig_anim_tj)

            # Subset re-stage after updating smoke_v3 manifest must update retained subsets and avoid duplicate exclusions.
            smoke_man = projects / "ant-irys/results/smoke_v3/ad_hoc/manifest.json"
            smoke_man.write_text(json.dumps({"tasks": [{"task_id": "gemini-cli/q1"}]}), encoding="utf-8")
            m_sub = tasks.stage_all(
                projects_root=projects,
                animations_root=anim_root,
                stage_root=stage_root,
                manifest_path=man_path,
                pins_dir=pins_dir,
                workers=1,
                sources=["gemini-cli"],
            )
            self.assertEqual(len(m_sub["excluded_tasks"]), 1)
            anim_entry = next(t for t in m_sub["tasks"] if t["id"] == "animations/q1")
            self.assertFalse(anim_entry["in_smoke_manifest"])

            # Forbidden path inside a tampered task.json must STILL be rejected even with verify_hashes=False.
            gc_tj = projects / "ant-irys/results/smoke_v3/ad_hoc/tasks/gemini-cli/q1/task.json"
            gc_obj = json.loads(gc_tj.read_text(encoding="utf-8"))
            gc_obj["metadata"]["requires_documents"].append("secret_holdout_check.txt")
            gc_tj.write_text(json.dumps(gc_obj), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "forbidden"):
                tasks.load_corpus(
                    "gemini-cli",
                    verify_hashes=False,
                    projects_root=projects,
                    animations_root=anim_root,
                    stage_root=stage_root,
                    manifest_path=man_path,
                    pins_dir=pins_dir,
                )

    def test_transport_guard_policy_matrix(self) -> None:
        for allowed_src in ("datadog", "datadog/qddog-q001", "servicenow", "servicenow/q1"):
            tasks.assert_transport_allowed(allowed_src, external_transport=True)
            tasks.assert_transport_allowed(allowed_src, external_transport=False)
        for blocked_src in ("animations", "animations/q1", "gemini-cli/q1", "latent-space/q1", "mapu/q1"):
            tasks.assert_transport_allowed(blocked_src, external_transport=False)
            with self.assertRaises(PermissionError):
                tasks.assert_transport_allowed(blocked_src, external_transport=True)

    def test_rubrics_and_e2e_grade_contract_and_exemplar_binding(self) -> None:
        # Verify SEC domain guard accurately distinguishes audited 10-K financial statements vs unaudited/reviewed 10-Q.
        sec_rubric = rubrics.render_rubric(
            rubrics.RubricSpec("analysis", "expert", "sec_ir_filings", required_evidence_labels=("FY2025 Form 10-K",))
        )
        self.assertIn("audited annual financial statements", sec_rubric)
        self.assertIn("unaudited/reviewed interim statements (Form 10-Q)", sec_rubric)
        self.assertIn("Anchored 0-10 scale", sec_rubric)

        # Verify direct compatibility with A/e2e0/e2e_grade.prepare_item.
        e2e_dir = str(E2E_GRADE_PATH.parent)
        added = False
        if e2e_dir not in sys.path:
            sys.path.insert(0, e2e_dir)
            added = True
        try:
            e2e_grade = _load_module_from_path("test_e2e_grade_contract", E2E_GRADE_PATH)
        finally:
            if added:
                sys.path.remove(e2e_dir)
            sys.modules.pop("test_e2e_grade_contract", None)

        exemplar = {
            "mode": "exemplar_only",
            "non_prescriptive": True,
            "task_id": "gemini-cli/q5",
            "corpus_snapshot_sha256": "snap123",
            "section": 5,
            "sha256": "abc",
            "text": "Reasonable expert exemplar text.",
        }
        payload = rubrics.build_judge_payload(
            key="cand-01",
            task_id="gemini-cli/q5",
            corpus_snapshot_sha256="snap123",
            question="How does memory work?",
            answer="Memory loads GEMINI.md files [E01].",
            citations=[{"ref": "E01", "source": "tools_memory.md", "text": "snippet"}],
            packet=[{"need": "tools_memory.md", "mode": "all", "document_ids": ["tools_memory.md"]}],
            rubric=sec_rubric,
            exemplar=exemplar,
        )
        self.assertEqual(e2e_grade.prepare_item(payload), ["tools_memory.md"])
        self.assertEqual(payload["grading_mode"], "reference_free")
        self.assertEqual(payload["exemplar"]["mode"], "exemplar_only")

        # Reject cross-task exemplar binding mismatch.
        with self.assertRaisesRegex(ValueError, "task_id mismatch"):
            rubrics.build_judge_payload(
                key="cand-02",
                task_id="gemini-cli/q6",
                corpus_snapshot_sha256="snap123",
                question="Q",
                answer="A",
                citations=[],
                packet=[{"need": "doc.md"}],
                rubric=sec_rubric,
                exemplar=exemplar,
            )

        # Reject cross-snapshot exemplar binding mismatch.
        with self.assertRaisesRegex(ValueError, "corpus_snapshot_sha256 mismatch"):
            rubrics.build_judge_payload(
                key="cand-03",
                task_id="gemini-cli/q5",
                corpus_snapshot_sha256="other_snap",
                question="Q",
                answer="A",
                citations=[],
                packet=[{"need": "doc.md"}],
                rubric=sec_rubric,
                exemplar=exemplar,
            )

        # Reject empty or duplicate need labels in packet.
        with self.assertRaisesRegex(ValueError, "at least one"):
            rubrics.build_judge_payload(
                key="cand-04",
                task_id="gemini-cli/q5",
                corpus_snapshot_sha256="snap123",
                question="Q",
                answer="A",
                citations=[],
                packet=[],
                rubric=sec_rubric,
            )
        with self.assertRaisesRegex(ValueError, "unique"):
            rubrics.build_judge_payload(
                key="cand-05",
                task_id="gemini-cli/q5",
                corpus_snapshot_sha256="snap123",
                question="Q",
                answer="A",
                citations=[],
                packet=[{"need": "dup"}, {"need": "dup"}],
                rubric=sec_rubric,
            )


class TestLiveIrysStage2TaskSet(unittest.TestCase):
    """Integration tests over all 6 staged Stage-2 corpora and 126 admitted tasks."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = tasks.load_manifest()
        cls.bench_schema = _load_module_from_path("test_live_bench_schema", BENCH_SCHEMA_PATH)

    def test_schema_identity(self) -> None:
        self.assertEqual(Path(tasks.schema.__file__).resolve(), BENCH_SCHEMA_PATH)
        self.assertEqual(tasks.Corpus.__name__, "Corpus")
        self.assertEqual(tasks.Document.__name__, "Document")
        self.assertEqual(tasks.Evidence.__name__, "Evidence")
        self.assertEqual(tasks.Task.__name__, "Task")
        self.assertEqual(tasks.Unit.__name__, "Unit")

    def test_manifest_counts_and_exclusions(self) -> None:
        counts = self.manifest["counts"]
        self.assertEqual(counts["corpora"], 6)
        self.assertEqual(counts["admitted_tasks"], 126)
        self.assertEqual(counts["excluded_tasks"], 3)
        self.assertEqual(counts["smoke_manifest_admitted"], 29)
        self.assertEqual(counts["balanced30_admitted"], 30)
        self.assertEqual(counts["total_documents"], 429 + 426 + 11 + 7 + 10 + 454)
        self.assertGreaterEqual(counts["total_ocr_documents"], 2)

        excluded_ids = {row["id"] for row in self.manifest["excluded_tasks"]}
        self.assertEqual(excluded_ids, {"latent-space/q7", "latent-space/q17", "latent-space/q24"})
        admitted_ids = {row["id"] for row in self.manifest["tasks"]}
        self.assertTrue(admitted_ids.isdisjoint(excluded_ids))

        per_source: dict[str, int] = {}
        for row in self.manifest["tasks"]:
            if row["in_balanced30"]:
                per_source[row["source"]] = per_source.get(row["source"], 0) + 1
        self.assertEqual(per_source, {s: 5 for s in tasks.SOURCES})

    def test_verify_all_pins_live_staged_and_gold(self) -> None:
        reports = tasks.verify_all(check_live_files=True, check_staged_cache=True, check_gold=True)
        self.assertEqual(len(reports), 6)
        for rep in reports:
            self.assertTrue(rep["ok"], rep)
            self.assertTrue(rep["staged_cache_verified"], rep)
            self.assertGreater(rep["live_files_verified"], 0)
            self.assertGreater(rep["tasks_verified"], 0)
            if rep["source"] in tasks.REPO_EVAL_FOLDERS:
                self.assertTrue(rep["gold_verified"], rep)
            else:
                self.assertFalse(rep["gold_verified"], rep)

    def test_load_all_corpora_staged_and_validate(self) -> None:
        loaded = tasks.load_all(subset="all", source_mode="staged", verify_hashes=True)
        self.assertEqual(set(loaded), set(tasks.SOURCES))
        total_tasks = 0
        for src, corpus in loaded.items():
            corpus.validate()
            total_tasks += len(corpus.tasks)
            for doc_id, doc in corpus.documents.items():
                self.assertTrue(tasks.allowed(Path(doc_id)), f"Forbidden doc_id: {doc_id}")
                self.assertTrue(tasks.allowed(Path(doc.source)), f"Forbidden source: {doc.source}")
                self.assertFalse(Path(doc.source).name.startswith("~$"))
                self.assertIsNone(tasks.KEY_MATERIAL.search(doc.text))
            for task in corpus.tasks:
                self.assertIsNone(task.exact)
                self.assertIn("REFERENCE-FREE", task.rubric)
                self.assertIn("false closure", task.rubric.lower())
                self.assertEqual(task.external_judge_ok, tasks.SOURCE_CONFIGS[src].external_judge_ok)
                if src in tasks.REPO_EVAL_FOLDERS:
                    self.assertIsInstance(task.gold, dict)
                    self.assertEqual(task.gold["mode"], "exemplar_only")
                    self.assertFalse(task.gold.get("loaded", True))
                    self.assertNotIn("text", task.gold)
                else:
                    self.assertIsNone(task.gold)
        self.assertEqual(total_tasks, 126)

    def test_exact_sec_ir_evidence_groups_and_fad_ocr(self) -> None:
        ddog = tasks.load_corpus("datadog", source_mode="staged", verify_hashes=True)
        q19 = next(t for t in ddog.tasks if t.id == "datadog/qddog-q019")
        sc13_groups = [g for g in q19.evidence if "SC 13G/A" in g.label]
        self.assertEqual(len(sc13_groups), 4)
        self.assertEqual(
            {g.label.split(" — ", 1)[1] for g in sc13_groups},
            {"BlackRock, Inc.", "The Vanguard Group", "Olivier Pomel", "ICONIQ Strategic Partners II, L.P."},
        )

        snow = tasks.load_corpus("servicenow", source_mode="staged", verify_hashes=True)
        fad_id = "ir/documents/doc_downloads_financial-analyst-day_servicenow-financial-analyst-day-2025.pdf"
        self.assertIn(fad_id, snow.documents)
        self.assertGreater(len(snow.documents[fad_id].text), 10_000)

        # Verify all 6 tasks requiring 2025 FAD resolve to it.
        fad_tasks = [t.id for t in snow.tasks if any(fad_id in g.ids for g in t.evidence)]
        self.assertEqual(
            sorted(fad_tasks),
            ["servicenow/q12", "servicenow/q13", "servicenow/q14", "servicenow/q19", "servicenow/q22", "servicenow/q6"],
        )

        # q10 must be strictly Q1 FY2023 .. Q1 FY2026 (no Q2/Q3/Q4 quarterly decks/releases).
        q10 = next(t for t in snow.tasks if t.id == "servicenow/q10")
        q10_er_groups = [g for g in q10.evidence if "earnings releases and investor presentations" in g.label]
        self.assertEqual(len(q10_er_groups), 8)
        for g in q10_er_groups:
            self.assertIn("Q1 FY202", g.label)
            for did in g.ids:
                self.assertNotRegex(did, r"_q[234]_|q[234]-202|4Q25")

        # q21 must cover all 13 quarters Q1 FY2023 .. Q1 FY2026 (26 IR release/presentation groups) + 10 10-Qs.
        q21 = next(t for t in snow.tasks if t.id == "servicenow/q21")
        q21_er_groups = [g for g in q21.evidence if "earnings releases and investor presentations" in g.label]
        q21_10q_groups = [g for g in q21.evidence if "Form 10-Q filings" in g.label]
        self.assertEqual(len(q21_er_groups), 26)
        self.assertEqual(len(q21_10q_groups), 10)

    def test_subsets_and_filters(self) -> None:
        smoke_all = tasks.load_all(subset="smoke_manifest", verify_hashes=False)
        self.assertEqual(sum(len(c.tasks) for c in smoke_all.values()), 29)
        bal30 = tasks.load_all(subset="balanced30", verify_hashes=False)
        self.assertEqual(sum(len(c.tasks) for c in bal30.values()), 30)
        for src, c in bal30.items():
            self.assertEqual(len(c.tasks), 5, src)
        with self.assertRaises(KeyError):
            tasks.load_task("latent-space/q24")

    def test_live_vs_staged_parity_for_repo_corpora(self) -> None:
        for src in ("gemini-cli", "latent-space", "mapu"):
            c_staged = tasks.load_corpus(src, source_mode="staged", verify_hashes=True)
            c_live = tasks.load_corpus(src, source_mode="live", verify_hashes=True)
            self.assertEqual(set(c_staged.documents), set(c_live.documents))
            for doc_id in c_staged.documents:
                self.assertEqual(c_staged.documents[doc_id].text, c_live.documents[doc_id].text)
            self.assertEqual([t.id for t in c_staged.tasks], [t.id for t in c_live.tasks])
            self.assertEqual(list(tasks.iter_units(c_staged)), list(tasks.iter_units(c_live)))

    def test_exemplar_loading_and_e2e_specs(self) -> None:
        corpus, task = tasks.load_task("gemini-cli/q5", include_exemplars=True, verify_hashes=True)
        snap = self.manifest["corpora"]["gemini-cli"]["snapshot_sha256"]
        self.assertIsInstance(task.gold, dict)
        self.assertEqual(task.gold["mode"], "exemplar_only")
        self.assertEqual(task.gold["task_id"], "gemini-cli/q5")
        self.assertEqual(task.gold["corpus_snapshot_sha256"], snap)
        self.assertTrue(task.gold["non_prescriptive"])
        self.assertIn("NOT AN ANSWER KEY", task.gold["usage_rule"])

        agent_spec = tasks.to_e2e_agent_spec(corpus, external_transport=False)
        self.assertNotIn(task.gold["text"][:40], json.dumps(agent_spec))
        grader_spec = tasks.to_e2e_grader_spec(corpus, corpus_snapshot_sha256=snap, external_transport=False)
        self.assertEqual(grader_spec["tasks"][0]["exemplar"]["text"], task.gold["text"])

        ex_mapu = tasks.load_exemplar("mapu/q2")
        self.assertIsNotNone(ex_mapu)
        self.assertEqual(ex_mapu["section"], 2)
        self.assertEqual(ex_mapu["task_id"], "mapu/q2")
        self.assertIsNone(tasks.load_exemplar("datadog/qddog-q001"))
        self.assertIsNone(tasks.load_exemplar("animations/q2"))

        payload = tasks.build_judge_payload(
            key="cand-01",
            task_id=task.id,
            corpus_snapshot_sha256=snap,
            question=task.question,
            answer="Sample grounded answer [E01].",
            citations=[{"ref": "E01", "source": "tools_memory.md", "text": "snippet"}],
            packet=grader_spec["tasks"][0]["packet"],
            rubric=task.rubric,
            exemplar=task.gold,
        )
        self.assertEqual(payload["grading_mode"], "reference_free")
        self.assertEqual(payload["exemplar"]["task_id"], "gemini-cli/q5")

    def test_privacy_no_private_or_forbidden_strings_in_git_artifacts(self) -> None:
        self.assertFalse((HERE / "pins" / "animations.json").exists())
        git_blobs = [(HERE / "manifest.json").read_text(encoding="utf-8")]
        for pin_file in sorted((HERE / "pins").glob("*.json")):
            git_blobs.append(pin_file.read_text(encoding="utf-8"))
        combined = "\n".join(git_blobs)
        for forbidden_leak in (
            "James Wang.pdf",
            "Cost of Transformers.pdf",
            "oss business.pdf",
            "weka deepdive.pdf",
            "Why you should Don Quixote",
            "differential-evolution",
            "evaluate_diffusion_selector_holdout",
            "~$19-09-19",
        ):
            self.assertNotIn(forbidden_leak, combined)
        for tentry in self.manifest["tasks"]:
            if tentry["source"] == "animations":
                self.assertIsNone(tentry["cross_domain_angle"])
                self.assertNotIn("evidence", tentry)
                self.assertFalse(tentry["external_judge_ok"])
        anim_meta = self.manifest["corpora"]["animations"]
        self.assertFalse(anim_meta["external_judge_ok"])
        self.assertFalse(anim_meta["publish_file_list_in_git"])
        self.assertIsNone(anim_meta["git_pin_relpath"])

    def test_tamper_detection_with_exact_errors(self) -> None:
        cmeta = self.manifest["corpora"]["gemini-cli"]
        src_stage = tasks.DEFAULT_STAGE_ROOT / cmeta["staged_relpath"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            dst_stage = tmp_root / "stage" / cmeta["staged_relpath"]
            shutil.copytree(src_stage, dst_stage)

            # 1. Tamper documents.jsonl -> exact SHA-256 mismatch
            docs_file = dst_stage / "documents.jsonl"
            docs_file.write_bytes(docs_file.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                tasks.load_corpus(
                    "gemini-cli",
                    source_mode="staged",
                    stage_root=tmp_root / "stage",
                    verify_hashes=True,
                )

            # 2. Tamper file_manifest pin -> exact SHA-256 mismatch
            bad_pins = tmp_root / "pins"
            bad_pins.mkdir()
            pin_copy = bad_pins / "gemini-cli.json"
            pin_copy.write_bytes((HERE / "pins" / "gemini-cli.json").read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                tasks.load_corpus(
                    "gemini-cli",
                    source_mode="staged",
                    pins_dir=bad_pins,
                    verify_hashes=True,
                )

            # 3. Tamper manifest external_judge_ok for animations -> exact policy mismatch
            bad_manifest = tmp_root / "manifest.json"
            m_copy = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
            m_copy["corpora"]["animations"]["external_judge_ok"] = True
            bad_manifest.write_text(json.dumps(m_copy), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disagrees with policy"):
                tasks.load_corpus("animations", manifest_path=bad_manifest, verify_hashes=True)

            # 4. Tamper live source file -> exact SHA-256 mismatch
            live_src = (
                tasks.DEFAULT_PROJECTS_ROOT
                / "ant-irys/results/ad_hoc_repo_eval/tasks/gemini-cli-agent-tooling/source_documents"
            )
            fake_projects = tmp_root / "projects"
            fake_snap = (
                fake_projects
                / "ant-irys/results/ad_hoc_repo_eval/tasks/gemini-cli-agent-tooling/source_documents"
            )
            shutil.copytree(live_src, fake_snap)
            readme = fake_snap / "README.md"
            readme.write_text(readme.read_text(encoding="utf-8") + "\ntamper\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                tasks.load_corpus(
                    "gemini-cli",
                    source_mode="live",
                    projects_root=fake_projects,
                    verify_hashes=True,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
