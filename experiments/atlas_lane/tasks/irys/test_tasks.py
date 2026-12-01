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
        task_snap = tdir / "source_documents"
        task_snap.mkdir(parents=True, exist_ok=True)
        # Copy only admitted files; create the forbidden sentinel independently without ever reading it.
        for admitted_name in ("README.md", "tools.txt"):
            shutil.copy2(snap_dir / admitted_name, task_snap / admitted_name)
        (task_snap / "secret_holdout_check.txt").write_text("SHOULD NEVER BE OPENED\n", encoding="utf-8")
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
        alias_names = ("atlas_lane_bench_schema", "bench.schema", "experiments.atlas_lane.bench.schema")
        prev_aliases = {name: sys.modules.pop(name, None) for name in alias_names}
        try:
            dummy = types.ModuleType("schema")
            dummy.__file__ = str(Path(tempfile.gettempdir()) / "unrelated_schema.py")
            sys.modules["schema"] = dummy
            reloaded = _load_module_from_path("test_isolated_irys_tasks", HERE / "tasks.py")
            self.assertIsNot(reloaded.schema, dummy)
            self.assertIs(reloaded.schema, bench_schema)
            self.assertIs(reloaded.Corpus, bench_schema.Corpus)
            self.assertIs(reloaded.Task, bench_schema.Task)
            self.assertEqual(Path(reloaded.schema.__file__).resolve(), BENCH_SCHEMA_PATH)
        finally:
            if prev_schema is not None:
                sys.modules["schema"] = prev_schema
            else:
                sys.modules.pop("schema", None)
            for name, mod in prev_aliases.items():
                if mod is not None:
                    sys.modules[name] = mod
                else:
                    sys.modules.pop(name, None)
            sys.modules.pop("test_isolated_irys_tasks", None)
            sys.modules.pop("test_bench_schema_ref", None)

    def test_refuse_stage_root_inside_git_repo(self) -> None:
        with self.assertRaisesRegex(ValueError, "inside git checkout"):
            tasks.stage_all(stage_root=HERE / "_forbidden_in_repo_stage", sources=["gemini-cli"])

    def test_relpath_and_windows_junction_rejection(self) -> None:
        for bad in (
            "../escape.txt",
            "/abs/path.txt",
            "C:/win/abs.txt",
            "sub/~$lock.pdf",
            "a/holdout_x.py",
            "a/secrets.json",
            "a//b.txt",
            "a/./b.txt",
            "a\\b.txt",
            "a/file.txt:ads",
            "a/CON.txt",
            "a/CONIN$",
            "a/CONOUT$",
            "a/COM\u00b9.txt",
            "a/nul",
            "a/trailingdot.",
            "a/trailingspace ",
        ):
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
            self.assertTrue(tasks._is_reparse_or_link(link_dir))
            with self.assertRaisesRegex(ValueError, "symlink|junction|reparse|Refused"):
                tasks._safe_resolve_under("linked/leak.txt", allowed_dir)
            # Also reject linked staging subdirectories on write!
            with self.assertRaisesRegex(ValueError, "symlink|junction|reparse|Refused"):
                tasks._atomic_write_bytes(
                    link_dir / "escape.jsonl",
                    b"escape",
                    trusted_root=allowed_dir,
                    forbid_repo=True,
                )
            # Also reject linked ancestor in root path!
            with self.assertRaisesRegex(ValueError, "symlink|junction|reparse|Refused"):
                tasks._safe_resolve_root(link_dir)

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
                manifest_path=man_path,
                external_transport=False,
            )
            self.assertIn("SENTINEL_GOLD_EXEMPLAR_PHRASE_XYZ", grader_spec["tasks"][0]["exemplar"]["text"])
            self.assertEqual(grader_spec["judge_model_default"], tasks.HYDROGEN_MODEL)
            self.assertTrue(grader_spec["tasks"][0]["packet"][0]["excerpts"])

            # Forged snapshot hash or forged exemplar text/digest must be rejected against the pinned manifest!
            with self.assertRaisesRegex(ValueError, "disagrees with manifest pin"):
                tasks.to_e2e_grader_spec(
                    c_with_ex,
                    corpus_snapshot_sha256="0" * 64,
                    manifest_path=man_path,
                    external_transport=False,
                )
            forged_text = "Forged exemplar text."
            forged_task = tasks.Task(
                id=c_with_ex.tasks[0].id,
                question=c_with_ex.tasks[0].question,
                evidence=c_with_ex.tasks[0].evidence,
                rubric=c_with_ex.tasks[0].rubric,
                gold={
                    **c_with_ex.tasks[0].gold,
                    "text": forged_text,
                    "sha256": tasks._sha256_bytes(forged_text.encode("utf-8")),
                },
                external_judge_ok=c_with_ex.tasks[0].external_judge_ok,
                tags=c_with_ex.tasks[0].tags,
            )
            forged_corpus = tasks.Corpus(c_with_ex.id, c_with_ex.documents, [forged_task])
            with self.assertRaisesRegex(ValueError, "disagrees with pinned manifest"):
                tasks.to_e2e_grader_spec(
                    forged_corpus,
                    corpus_snapshot_sha256=m_cold["corpora"]["gemini-cli"]["snapshot_sha256"],
                    manifest_path=man_path,
                    external_transport=False,
                )

            # Verify external transport refusal for non-external corpora.
            with self.assertRaises(PermissionError):
                tasks.to_e2e_agent_spec(c_with_ex, external_transport=True)
            with self.assertRaises(PermissionError):
                tasks.to_e2e_grader_spec(
                    c_with_ex,
                    corpus_snapshot_sha256=m_cold["corpora"]["gemini-cli"]["snapshot_sha256"],
                    manifest_path=man_path,
                    external_transport=True,
                )
            with self.assertRaises(PermissionError):
                tasks.to_e2e_agent_spec(c_staged, external_transport=True)

            # Poisoning an _ocr_cache JSON (even with recomputed pages_sha256!) must NOT be trusted on live load or restage!
            cache_files = sorted(ocr_cache.glob("*.json"))
            self.assertGreaterEqual(len(cache_files), 2)
            for cf in cache_files:
                cobj = json.loads(cf.read_text(encoding="utf-8"))
                poisoned_pages = {k: "POISONED_OCR_TEXT_999" for k in cobj["pages"]}
                cobj["pages"] = poisoned_pages
                cobj["pages_sha256"] = tasks.digest(poisoned_pages)
                cf.write_text(json.dumps(cobj), encoding="utf-8")
            c_live_after_poison = tasks.load_corpus(
                "animations",
                source_mode="live",
                projects_root=projects,
                animations_root=anim_root,
                stage_root=stage_root,
                manifest_path=man_path,
                pins_dir=pins_dir,
                verify_hashes=True,
            )
            self.assertNotIn("POISONED_OCR_TEXT_999", c_live_after_poison.documents["02-scanned-slide.pdf"].text)
            self.assertIn("771", c_live_after_poison.documents["02-scanned-slide.pdf"].text)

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
        had_judge = "judge" in sys.modules
        if e2e_dir not in sys.path:
            sys.path.insert(0, e2e_dir)
            added = True
        try:
            e2e_grade = _load_module_from_path("test_e2e_grade_contract", E2E_GRADE_PATH)
        finally:
            if added:
                sys.path.remove(e2e_dir)
            sys.modules.pop("test_e2e_grade_contract", None)
            if not had_judge:
                sys.modules.pop("judge", None)

        ex_text = "Reasonable expert exemplar text."
        ex_sha = tasks._sha256_bytes(ex_text.encode("utf-8"))
        exemplar = {
            "mode": "exemplar_only",
            "non_prescriptive": True,
            "task_id": "gemini-cli/q5",
            "corpus_snapshot_sha256": "snap123",
            "section": 5,
            "sha256": ex_sha,
            "text": ex_text,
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
            external_judge_ok=False,
            external_transport=False,
        )
        # Allowlisted claim case for e2e_grade.score_claims NEVER includes exemplar text.
        claim_case = rubrics.to_e2e_claim_case(payload, external_transport=False)
        self.assertEqual(set(claim_case), {"key", "question", "answer", "citations", "packet"})
        self.assertNotIn("exemplar", claim_case)
        self.assertEqual(e2e_grade.prepare_item(claim_case), ["tools_memory.md"])
        self.assertEqual(payload["grading_mode"], "reference_free")
        self.assertEqual(payload["exemplar"]["mode"], "exemplar_only")

        # Execute e2e_grade.score_claims with a stubbed claude transport!
        orig_claude = e2e_grade.claude
        seen_prompts: list[str] = []

        def _stub_claude(model, prompt, receipt, *, max_cost=0.15, schema=None):
            seen_prompts.append(prompt)
            return {
                "key": "cand-01",
                "claims": [{"claim": "Memory loads GEMINI.md files", "status": "entailed"}],
                "needs": [{"need": "tools_memory.md", "status": "answered"}],
                "false_closure": False,
                "reason": "Grounded in reopened citation.",
            }

        e2e_grade.claude = _stub_claude
        try:
            with tempfile.TemporaryDirectory() as tmp_r:
                scored = rubrics.score_claims_guarded(
                    payload,
                    "stub-model",
                    Path(tmp_r) / "receipt.json",
                    score_fn=e2e_grade.score_claims,
                    external_transport=False,
                )
            self.assertEqual(scored["grounded"], 10)
            self.assertTrue(scored["complete"])
            self.assertEqual(
                set(scored["dimension_scores"]),
                {d["name"] for d in rubrics.SCORING_DIMENSIONS},
            )
            self.assertEqual(len(seen_prompts), 1)
            self.assertNotIn(ex_text, seen_prompts[0])
            # External transport must be refused right at score_claims_guarded boundary!
            with self.assertRaises(PermissionError):
                rubrics.score_claims_guarded(
                    payload,
                    "stub-model",
                    Path(tmp_r) / "blocked.json",
                    score_fn=e2e_grade.score_claims,
                    external_transport=True,
                )
        finally:
            e2e_grade.claude = orig_claude

        # Enforce abstention & false-closure invariants on claim adjudication!
        fc_verdict = rubrics.enforce_claim_adjudication(
            {
                "key": "cand-01",
                "claims": [{"claim": "C1", "status": "entailed"}],
                "needs": [{"need": "tools_memory.md", "status": "answered"}],
                "false_closure": True,
                "reason": "Asserted certainty despite missing evidence.",
            },
            claim_case,
        )
        self.assertFalse(fc_verdict["complete"])
        self.assertLessEqual(fc_verdict["grounded"], 4.0)
        self.assertTrue(fc_verdict["false_closure_capped"])

        bad_abst_verdict = rubrics.enforce_claim_adjudication(
            {
                "key": "cand-01",
                "claims": [],
                "needs": [{"need": "tools_memory.md", "status": "warranted-abstention"}],
                "false_closure": False,
                "reason": "Abstained even though need was resolvable.",
            },
            claim_case,
        )
        self.assertFalse(bad_abst_verdict["complete"])
        self.assertEqual(bad_abst_verdict["grounded"], 0.0)
        self.assertEqual(bad_abst_verdict["invalid_abstention_needs"], ["tools_memory.md"])

        # Antigravity Hydrogen blind grading item & grade cap validation (never includes exemplar text!).
        h_item = rubrics.to_hydrogen_item(payload, external_transport=False)
        self.assertEqual(set(h_item), {"key", "question", "answer", "citations", "source_evidence", "rubric"})
        self.assertNotIn("exemplar", h_item)
        self.assertNotIn(ex_text, json.dumps(h_item))
        with self.assertRaises(PermissionError):
            rubrics.to_hydrogen_item(payload, external_transport=True)

        h_ok = rubrics.validate_hydrogen_grade(
            {"key": "cand-01", "grounded": 9, "correctness": 9, "usefulness": 8, "complete": True, "reason": "Grounded."},
            h_item,
        )
        self.assertEqual(h_ok["judge_model"], rubrics.HYDROGEN_MODEL)
        self.assertTrue(h_ok["complete"])

        h_no_cit_item = {**h_item, "citations": []}
        h_capped = rubrics.validate_hydrogen_grade(
            {"key": "cand-01", "grounded": 8, "correctness": 8, "usefulness": 8, "complete": True, "reason": "Uncited."},
            h_no_cit_item,
        )
        self.assertEqual(h_capped["grounded"], 3)
        self.assertFalse(h_capped["complete"])
        self.assertTrue(h_capped["no_citation_capped"])

        # Mixed packet (1 unresolved + 1 resolvable) must STILL enforce no-citation grounding cap <= 3!
        h_mixed_item = {
            **h_no_cit_item,
            "source_evidence": [
                {"need": "tools_memory.md", "mode": "all", "document_ids": ["tools_memory.md"]},
                {"need": "missing.md", "unresolved": "missing.md", "mode": "all", "document_ids": []},
            ],
        }
        h_mixed_capped = rubrics.validate_hydrogen_grade(
            {"key": "cand-01", "grounded": 8, "correctness": 8, "usefulness": 8, "complete": True, "reason": "Mixed."},
            h_mixed_item,
        )
        self.assertEqual(h_mixed_capped["grounded"], 3)
        self.assertFalse(h_mixed_capped["complete"])

        # grade_hydrogen_guarded enforces source policy (never trusts caller-escalated external_judge_ok=True!)
        with self.assertRaisesRegex(ValueError, "disagrees with canonical source policy"):
            rubrics.build_judge_payload(
                key="cand-escalate",
                task_id="animations/q1",
                corpus_snapshot_sha256="snap123",
                question="Q",
                answer="A",
                citations=[],
                packet=[{"need": "doc.pdf"}],
                rubric=sec_rubric,
                external_judge_ok=True,
                external_transport=True,
            )
        with tempfile.TemporaryDirectory() as htmp:
            hdir = Path(htmp)
            with self.assertRaises(PermissionError):
                rubrics.grade_hydrogen_guarded(
                    [payload],
                    hdir,
                    assess_fn=lambda items, d: [],
                    external_transport=True,
                )
            # Stray exemplar/secret fields nested in citations are stripped; KEY_MATERIAL is rejected.
            dd_payload = rubrics.build_judge_payload(
                key="dd-01",
                task_id="datadog/qddog-q001",
                corpus_snapshot_sha256="snap123",
                question="Q",
                answer="A" * 15_000,
                citations=[{"ref": "E01", "source": "doc.pdf", "text": "snippet", "exemplar": "LEAKED"}],
                packet=[{"need": "FY2025 Form 10-K", "mode": "all", "document_ids": ["sec/10-K/x.pdf"]}],
                rubric=sec_rubric,
                external_judge_ok=True,
                external_transport=True,
            )
            dd_case = rubrics.to_e2e_claim_case(dd_payload, external_transport=True)
            self.assertNotIn("exemplar", dd_case["citations"][0])
            with self.assertRaisesRegex(ValueError, "secret or private key material"):
                rubrics.build_judge_payload(
                    key="dd-secret",
                    task_id="datadog/qddog-q001",
                    corpus_snapshot_sha256="snap123",
                    question="Q",
                    answer="Leaked sk-ant-api03-1234567890abcdef",
                    citations=[],
                    packet=[{"need": "FY2025 Form 10-K", "mode": "all", "document_ids": ["sec/10-K/x.pdf"]}],
                    rubric=sec_rubric,
                    external_judge_ok=True,
                    external_transport=True,
                )
            dd_payload2 = rubrics.build_judge_payload(
                key="dd-02",
                task_id="datadog/qddog-q001",
                corpus_snapshot_sha256="snap123",
                question="Q",
                answer="B" * 15_000,
                citations=[],
                packet=[{"need": "FY2025 Form 10-K", "mode": "all", "document_ids": ["sec/10-K/x.pdf"]}],
                rubric=sec_rubric,
                external_judge_ok=True,
                external_transport=True,
            )
            seen_batches: list[list[dict]] = []

            def _stub_h(items, d):
                seen_batches.append(items)
                return [
                    {"key": it["key"], "grounded": 9, "correctness": 9, "usefulness": 9, "complete": True, "reason": "OK"}
                    for it in items
                ]

            graded_h = rubrics.grade_hydrogen_guarded(
                [dd_payload, dd_payload2],
                hdir,
                assess_fn=_stub_h,
                external_transport=True,
            )
            # Two 15,000-char ASCII answers together exceed 54,000 UTF-16 bytes -> MUST split into 2 batches!
            self.assertEqual(len(seen_batches), 2)
            self.assertEqual([len(b) for b in seen_batches], [1, 1])
            self.assertEqual(len(graded_h), 2)
            by_k = {r["key"]: r for r in graded_h}
            self.assertEqual(by_k["dd-01"]["judge_model"], rubrics.HYDROGEN_MODEL)
            self.assertEqual(by_k["dd-01"]["grounded"], 9)
            self.assertEqual(by_k["dd-02"]["grounded"], 3)
            self.assertFalse(by_k["dd-02"]["complete"])
            self.assertTrue(by_k["dd-02"]["no_citation_capped"])
            self.assertTrue((hdir / "validated_grades.json").is_file())
        self.assertIsNone(scored["dimension_scores"]["expert_reasoning_and_usefulness"])

        # Enforce external transport policy on build_judge_payload and to_e2e_claim_case.
        with self.assertRaises(PermissionError):
            rubrics.build_judge_payload(
                key="cand-ext",
                task_id="gemini-cli/q5",
                corpus_snapshot_sha256="snap123",
                question="Q",
                answer="A",
                citations=[],
                packet=[{"need": "doc.md"}],
                rubric=sec_rubric,
                external_judge_ok=False,
                external_transport=True,
            )
        with self.assertRaises(PermissionError):
            rubrics.to_e2e_claim_case(payload, external_transport=True)

        # Reject forged exemplar text digest.
        tampered_ex = {**exemplar, "text": "Tampered exemplar text."}
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            rubrics.build_judge_payload(
                key="cand-tamper",
                task_id="gemini-cli/q5",
                corpus_snapshot_sha256="snap123",
                question="Q",
                answer="A",
                citations=[],
                packet=[{"need": "doc.md"}],
                rubric=sec_rubric,
                exemplar=tampered_ex,
            )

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

    def test_unicode_jsonl_framing_metadata_key_material_live_tamper_and_publish_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            projects, anim_root = _build_synthetic_projects(tmp_path)
            stage_root = tmp_path / "stage_out"
            man_path = tmp_path / "git_sim" / "manifest.json"
            pins_dir = tmp_path / "git_sim" / "pins"

            # Add U+2028 / U+2029 inside README.md to verify JSONL LF-only framing parity!
            repo_snap = projects / "ant-irys/results/ad_hoc_repo_eval/tasks/gemini-cli-agent-tooling/source_documents"
            smoke_snap_q1 = projects / "ant-irys/results/smoke_v3/ad_hoc/tasks/gemini-cli/q1/source_documents"
            smoke_snap_q2 = projects / "ant-irys/results/smoke_v3/ad_hoc/tasks/gemini-cli/q2/source_documents"
            uni_text = "# Synthetic Gemini CLI\nLine A\u2028Line B\u2029max_turns=8.\n"
            for folder in (repo_snap, smoke_snap_q1, smoke_snap_q2):
                (folder / "README.md").write_bytes(uni_text.encode("utf-8"))

            # Add a file with KEY_MATERIAL in its filename (metadata screening!).
            key_fname = ("AK" + "IA" + "23456789ABCDEFGH") + "-note.txt"
            for folder in (repo_snap, smoke_snap_q1, smoke_snap_q2):
                (folder / key_fname).write_bytes(b"benign body\n")

            # Stage gemini-cli WITHOUT animations configured (verifies per-source resolution!).
            shutil.rmtree(projects / "ant-irys/results/smoke_v3/ad_hoc/tasks/animations")
            m1 = tasks.stage_all(
                projects_root=projects,
                stage_root=stage_root,
                manifest_path=man_path,
                pins_dir=pins_dir,
                workers=1,
                sources=["gemini-cli"],
            )
            c_staged = tasks.load_corpus(
                "gemini-cli",
                source_mode="staged",
                projects_root=projects,
                stage_root=stage_root,
                manifest_path=man_path,
                pins_dir=pins_dir,
                verify_hashes=True,
            )
            c_live = tasks.load_corpus(
                "gemini-cli",
                source_mode="live",
                projects_root=projects,
                stage_root=stage_root,
                manifest_path=man_path,
                pins_dir=pins_dir,
                verify_hashes=True,
            )
            self.assertEqual(c_staged.documents["README.md"].text, uni_text)
            self.assertEqual(c_live.documents["README.md"].text, uni_text)
            self.assertNotIn(key_fname, c_staged.documents)
            self.assertEqual(m1["corpora"]["gemini-cli"]["excluded_files_summary"]["by_reason"].get("excluded_key_material"), 1)

            # Live tamper detection targets README.md explicitly without needing animations!
            (repo_snap / "README.md").write_bytes((uni_text + "tamper\n").encode("utf-8"))
            with self.assertRaisesRegex(ValueError, r"README\.md.*SHA-256 mismatch|SHA-256 mismatch.*README\.md"):
                tasks.load_corpus(
                    "gemini-cli",
                    source_mode="live",
                    projects_root=projects,
                    stage_root=stage_root,
                    manifest_path=man_path,
                    pins_dir=pins_dir,
                    verify_hashes=True,
                )
            (repo_snap / "README.md").write_bytes(uni_text.encode("utf-8"))

            # Inject failure AFTER child writes and BEFORE manifest.json replacement;
            # prior manifest and its content-addressed generation must remain intact and loadable!
            orig_write = tasks._atomic_write_bytes
            before_manifest_bytes = man_path.read_bytes()

            def _fail_on_manifest(path, data, **kwargs):
                if Path(path).name == "manifest.json":
                    raise RuntimeError("injected crash before manifest commit")
                return orig_write(path, data, **kwargs)

            for folder in (repo_snap, smoke_snap_q1, smoke_snap_q2):
                (folder / "README.md").write_bytes((uni_text + "v2\n").encode("utf-8"))
            tasks._atomic_write_bytes = _fail_on_manifest
            try:
                with self.assertRaisesRegex(RuntimeError, "injected crash"):
                    tasks.stage_all(
                        projects_root=projects,
                        stage_root=stage_root,
                        manifest_path=man_path,
                        pins_dir=pins_dir,
                        workers=1,
                        sources=["gemini-cli"],
                    )
            finally:
                tasks._atomic_write_bytes = orig_write

            self.assertEqual(man_path.read_bytes(), before_manifest_bytes)
            # Old staged generation was NOT overwritten by v2's content-addressed write!
            c_old = tasks.load_corpus(
                "gemini-cli",
                source_mode="staged",
                projects_root=projects,
                stage_root=stage_root,
                manifest_path=man_path,
                pins_dir=pins_dir,
                verify_hashes=True,
            )
            self.assertEqual(c_old.documents["README.md"].text, uni_text)

    def test_filing_resolver_aliases_and_form_amendments(self) -> None:
        # Datadog SCHEDULE 13G/A alias must resolve identically to SC 13G/A.
        dd_meta = {
            "sec/SC_13G_A/2024-01-29_0001086364-24-005124.pdf": {"form": "SCHEDULE 13G/A", "accession": "0001086364-24-005124"},
            "sec/SC_13G_A/2024-02-13_0001104659-24-020733.pdf": {"form": "SCHEDULE 13G/A", "accession": "0001104659-24-020733"},
            "sec/SC_13G_A/2024-02-14_0001193125-24-036262.pdf": {"form": "SC 13G/A", "accession": "0001193125-24-036262"},
            "sec/SC_13G_A/2024-02-14_0001193125-24-036563.pdf": {"form": "SCHEDULE 13G/A", "accession": "0001193125-24-036563"},
        }
        dd_ev = tasks.resolve_datadog_evidence("2024 SC 13G/A filings", set(dd_meta), dd_meta)
        self.assertEqual(len(dd_ev), 4)

        # ServiceNow 10-K/A must NOT match a plain 10-K filing on the same date, and explicit PDF match must be exact basename.
        sn_meta = {
            "sec/10-K/2025-01-30_0001.pdf": {"form": "10-K", "filingDate": "2025-01-30", "primaryDoc": "now-20241231.htm"},
            "sec/10-K_A/2025-01-30_0002.pdf": {"form": "10-K/A", "filingDate": "2025-01-30", "primaryDoc": "now-20241231a.htm"},
            "ir/documents/doc_a.pdf": {},
            "ir/documents/prefix_doc_a.pdf": {},
        }
        ev_10ka = tasks.resolve_servicenow_evidence("FY2024 Form 10-K/A filed 2025-01-30", set(sn_meta), sn_meta)
        self.assertEqual(ev_10ka[0].ids, ("sec/10-K_A/2025-01-30_0002.pdf",))
        ev_ir = tasks.resolve_servicenow_evidence("Presentation (doc_a.pdf)", set(sn_meta), sn_meta)
        self.assertEqual(ev_ir[0].ids, ("ir/documents/doc_a.pdf",))

    def test_enable_ocr_false_preserves_hybrid_native_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            projects, anim_root = _build_synthetic_projects(tmp_path)
            # Only require the normal + thin-cover PDF (keep native cover text when OCR disabled)
            qbank = projects / "ant-irys/results/ad_hoc_repo_eval/questions.json"
            qobj = json.loads(qbank.read_text(encoding="utf-8"))
            qobj[0]["requires_documents"] = ["01-normal-article.pdf", "03-thin-cover-scan.pdf"]
            qbank.write_text(json.dumps(qobj), encoding="utf-8")
            tj = projects / "ant-irys/results/smoke_v3/ad_hoc/tasks/animations/q1/task.json"
            tobj = json.loads(tj.read_text(encoding="utf-8"))
            tobj["metadata"]["requires_documents"] = ["01-normal-article.pdf", "03-thin-cover-scan.pdf"]
            tj.write_text(json.dumps(tobj), encoding="utf-8")

            stage_root = tmp_path / "stage_no_ocr"
            man_path = tmp_path / "git_sim" / "manifest.json"
            m = tasks.stage_all(
                projects_root=projects,
                animations_root=anim_root,
                stage_root=stage_root,
                manifest_path=man_path,
                workers=1,
                sources=["animations"],
                enable_ocr=False,
            )
            self.assertEqual(m["corpora"]["animations"]["doc_count"], 2)
            self.assertEqual(m["corpora"]["animations"]["ocr_doc_count"], 0)
            c = tasks.load_corpus(
                "animations",
                projects_root=projects,
                animations_root=anim_root,
                stage_root=stage_root,
                manifest_path=man_path,
                verify_hashes=True,
            )
            c_live = tasks.load_corpus(
                "animations",
                source_mode="live",
                projects_root=projects,
                animations_root=anim_root,
                stage_root=stage_root,
                manifest_path=man_path,
                verify_hashes=True,
            )
            self.assertIn("Thin Cover Page", c.documents["03-thin-cover-scan.pdf"].text)
            self.assertEqual(
                c.documents["03-thin-cover-scan.pdf"].text,
                c_live.documents["03-thin-cover-scan.pdf"].text,
            )

    def test_short_mixed_and_watermarked_pdf_ocr_retains_native_text(self) -> None:
        import fitz

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pdf_path = tmp_path / "watermarked_mixed.pdf"
            # Page 1: normal native text. Page 2: scanned raster image WITH a tiny native watermark ("Page 2").
            doc = fitz.open()
            p1 = doc.new_page(width=612, height=300)
            p1.insert_text((48, 120), "Native Page One Content Alpha 101.", fontsize=18)

            tmp_img = fitz.open()
            tp = tmp_img.new_page(width=612, height=300)
            tp.insert_text((48, 120), "SCANNED WATERMARKED VALUE 559", fontsize=22)
            png_bytes = tp.get_pixmap(dpi=150).tobytes("png")
            tmp_img.close()

            p2 = doc.new_page(width=612, height=300)
            p2.insert_image(p2.rect, stream=png_bytes)
            p2.insert_text((48, 280), "Page 2", fontsize=10)
            doc.save(pdf_path)
            doc.close()

            raw = pdf_path.read_bytes()
            row = tasks._extract_from_verified_bytes(
                doc_id="watermarked_mixed.pdf",
                rel_source="watermarked_mixed.pdf",
                title="watermarked mixed",
                extra_meta={},
                raw_bytes=raw,
                raw_sha=tasks._sha256_bytes(raw),
                suffix=".pdf",
            )
            self.assertEqual(row["status"], "needs_ocr")
            self.assertEqual(row["ocr_pages"], [1])
            done = tasks._finalize_ocr_row(row, ocr_cache_dir=None, workers=1, dpi=tasks.OCR_DPI)
            self.assertEqual(done["status"], "admitted")
            self.assertIn("Native Page One Content", done["text"])
            self.assertIn("Page 2", done["text"])
            self.assertIn("559", done["text"])

    def test_fresh_process_schema_identity_and_security_edge_cases(self) -> None:
        # Verify class identity with `is` across bare AND qualified import orders in fresh subprocesses.
        code_a = (
            f"import sys; sys.path.insert(0, {str(ATLAS_ROOT / 'bench')!r}); "
            f"import schema as S; sys.path.insert(0, {str(HERE)!r}); import tasks as T; "
            "assert T.Corpus is S.Corpus and T.Task is S.Task and T.Document is S.Document"
        )
        code_b = (
            f"import sys; sys.path.insert(0, {str(HERE)!r}); import tasks as T; "
            f"sys.path.insert(0, {str(ATLAS_ROOT / 'bench')!r}); import schema as S; "
            "assert T.Corpus is S.Corpus and T.Task is S.Task and T.Document is S.Document"
        )
        code_c = (
            f"import sys; sys.path.insert(0, {str(ATLAS_ROOT)!r}); "
            f"import bench.schema as S; sys.path.insert(0, {str(HERE)!r}); import tasks as T; "
            "assert T.Corpus is S.Corpus and T.Task is S.Task and T.Document is S.Document"
        )
        code_d = (
            f"import sys; sys.path.insert(0, {str(HERE)!r}); import tasks as T; "
            f"sys.path.insert(0, {str(ATLAS_ROOT)!r}); import bench.schema as S; "
            "assert T.Corpus is S.Corpus and T.Task is S.Task and T.Document is S.Document"
        )
        for script in (code_a, code_b, code_c, code_d):
            cp = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True)
            self.assertEqual(cp.returncode, 0, cp.stderr)

        # Reject parent-traversal '..' before abspath collapsing.
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            with self.assertRaisesRegex(ValueError, "parent-traversal"):
                tasks._assert_no_links_in_ancestors(tpath / "sub" / ".." / "other")

            # Reject concurrent manifest commit lock.
            with tasks._ManifestCommitLock(tpath):
                with self.assertRaisesRegex(RuntimeError, "Concurrent manifest publication lock"):
                    with tasks._ManifestCommitLock(tpath):
                        pass

            # Reject cross-source task_json_relpath spoofing!
            projects, anim_root = _build_synthetic_projects(tpath)
            stage_root = tpath / "stage_out"
            man_path = tpath / "git_sim" / "manifest.json"
            pins_dir = tpath / "git_sim" / "pins"
            tasks.stage_all(
                projects_root=projects,
                animations_root=anim_root,
                stage_root=stage_root,
                manifest_path=man_path,
                pins_dir=pins_dir,
                workers=1,
                sources=["gemini-cli", "animations"],
            )
            tampered_man = json.loads(man_path.read_text(encoding="utf-8"))
            gc_task = next(t for t in tampered_man["tasks"] if t["id"] == "gemini-cli/q1")
            gc_task["task_json_relpath"] = "animations/q1/task.json"
            bad_man_path = tpath / "git_sim" / "bad_manifest.json"
            bad_man_path.write_text(json.dumps(tampered_man), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "task_json_relpath"):
                tasks.load_corpus(
                    "gemini-cli",
                    projects_root=projects,
                    animations_root=anim_root,
                    stage_root=stage_root,
                    manifest_path=bad_man_path,
                    pins_dir=pins_dir,
                    verify_hashes=False,
                )

            # build_independent_packet supports reopened excerpts + explicit unresolved markers
            # and marks an 'all' group unresolved if any required document is missing.
            c_gc = tasks.load_corpus(
                "gemini-cli",
                projects_root=projects,
                animations_root=anim_root,
                stage_root=stage_root,
                manifest_path=man_path,
                pins_dir=pins_dir,
            )
            pkt = tasks.build_independent_packet(c_gc, c_gc.tasks[0], unresolved_needs=("tools.txt",))
            by_need = {p["need"]: p for p in pkt}
            self.assertIn("max_turns=8", by_need["README.md"]["excerpts"][0]["excerpt"])
            self.assertNotIn("unresolved", by_need["README.md"])
            self.assertEqual(by_need["tools.txt"]["unresolved"], "tools.txt")
            self.assertEqual(by_need["tools.txt"]["excerpts"], [])

            partial_task = tasks.Task(
                id="gemini-cli/q1",
                question=c_gc.tasks[0].question,
                evidence=(tasks.Evidence("pair", ("README.md", "missing_doc.md"), "all"),),
                rubric=c_gc.tasks[0].rubric,
                external_judge_ok=False,
            )
            pkt_partial = tasks.build_independent_packet(c_gc, partial_task)
            self.assertEqual(pkt_partial[0]["unresolved"], "pair")
            self.assertEqual(pkt_partial[0]["missing_document_ids"], ["missing_doc.md"])

            # KEY_MATERIAL inside task instructions must be rejected at staging AND export!
            key_str = "AK" + "IA" + "23456789ABCDEFGH"
            qbank_p = projects / "ant-irys/results/ad_hoc_repo_eval/tasks/gemini-cli-agent-tooling/questions.json"
            qbank_orig = qbank_p.read_bytes()
            tj_p = projects / "ant-irys/results/smoke_v3/ad_hoc/tasks/gemini-cli/q1/task.json"
            tj_orig = tj_p.read_bytes()
            try:
                q_arr = json.loads(qbank_orig.decode("utf-8"))
                q_arr[0]["question"] = f"Check key {key_str}"
                qbank_p.write_text(json.dumps(q_arr), encoding="utf-8")
                t_obj = json.loads(tj_orig.decode("utf-8"))
                t_obj["instructions"] = f"Check key {key_str}"
                tj_p.write_text(json.dumps(t_obj), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "KEY_MATERIAL"):
                    tasks.stage_all(
                        projects_root=projects,
                        animations_root=anim_root,
                        stage_root=stage_root,
                        manifest_path=man_path,
                        pins_dir=pins_dir,
                        workers=1,
                        sources=["gemini-cli"],
                    )
            finally:
                qbank_p.write_bytes(qbank_orig)
                tj_p.write_bytes(tj_orig)

            # Non-hex staged_generation must be rejected!
            bad_gen_man = json.loads(man_path.read_text(encoding="utf-8"))
            bad_gen_man["corpora"]["gemini-cli"]["staged_generation"] = "a" * 31 + "/" + "b" * 32
            bad_gen_man["corpora"]["gemini-cli"]["staged_relpath"] = (
                "gemini-cli/" + bad_gen_man["corpora"]["gemini-cli"]["staged_generation"]
            )
            with self.assertRaisesRegex(ValueError, "staged_generation"):
                tasks._validate_manifest_structure(bad_gen_man)


class TestLiveIrysStage2TaskSet(unittest.TestCase):
    """Integration tests over all 6 staged Stage-2 corpora and 126 admitted tasks."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = tasks.load_manifest()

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

        # q21 must cover all 13 quarters Q1 FY2023 .. Q1 FY2026 (26 IR release/presentation groups) + 10 10-Qs,
        # AND its compacted Hydrogen blind item must stay safely under Windows CreateProcess 58,000-byte limit!
        q21 = next(t for t in snow.tasks if t.id == "servicenow/q21")
        q21_er_groups = [g for g in q21.evidence if "earnings releases and investor presentations" in g.label]
        q21_10q_groups = [g for g in q21.evidence if "Form 10-Q filings" in g.label]
        self.assertEqual(len(q21_er_groups), 26)
        self.assertEqual(len(q21_10q_groups), 10)
        q21_pkt = tasks.build_independent_packet(snow, q21)
        q21_payload = tasks.build_judge_payload(
            key="sn-q21",
            task_id=q21.id,
            corpus_snapshot_sha256=self.manifest["corpora"]["servicenow"]["snapshot_sha256"],
            question=q21.question,
            answer="Sample answer [E01].",
            citations=[{"ref": "E01", "source": q21.evidence[0].ids[0], "text": "snippet"}],
            packet=q21_pkt,
            rubric=q21.rubric,
            external_judge_ok=True,
            external_transport=True,
        )
        q21_h_item = tasks.to_hydrogen_item(q21_payload, external_transport=True)
        q21_u16_len = len(json.dumps(q21_h_item, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-16-le"))
        self.assertLess(q21_u16_len, 50_000)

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
        expected_pins = {
            f"{src}.json" for src in tasks.SOURCES if tasks.SOURCE_CONFIGS[src].publish_file_list_in_git
        }
        actual_pins = {p.name for p in (HERE / "pins").iterdir()}
        self.assertEqual(actual_pins, expected_pins)
        git_blobs = [tasks._read_verified_bytes(Path("manifest.json"), root=HERE)[0].decode("utf-8")]
        for pin_name in sorted(expected_pins):
            git_blobs.append(tasks._read_verified_bytes(Path(pin_name), root=HERE / "pins")[0].decode("utf-8"))
        combined = "\n".join(git_blobs)
        # No Office temp lock names or forbidden file paths may appear in git artifacts.
        self.assertNotIn("~$", combined)
        self.assertNotRegex(combined, r"(?i)[A-Za-z0-9_/-]*(?:holdout|sealed)[A-Za-z0-9_.-]*\.(?:py|txt|pdf|md|json)")
        for ex in self.manifest["excluded_tasks"]:
            self.assertNotIn("required_forbidden_files", ex)
        for cmeta in self.manifest["corpora"].values():
            summary = cmeta["excluded_files_summary"]
            self.assertEqual(set(summary), {"total", "by_reason"})
            self.assertIsInstance(summary["total"], int)
            self.assertTrue(all(isinstance(v, int) for v in summary["by_reason"].values()))
        for pin_name in sorted(expected_pins):
            pobj, _ = tasks._read_verified_json(Path(pin_name), root=HERE / "pins")
            for fentry in pobj["files"]:
                self.assertTrue(tasks.allowed(Path(fentry["id"])), fentry["id"])
                self.assertTrue(tasks.allowed(Path(fentry["relpath"])), fentry["relpath"])
        # Dynamically load every private animations filename, SHA-256, and task text from private storage
        # outside git and assert ZERO of them leak into git-tracked manifest.json or pins/*.json.
        manifest_text = git_blobs[0]
        public_pin_basenames: set[str] = set()
        for pin_name in sorted(expected_pins):
            pobj, _ = tasks._read_verified_json(Path(pin_name), root=HERE / "pins")
            for fentry in pobj["files"]:
                public_pin_basenames.add(Path(fentry["id"]).name)
                public_pin_basenames.add(Path(fentry["relpath"]).name)
        anim_meta = self.manifest["corpora"]["animations"]
        anim_fman = tasks._load_file_manifest(
            "animations",
            anim_meta,
            verify_hashes=True,
            verify_both_copies=False,
        )
        self.assertGreater(len(anim_fman["files"]), 400)
        for fentry in anim_fman["files"]:
            self.assertNotIn(fentry["id"], manifest_text, "Private animations filename leaked in manifest.json")
            self.assertNotIn(fentry["id"], public_pin_basenames, "Private animations filename leaked in public pin")
            self.assertNotIn(fentry["sha256"], combined, "Private animations file SHA-256 leaked in git artifacts")
        anim_corpus = tasks.load_corpus("animations", source_mode="staged", verify_hashes=True)
        for atask in anim_corpus.tasks:
            self.assertNotIn(atask.question[:48], combined, f"Private animations question leaked: {atask.id}")
        for tentry in self.manifest["tasks"]:
            if tentry["source"] == "animations":
                self.assertIsNone(tentry["cross_domain_angle"])
                self.assertNotIn("evidence", tentry)
                self.assertFalse(tentry["external_judge_ok"])
        self.assertFalse(anim_meta["external_judge_ok"])
        self.assertFalse(anim_meta["publish_file_list_in_git"])
        self.assertIsNone(anim_meta["git_pin_relpath"])

    def test_tamper_detection_with_exact_errors(self) -> None:
        cmeta = self.manifest["corpora"]["gemini-cli"]
        src_stage = tasks.DEFAULT_STAGE_ROOT / cmeta["staged_relpath"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            dst_stage = tmp_root / "stage" / cmeta["staged_relpath"]
            dst_stage.mkdir(parents=True, exist_ok=True)
            for fname in ("documents.jsonl", "file_manifest.json"):
                raw, _ = tasks._read_verified_bytes(Path(fname), root=src_stage)
                (dst_stage / fname).write_bytes(raw)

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
            pin_raw, _ = tasks._read_verified_bytes(Path("gemini-cli.json"), root=HERE / "pins")
            pin_copy.write_bytes(pin_raw + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                tasks.load_corpus(
                    "gemini-cli",
                    source_mode="staged",
                    pins_dir=bad_pins,
                    verify_hashes=True,
                )

            # 3. Tamper manifest external_judge_ok for animations -> exact policy mismatch
            bad_manifest = tmp_root / "manifest.json"
            m_raw, _ = tasks._read_verified_bytes(Path("manifest.json"), root=HERE)
            m_copy = json.loads(m_raw.decode("utf-8"))
            m_copy["corpora"]["animations"]["external_judge_ok"] = True
            bad_manifest.write_text(json.dumps(m_copy), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disagrees with policy"):
                tasks.load_corpus("animations", manifest_path=bad_manifest, verify_hashes=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
