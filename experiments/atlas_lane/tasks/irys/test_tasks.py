"""Unit and integration tests for the E2E Stage-2 ant-irys task set."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE.parents[1] / "bench"
for p in (str(HERE), str(BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import schema  # type: ignore[import-not-found]
import tasks


class TestIrysStage2TaskSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = tasks.load_manifest()

    def test_schema_identity(self) -> None:
        self.assertIs(tasks.Corpus, schema.Corpus)
        self.assertIs(tasks.Document, schema.Document)
        self.assertIs(tasks.Evidence, schema.Evidence)
        self.assertIs(tasks.Task, schema.Task)
        self.assertIs(tasks.Unit, schema.Unit)

    def test_manifest_counts_and_exclusions(self) -> None:
        counts = self.manifest["counts"]
        self.assertEqual(counts["corpora"], 6)
        self.assertEqual(counts["admitted_tasks"], 126)
        self.assertEqual(counts["excluded_tasks"], 3)
        self.assertEqual(counts["smoke_manifest_admitted"], 29)
        self.assertEqual(counts["balanced30_admitted"], 30)

        excluded_ids = {row["id"] for row in self.manifest["excluded_tasks"]}
        self.assertEqual(excluded_ids, {"latent-space/q7", "latent-space/q17", "latent-space/q24"})
        admitted_ids = {row["id"] for row in self.manifest["tasks"]}
        self.assertTrue(admitted_ids.isdisjoint(excluded_ids))

        # Balanced30 has exactly 5 admitted tasks per source.
        per_source = {}
        for row in self.manifest["tasks"]:
            if row["in_balanced30"]:
                per_source[row["source"]] = per_source.get(row["source"], 0) + 1
        self.assertEqual(per_source, {s: 5 for s in tasks.SOURCES})

    def test_verify_all_pins_live_and_staged(self) -> None:
        reports = tasks.verify_all(check_live_files=True, check_staged_cache=True)
        self.assertEqual(len(reports), 6)
        for rep in reports:
            self.assertTrue(rep["ok"])
            self.assertTrue(rep["staged_cache_verified"])
            self.assertGreater(rep["live_files_verified"], 0)
            self.assertGreater(rep["tasks_verified"], 0)

    def test_load_all_corpora_staged_and_validate(self) -> None:
        loaded = tasks.load_all(subset="all", source_mode="staged", verify_hashes=True)
        self.assertEqual(set(loaded), set(tasks.SOURCES))
        total_tasks = 0
        for src, corpus in loaded.items():
            self.assertIsInstance(corpus, schema.Corpus)
            corpus.validate()
            total_tasks += len(corpus.tasks)
            for doc_id, doc in corpus.documents.items():
                self.assertTrue(schema.allowed(Path(doc_id)), f"Forbidden doc_id: {doc_id}")
                self.assertTrue(schema.allowed(Path(doc.source)), f"Forbidden source: {doc.source}")
                self.assertFalse(Path(doc.source).name.startswith("~$"))
                self.assertIsNone(schema.KEY_MATERIAL.search(doc.text))
            for task in corpus.tasks:
                self.assertIsNone(task.exact)
                self.assertIn("REFERENCE-FREE", task.rubric)
                self.assertIn("false closure", task.rubric.lower())
                if src == "animations":
                    self.assertFalse(task.external_judge_ok)
                elif src in {"datadog", "servicenow"}:
                    self.assertTrue(task.external_judge_ok)
                if src in tasks.REPO_EVAL_FOLDERS:
                    self.assertIsInstance(task.gold, dict)
                    self.assertEqual(task.gold["mode"], "exemplar_only")
                    self.assertFalse(task.gold.get("loaded", True))
                    self.assertNotIn("text", task.gold)
                else:
                    self.assertIsNone(task.gold)
        self.assertEqual(total_tasks, 126)

    def test_subsets_and_filters(self) -> None:
        smoke_all = tasks.load_all(subset="smoke_manifest", verify_hashes=False)
        self.assertEqual(sum(len(c.tasks) for c in smoke_all.values()), 29)
        bal30 = tasks.load_all(subset="balanced30", verify_hashes=False)
        self.assertEqual(sum(len(c.tasks) for c in bal30.values()), 30)
        for src, c in bal30.items():
            self.assertEqual(len(c.tasks), 5, src)

        # Excluded holdout task must raise KeyError.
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

    def test_exemplar_loading_and_judge_payload(self) -> None:
        corpus, task = tasks.load_task("gemini-cli/q5", include_exemplars=True, verify_hashes=True)
        self.assertIsInstance(task.gold, dict)
        self.assertEqual(task.gold["mode"], "exemplar_only")
        self.assertTrue(task.gold["non_prescriptive"])
        self.assertIn("NOT AN ANSWER KEY", task.gold["usage_rule"])
        self.assertGreater(len(task.gold["text"]), 100)

        ex = tasks.load_exemplar("mapu/q2")
        self.assertIsNotNone(ex)
        self.assertEqual(ex["section"], 2)
        self.assertIsNone(tasks.load_exemplar("datadog/qddog-q001"))
        self.assertIsNone(tasks.load_exemplar("animations/q2"))

        payload = tasks.build_judge_payload(
            key="cand-01",
            question=task.question,
            answer="Sample grounded answer [E01].",
            citations=[{"ref": "E01", "source": "tools_memory.md", "text": "snippet"}],
            rubric=task.rubric,
            exemplar=ex,
            evidence_scope=[e.label for e in task.evidence],
        )
        encoded = json.dumps(payload, ensure_ascii=False)
        self.assertIn("reference_free", encoded)
        self.assertIn("exemplar_only", encoded)

    def test_privacy_no_private_animations_data_in_git(self) -> None:
        self.assertFalse((HERE / "pins" / "animations.json").exists())
        manifest_text = (HERE / "manifest.json").read_text(encoding="utf-8")
        # Ensure private animations draft filenames and prose are absent from git manifest.
        for forbidden_leak in (
            "James Wang.pdf",
            "Cost of Transformers.pdf",
            "oss business.pdf",
            "weka deepdive.pdf",
            "Why you should Don Quixote",
            "differential-evolution",
        ):
            self.assertNotIn(forbidden_leak, manifest_text)
        anim_meta = self.manifest["corpora"]["animations"]
        self.assertFalse(anim_meta["external_judge_ok"])
        self.assertFalse(anim_meta["publish_file_list_in_git"])
        self.assertIsNone(anim_meta["git_pin_relpath"])

        # Ensure holdout file never appears in latent-space pin file.
        ls_pin = (HERE / "pins" / "latent-space.json").read_text(encoding="utf-8")
        self.assertNotIn("evaluate_diffusion_selector_holdout", ls_pin)

    def test_tamper_detection_on_staged_cache_and_live_source(self) -> None:
        cmeta = self.manifest["corpora"]["gemini-cli"]
        src_stage = tasks.DEFAULT_STAGE_ROOT / cmeta["staged_relpath"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            dst_stage = tmp_root / "stage" / cmeta["staged_relpath"]
            shutil.copytree(src_stage, dst_stage)

            # Corrupt 1 byte in documents.jsonl -> must raise ValueError.
            docs_file = dst_stage / "documents.jsonl"
            data = docs_file.read_bytes()
            docs_file.write_bytes(data + b" ")
            with self.assertRaises(ValueError):
                tasks.load_corpus(
                    "gemini-cli",
                    source_mode="staged",
                    stage_root=tmp_root / "stage",
                    verify_hashes=True,
                )

            # Corrupt 1 byte in copied live source dir -> must raise ValueError.
            live_src = tasks.DEFAULT_PROJECTS_ROOT / "ant-irys/results/ad_hoc_repo_eval/tasks/gemini-cli-agent-tooling/source_documents"
            fake_projects = tmp_root / "projects"
            fake_snap = fake_projects / "ant-irys/results/ad_hoc_repo_eval/tasks/gemini-cli-agent-tooling/source_documents"
            shutil.copytree(live_src, fake_snap)
            readme = fake_snap / "README.md"
            readme.write_text(readme.read_text(encoding="utf-8") + "\ntamper\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                tasks.load_corpus(
                    "gemini-cli",
                    source_mode="live",
                    projects_root=fake_projects,
                    verify_hashes=True,
                )

    def test_units_and_e2e_adapter(self) -> None:
        corpus = tasks.load_corpus("mapu", subset="balanced30", verify_hashes=True)
        units = list(tasks.iter_units(corpus))
        self.assertGreater(len(units), 100)
        for u in units[:50]:
            doc = corpus.documents[u.document_id]
            self.assertEqual(doc.text[u.start:u.end], u.text)
        exported = tasks.to_e2e_records(corpus)
        self.assertEqual(exported["corpus_id"], "irys/mapu")
        self.assertEqual(len(exported["tasks"]), 5)
        # Ensure exemplar text is never exported into agent-facing E2E records.
        self.assertNotIn("Resume-First Start Sequence", json.dumps(exported))


if __name__ == "__main__":
    unittest.main(verbosity=2)
