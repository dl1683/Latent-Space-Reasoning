"""CPU regressions for Atlas Reader Round 5."""
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import r2_contract as c
import r3_v4_data as data
import r3_v4_jobs as jobs
import r3_v4_queue_worker as adapter
import r3_v4_run as run
import score_round2 as ev
import smoke
from test_round3 import control_pack


def test_freeze_accepts_shared_infrastructure_updates(tmp_path, monkeypatch):
    guard, owned, manifest, parent = (tmp_path / k for k in ("guard.py", "study.py", "freeze.json", "s1.json"))
    guard.write_text("pause=88", encoding="utf-8")
    owned.write_text("study = 1", encoding="utf-8")
    c.freeze(parent, ())
    for key in ("V2_ENCODE", "PROTOCOL", "WSP_RECEIPT", "S1_RECEIPT", "P10_FREEZE", "P10_SCORES"):
        monkeypatch.setattr(run, key, owned)
    for key in ("AMENDMENTS", "TRANSITIVE", "NOMIC_FILES"):
        monkeypatch.setattr(run, key, ())
    monkeypatch.setattr(run, "CODE", (owned,))
    monkeypatch.setattr(run, "INFRASTRUCTURE", (guard,))
    monkeypatch.setattr(run, "BASE_ENCODE_SHA", smoke.digest(owned))
    monkeypatch.setattr(run, "S1_FREEZE", parent)
    monkeypatch.setattr(run, "S1_FREEZE_SHA", smoke.digest(parent))
    monkeypatch.setattr(run, "PROTOCOL_FREEZE", manifest)
    run.freeze_protocol()
    digest = smoke.digest(manifest)
    guard.write_text("pause=90", encoding="utf-8")
    assert c.verify(manifest, digest)["infrastructure"][guard.name] != smoke.digest(guard)
    owned.write_text("study = 2", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        c.verify(manifest, digest)


def test_legacy_source_family_screen_checks_filler_and_all_occurrences(monkeypatch, tmp_path):
    old_title = "Same article (edition 2)"
    text = "This specific passage comes from the original fact collection in 2004."
    ids = data.legacy_sig(old_title + "\n" + text)
    p = dict(title=old_title, paragraph_text=text, idx=0)
    rows = [dict(id=f"r{i}", paragraphs=[p]) for i in (0, 1)]
    expected = {"musique_train": [ids], "dolphin_morgan": [], "dolphin_riley": []}
    worlds = [dict(name=name, docs=docs, units=[text] if docs else [], tasks=[])
              for name, docs in expected.items()]
    prior = tmp_path / "old.json"
    smoke.write_json(prior, dict(worlds=worlds))
    monkeypatch.setattr(data.r2, "OLD", prior)
    monkeypatch.setattr(data, "PRIOR", ())
    monkeypatch.setattr(data, "json_lines", lambda path: iter(rows))
    monkeypatch.setattr(data, "dolphin", lambda *_: iter([SimpleNamespace(documents={})]))
    rebound = list(data.legacy_sources(worlds))
    assert [s["origin"].split("#")[1].split("/")[0] for s in rebound] == ["r0", "r1"]
    index = data.PriorScreen(rebound)
    filler = dict(title="Same Article", family="same article", origin="fresh", text="Unrelated new words.")
    assert index.passage(filler, [])
    worlds[0]["docs"] = ["unknown"]
    with pytest.raises(ValueError, match="Unresolved legacy source"):
        list(data.legacy_sources(worlds))


def test_reused_distractors_and_aliases_preserve_negative_regions():
    distract = "Rain fell across the region for many weeks last spring."
    row = dict(id="current", paragraphs=[
        dict(idx=0, title="Astronomy", paragraph_text="Orion is visible during the winter season.", is_supporting=True),
        dict(idx=1, title="Rain", paragraph_text=distract, is_supporting=False),
    ])
    records = [data.r2.paragraph_record(row, p) for p in row["paragraphs"]]
    records[1]["origin"] = "source#earlier/paragraphs/7"
    units = [dict(id="support", text=row["paragraphs"][0]["paragraph_text"]),
             dict(id="distractor", text=distract), dict(id="alias", text="Orion also appears in another topic.")]
    task = dict(id=row["id"], needs=[dict(paragraph=records[0]["id"], answer="Orion")],
                distractor_units=["distractor", "alias"])
    world = dict(units=units, paragraphs=records)
    index = data.HeadLabels(world, {"current": row})
    assert data.head_labels(world, task, np.array([0, 1, 2]), index) == ({0}, {1}, {2})
    task["distractor_units"] = []  # official membership recovers a row stored under another paragraph
    assert data.head_labels(world, task, np.array([0, 1, 2]), index) == ({0}, {1}, {2})


def test_encode_attempt_paths_allow_fresh_retry_after_partial_output(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUT", tmp_path)
    first, arrays = run.encode_paths("encode-1", "same-data")
    first.parent.mkdir()
    first.write_text('{"passed":false}', encoding="utf-8")
    arrays["vectors"].write_bytes(b"partial")
    second, retry_arrays = run.encode_paths("encode-2", "same-data")
    assert not second.exists() and not any(p.exists() for p in retry_arrays.values())
    assert first.exists() and arrays["vectors"].exists()
    with pytest.raises(ValueError, match="v2 encode"):
        run.reused_train_arrays({}, second)


@pytest.fixture
def queue_fixture(tmp_path, monkeypatch):
    ledger, done, queue_path = (tmp_path / k for k in ("ledger.json", "done", "queue.txt"))
    queue_path.write_text("", encoding="utf-8")
    row = dict(worker="main")
    monkeypatch.setattr(jobs.gpu_queue, "authority_lock", nullcontext)
    monkeypatch.setattr(jobs.gpu_queue, "QUEUE", str(queue_path))
    monkeypatch.setattr(jobs.gpu_queue, "active_tags", lambda _: {"aof"})
    monkeypatch.setattr(jobs.gpu_queue, "authorized_rows", lambda *a, **kw: [(0, row["cmd"], "aof (2026-12-01)")])
    monkeypatch.setattr(jobs.gpu_queue, "claim_rows", lambda: [])
    monkeypatch.setattr(jobs.gpu_queue, "queue_snapshot", lambda: (False, []))
    monkeypatch.setattr(jobs, "LEDGER", ledger)
    monkeypatch.setattr(jobs, "DONE", done)
    return row, done


def reserve_fixture(tmp_path, row, *, kind="evaluate", filename="result.json"):
    path = tmp_path / filename
    inputs = {"study_sha256": "study", "arm": "joint"}
    row["cmd"] = f'[ram_gb=8] python "C:/fixture/reader/r3_v4_jobs.py" --study-job job {kind} inputs'
    jobs.record_reservation("job", kind, 50, row["cmd"], path, inputs, batch_epoch="aof (2026-12-01)")
    return path, inputs


def write_done(path, claim, **fields):
    row = dict(cmd=claim["cmd"], worker="main", rc=0, s=14, active_gpu_s=7)
    row.update(fields)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")


def test_settlement_requires_exact_stage_worker_command_path_digest_and_inputs(tmp_path, queue_fixture):
    row, done = queue_fixture
    path, inputs = reserve_fixture(tmp_path, row)
    jobs.claim_job("job", "evaluate", row, inputs)
    with pytest.raises(PermissionError):
        jobs.claim_job("job", "evaluate", row, inputs)
    wrong = dict(cmd=row["cmd"].replace("evaluate", "qualify"))
    write_done(done, wrong)
    assert jobs.ledger_state()["outstanding"] == {"job": 50}
    path.write_text("correct bytes", encoding="utf-8")
    sha = smoke.digest(path)
    write_done(done, row, outcome=jobs.outcome(path, sha), active_gpu_s=None)
    assert jobs.ledger_state()["outstanding"] == {}
    assert jobs.ledger_state()["spent"] == 21
    jobs.settled_job("job", "evaluate", path, sha, inputs)
    with pytest.raises(ValueError, match="No settled"):
        jobs.settled_job("job", "evaluate", path.with_name("different.json"), sha, inputs)
    with pytest.raises(ValueError, match="No settled"):
        jobs.settled_job("job", "evaluate", path, "different-digest", inputs)
    with pytest.raises(ValueError, match="No settled"):
        jobs.settled_job("job", "evaluate", path, sha, dict(inputs, arm="independent"))


def test_exact_startup_failure_discharges_budget_without_admitting_output(tmp_path, queue_fixture):
    row, done = queue_fixture
    path, inputs = reserve_fixture(tmp_path, row)
    path.write_text("forged bytes", encoding="utf-8")
    sha = smoke.digest(path)
    write_done(done, row, rc=86, outcome=jobs.outcome(path, sha))
    assert jobs.ledger_state()["outstanding"] == {}
    assert jobs.ledger_state()["spent"] == 7
    with pytest.raises(ValueError, match="No settled"):
        jobs.settled_job("job", "evaluate", path, sha, inputs)


def test_reserved_seconds_discharge_only_off_queue(tmp_path, queue_fixture, monkeypatch):
    row, _ = queue_fixture
    reserve_fixture(tmp_path, row)
    assert jobs.ledger_state()["spent"] == 50
    with patch.object(jobs.gpu_queue, "queue_snapshot", return_value=(False, [row["cmd"]])):
        with pytest.raises(PermissionError):
            jobs.cancel("job")
    jobs.cancel("job")
    assert jobs.ledger_state()["spent"] == 0
    with pytest.raises(PermissionError):
        jobs.claim_job("job", "evaluate", row, {})


def test_cap_refuses_attempt_without_creating_manifest(tmp_path, queue_fixture):
    row, _ = queue_fixture
    reserve_fixture(tmp_path, row)
    line = ('[ram_gb=8] [train run_id=fit attempt=1 seconds=60 plan=P review=R sha256=S] '
            'python "C:/fixture/reader/r3_v4_train.py" --study-job fit-1')
    manifest = tmp_path / "manifest.json"
    with pytest.raises(jobs.Infeasible, match="unevaluated"):
        jobs.record_reservation("fit-1", "train", 60, line, tmp_path / "unmade.json", {},
                                batch_epoch="aof (2026-12-01)", manifest=(manifest, {}), cap=100)
    assert not manifest.exists() and jobs.ledger_state()["outstanding"] == {"job": 50}


def test_manifest_invalid_epoch_and_existing_output_do_not_reserve(tmp_path):
    args = SimpleNamespace(out=tmp_path / "manifest.json", batch_epoch="", run_id="a", attempt=1,
                           seconds=600, arm="joint")
    with patch.object(jobs, "record_reservation") as reserve:
        with pytest.raises(ValueError, match="Invalid training manifest"):
            run.launch_manifest(args)
        args.out.write_text("existing", encoding="utf-8")
        with pytest.raises(FileExistsError):
            run.launch_manifest(args)
        reserve.assert_not_called()


def test_manifest_publish_error_does_not_leave_a_reservation(tmp_path, queue_fixture, monkeypatch):
    line = ('[ram_gb=8] [train run_id=fit attempt=1 seconds=60 plan=P review=R sha256=S] '
            'python "C:/fixture/reader/r3_v4_train.py" --study-job fit-1')
    monkeypatch.setattr(smoke, "write_json", lambda *_: (_ for _ in ()).throw(FileExistsError("race")))
    with pytest.raises(FileExistsError):
        jobs.record_reservation("fit-1", "train", 60, line, tmp_path / "result.json", {},
                                batch_epoch="aof (2026-12-01)", manifest=(tmp_path / "manifest.json", {}))
    assert jobs.ledger_state()["outstanding"] == {}


def test_cpu_timing_lock_is_only_taken_for_timed_comparisons(monkeypatch):
    calls = []
    monkeypatch.setattr(jobs, "memory_used", lambda: 30e9)
    monkeypatch.setattr(jobs.cpu_lock, "try_acquire_cpu_lock", lambda *a, **k: calls.append("acquire") or True)
    monkeypatch.setattr(jobs.cpu_lock, "release_cpu_lock", lambda: calls.append("release"))
    assert jobs.cpu_guard(lambda: "ordinary") == "ordinary"
    assert calls == []
    assert jobs.cpu_guard(lambda: "timed", timed=True) == "timed"
    assert calls == ["acquire", "release"]


def test_main_worker_deadline_includes_startup_and_kills_paused_child(monkeypatch):
    cmd = f'python -B "{adapter.ENTRY}" --study-job delayed encode payload'
    reserv = dict(status="reserved", kind="encode", seconds=5, identity=dict(command=cmd))
    monkeypatch.setattr(jobs, "ledger_state", lambda: {"jobs": {"delayed": reserv}})
    clock = [100.0]
    monkeypatch.setattr(adapter.time, "monotonic", lambda: clock[0])
    seen = {}

    class PausedChild:
        pid = 999999999
        def wait(self, timeout=None):
            if not getattr(self, "killed", False):
                assert timeout == 1
                clock[0] += timeout
                raise subprocess.TimeoutExpired(cmd, timeout)
            return 1
        def kill(self):
            self.killed = True

    def spawn(_cmd, env, register):
        seen.update(env)
        clock[0] += 4
        return PausedChild()

    child = adapter.with_deadline_spawn(spawn)(cmd, {}, None)
    supervised = adapter.with_deadline_supervise(jobs.gpu_queue.supervise)
    rc, receipt = supervised(child, poll_s=30, heartbeat=lambda: True)
    assert seen[jobs.DEADLINE] == "105.0"
    assert child.killed and receipt["hard_stopped"] and rc == 86


@pytest.fixture
def scored_fixture(tmp_path, monkeypatch):
    panels = {}
    for index, name in enumerate(smoke.PANELS):
        entries = [dict(id=f"t{index}-{j}", needs=[dict(label="e", authority=False, zero_overlap=False,
                                               alternatives=[np.array([0, 1])])]) for j in range(24)]
        panels[name] = (dict(units=[{}] * 120), None, None, None, None, entries, None)
    monkeypatch.setattr(ev, "load_panel", panels.__getitem__)
    monkeypatch.setattr(smoke, "source_tool", lambda _p: None)
    monkeypatch.setattr(ev.EvidenceEvaluator, "cost", lambda *_: (16, 20, 40))
    monkeypatch.setattr("reader.load_tokenizer", lambda: None)
    monkeypatch.setattr(run, "load_controls", control_pack)
    monkeypatch.setattr(jobs, "settled_job", lambda *a, **kw: None)
    keys = run.k1_rows()
    rows = [dict(corpus=n, task=tid, unit=u, scored_slot_cos=.8, wrong_slot_cos=.1,
                 top1=True, top1_margin=.2) for n, tid, u in keys]
    start = [dict(r, scored_slot_cos=.1, wrong_slot_cos=.2, top1=False, top1_margin=-.1) for r in rows]
    cfg = dict(steps=[32, 64, 96, 128], lr_scale=.01)
    monkeypatch.setattr(c, "verify", lambda *_: cfg)
    cfg["head"] = tmp_path / "head.json"
    smoke.write_json(cfg["head"], {"precision_roster": [{"world": "train", "id": "prec", "task": 0}]})
    cfg["head_sha256"] = smoke.digest(cfg["head"])
    monkeypatch.setattr(run, "split_blob", lambda: dict(worlds=[dict(name="train", regions=314)]))
    manifest = {}
    selected = {"step": 32}
    monkeypatch.setattr(run, "verified_training", lambda *a, **k: ({"selected": selected}, {}, manifest))

    def blocks(mode):
        out = {}
        for index, (name, (panel, *_, entries, _keys)) in enumerate(panels.items()):
            per_task, orders = [], {}
            evaluator = ev.EvidenceEvaluator(panel, None)
            for j, entry in enumerate(entries):
                # 0 reaches both budgets; 60 reaches U=100 only; 110 reaches neither.
                rank = dict(pass_=0, fail=110, independent=110 if index == 0 and j < 2 else 0,
                            u100=60, u100_two=60 if index == 0 and j < 2 else 0)[mode]
                order = list(range(2, rank+2)) + [0, 1] + list(range(rank+2, 120))
                orders[entry["id"]] = order
                per_task.append(evaluator.rank_cases(np.asarray(order), entry))
            out[name] = dict(per_task=per_task, summary=ev.summarize(per_task), orders=orders)
        return out

    def receipt(arm="joint", mode="pass_", precision=True):
        rec = dict(stage="evaluate", study_job=f"eval-{arm}", arm=arm, study_sha256="study",
                   train_result=str(tmp_path / "training.json"), train_result_sha256="train",
                   passed=True, training_tokens=0, backbone_sha256="backbone", selected=selected,
                   smoke_read=precision, precision=dict(scored_path="bf16", qualified=precision,
                   rows=[dict(id="prec", regions=314, head=h, top100_overlap=100 if precision else 94,
                              needs_stable=True) for h in ("scored", "refit")]))
        rec["k1"] = None
        if arm == "joint":
            rec.update(k1=run.k1_verdict(rows), k1_rows=dict(selected=rows, start=start))
        if precision:
            rec["by_corpus"] = blocks(mode)
            if arm == "joint":
                rec["by_corpus_start"] = blocks("fail")
        return rec

    def write(name, rec):
        p = tmp_path / name
        smoke.write_json(p, rec)
        return p, smoke.digest(p)

    def decide(name, joint, ind=(None, None)):
        out = tmp_path / name
        run.decide(SimpleNamespace(study_sha="study", joint_eval=joint[0], joint_eval_sha=joint[1],
                                   independent_eval=ind[0], independent_eval_sha=ind[1], out=out))
        return smoke.read_json(out)
    return SimpleNamespace(receipt=receipt, write=write, decide=decide, manifest=manifest, cfg=cfg, rows=rows, start=start)


def test_producer_shaped_receipts_run_both_decision_stages(scored_fixture):
    f = scored_fixture
    joint = f.write("joint.json", f.receipt())
    first = f.decide("stage-a.json", joint)
    assert first["stage_b_authorised"] and first["k2_absolute"]["complete"] == 72
    assert first["k2_step0"]["complete"] == 0 and first["harness_candidate"] == "repaired_reader"
    first_path = joint[0].with_name("stage-a.json")
    f.manifest.update(stage_b_decision=str(first_path), stage_b_decision_sha256=smoke.digest(first_path),
                      joint_eval=str(joint[0]), joint_eval_sha256=joint[1])
    independent = f.write("ind.json", f.receipt("independent", "independent"))
    second = f.decide("final.json", joint, independent)
    assert second["k2_passed"] and second["claim_both_budgets"]
    assert second["joint_minus_independent"] == {"100": 2, "equal_tokens": 2}
    wrong_joint = f.write("wrong-joint.json", dict(f.receipt(), study_job="another"))
    with pytest.raises(ValueError, match="different joint evaluation"):
        f.decide("wrong.json", wrong_joint, independent)


def test_final_promotion_claim_distinguishes_two_budgets(scored_fixture):
    f = scored_fixture
    joint = f.write("joint.json", f.receipt(mode="u100_two"))
    f.decide("stage-a.json", joint)
    p = joint[0].with_name("stage-a.json")
    f.manifest.update(stage_b_decision=str(p), stage_b_decision_sha256=smoke.digest(p),
                      joint_eval=str(joint[0]), joint_eval_sha256=joint[1])
    independent = f.write("ind.json", f.receipt("independent", "independent"))
    final = f.decide("final.json", joint, independent)
    assert final["k2_passed"] and not final["claim_both_budgets"]
    assert final["joint_minus_independent"] == {"100": 2, "equal_tokens": 0}


@pytest.mark.parametrize("mode,precision", [("u100", True), ("pass_", False)])
def test_k2_miss_and_precision_stop_from_same_schema(scored_fixture, mode, precision):
    f = scored_fixture
    decision = f.decide("decision.json", f.write("joint.json", f.receipt(mode=mode, precision=precision)))
    assert not decision["stage_b_authorised"] and not decision["k2_passed"]
    assert (decision["harness_candidate"] is not None) is precision
    if precision:
        assert decision["k2_absolute"]["gates"]["complete"]
        assert not decision["k2_absolute"]["gates"]["equal_tokens"]


@pytest.mark.parametrize("change", ["drop", "need", "rank", "budget", "order", "precision", "checkpoint"])
def test_rejects_substituted_promotion_rows_even_with_recomputed_summary(scored_fixture, change):
    f = scored_fixture
    rec = f.receipt()
    block = rec["by_corpus"][smoke.PANELS[0]]
    row = block["per_task"][0]
    if change == "drop":
        row["needs"].clear()
    elif change == "need":
        row["needs"][0]["authority"] = True
    elif change == "rank":
        row["needs"][0]["rank"] = 1
    elif change == "budget":
        row["budgets"]["equal_tokens"]["opened_units"] = 100
    elif change == "order":
        block["orders"][row["id"]][0] = 1
    elif change == "precision":
        rec["precision"]["rows"][0]["id"] = "unfrozen"
    else:
        rec["selected"] = {"step": 64}
    block["summary"] = ev.summarize(block["per_task"])
    with pytest.raises(ValueError):
        run.verified_eval(*f.write("bad.json", rec), "joint", "study", f.cfg)


def test_k1_refuses_fake_roster_duplicate_and_nonfinite_metrics(scored_fixture):
    f = scored_fixture
    rows = deepcopy(f.rows)
    rows[0]["unit"] = "fake"
    with pytest.raises(ValueError, match="96-key"):
        run.k1_attribution(rows, f.start, 32)
    rows[0] = rows[1]
    with pytest.raises(ValueError, match="96-key"):
        run.k1_verdict(rows)
    rows = deepcopy(f.rows)
    rows[0]["top1_margin"] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        run.k1_verdict(rows)


def test_resume_requires_settled_checkpoint_membership():
    prior = dict(result="previous.json", result_sha256="pinned", path="other.pt", sha256="other",
                 step=32, run_id="run", attempt=1, study_job="run-1")
    report = dict(checkpoints=[dict(step=32, path="true.pt", sha256="true")],
                  run_id="run", attempt=1, study_job="run-1")
    with patch.object(run, "verified_training", return_value=(report, {}, {})) as verify:
        with pytest.raises(ValueError, match="prior settled checkpoint"):
            run.verify_resume(prior, "joint", "study", {"steps": [32, 64, 96, 128]})
        assert verify.call_args.args[:2] == ("previous.json", "pinned")


def test_verified_training_replays_output_and_all_checkpoint_prefixes(tmp_path, monkeypatch):
    import torch
    from astra.tools import training_budget as tb
    from r3_train import select

    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(run, "schedule_exposure", lambda *a: [4] * 128)
    out = tmp_path / "v4-train-joint-job-1"
    out.mkdir()
    checkpoints, steps = [], [32, 64, 96, 128]
    for mark in (0, *steps):
        path = out / f"step-{mark}.pt"
        info = dict(top1=mark, median_margin=0.0)
        torch.save(dict(arm="joint", study="study", encoder="backbone", schedule="order", step=mark,
                        dev=info, checkpoints=list(checkpoints), run_id="job", attempt=1, study_job="job-1"), path)
        checkpoints.append(dict(step=mark, path=str(path), sha256=smoke.digest(path), dev=info))
    manifest = dict(arm="joint", study_sha256="study", run_id="job", attempt=1,
                    study_job="job-1", argv=[], target_tokens=512)
    plan = tmp_path / "manifest.json"
    smoke.write_json(plan, manifest)
    manifest_sha = smoke.digest(plan)
    row = dict(status="settled", manifest=str(plan), manifest_sha256=manifest_sha,
               tokens=512, exposure_met=True, rc=0, hard_stopped=False)
    monkeypatch.setattr(tb, "_load", lambda *_: {"reservations": {tb.key("job", 1): row}})
    receipt = out / "result.json"
    report = dict(arm="joint", study_sha256="study", backbone_sha256="backbone", run_id="job", attempt=1,
                  manifest_sha256=manifest_sha, study_job="job-1", checkpoints=checkpoints,
                  optimizer_steps=128, training_tokens=512, passed=True, k3_passed=True,
                  selected=select(checkpoints))
    smoke.write_json(receipt, report)
    def exit_row(*args, **kwargs):
        assert args[2] == receipt and args[3] == smoke.digest(receipt)
        return dict(row, train=tb.key("job", 1))
    monkeypatch.setattr(jobs, "settled_job", exit_row)
    cfg = dict(steps=steps, schedule_sha256="order")
    assert len(run.verified_training(receipt, smoke.digest(receipt), "joint", "study", cfg)[1]) == 5
    row["tokens"] = 511
    with pytest.raises(ValueError, match="Checkpoint exposure"):
        run.verified_training(receipt, smoke.digest(receipt), "joint", "study", cfg)
