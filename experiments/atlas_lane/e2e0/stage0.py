"""Run the frozen 32 Stage 0 episodes and eight packet replays."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import threading
import time

from latent import LatentBank
import numpy as np
import psutil
from tokenizers import Tokenizer

from harness import ARMS, BM25, CALL_CAP, EVIDENCE_CAP, SOURCE_BYTE_CAP, flat_orders, run_episode
from judge import PRIMARY, STORE, WRITER, encode, write
from e2e_grade import score_claims

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parent
SUTRA = Path("C:/Users/devan/Projects/AI Moonshots/moonshot-sutra")
sys.path[:0] = [str(ATLAS / "reader"), str(SUTRA)]
import smoke
from lexical import TOKEN, words
from schema import KEY_MATERIAL, checked
from score_round2 import LABEL_FILES, sufficient_needs
from astra.tools.cpu_lock import release_cpu_lock, try_acquire_cpu_lock

TASK_IDS = {
    "icici_rehearsal": ("8", "23", "24", "26"),
    "musique_eval80": ("2hop__776377_857193", "2hop__647996_551681"),
    "dolphin_alex": ("alex/015", "alex/032"),
}
TOKENIZER = (Path.home() / ".cache/huggingface/hub/models--nomic-ai--nomic-embed-text-v1.5"
             / "snapshots/e9b6763023c676ca8431644204f50c2b100d9aab/tokenizer.json")
RAM_GB = 8
MODEL = "nomic"
P10_SHA = "8675c302de0f7f25b0a0b4fd881082364e9a9b7a982b3e20bfc75b7f1644260a"
LATE_BANK = smoke.DATA / "probes/envelope" / P10_SHA
PRIMARY_BUDGET = 40.0
GRADE_CALL_CAP = .15
GRADE_PASSES = 3


def digest(path):
    return smoke.digest(path)


def read(path):
    return smoke.read_json(path)


def admit(peak=RAM_GB):
    if psutil.virtual_memory().used + peak * 1e9 > 50e9:
        raise MemoryError(f"Host RAM admission refused for declared {peak} GB peak")


def guard():
    if psutil.virtual_memory().used >= 57.5e9:
        raise MemoryError("Stage 0 host RAM guard")


@contextmanager
def cpu_lock():
    deadline = time.monotonic() + 300
    while not try_acquire_cpu_lock("atlas_e2e0_prepare", reap_stale=False, timeout=5):
        if time.monotonic() >= deadline:
            raise TimeoutError("CPU lock was unavailable")
        time.sleep(5)
    try:
        admit()
        yield
    finally:
        release_cpu_lock()


class World:
    """Compare numeric state with an ordinary lexical index over the same rows."""

    def __init__(self, name, panel, bank, *, flat=False, expanded=None):
        self.name, self.bank = name, bank
        self.units, self.sources = panel["units"], panel["sources"]
        self.tool = smoke.source_tool(panel)
        self.lexical = BM25(expanded, TOKEN, words) if flat else None

    def open(self, row, handle, *, max_source_bytes=None):
        unit = self.units[row]
        source = self.sources[unit["document_id"]]
        version = source["version"]
        pointer = smoke.SourceSpan(unit["document_id"], version, unit["start_byte"],
                                   unit["end_byte"], unit["span_sha256"], unit["start"], unit["end"])
        receipt = self.tool.verify(pointer, max_source_bytes=max_source_bytes)
        if receipt["status"] == "SOURCE_LIMIT":
            return None, receipt["source_bytes_read"]
        if receipt["status"] != "VERIFIED_SOURCE_BYTES":
            raise ValueError(f"Source verification failed: {receipt['status']}")
        if (receipt["text"] != unit["text"] or KEY_MATERIAL.search(receipt["text"])
                or KEY_MATERIAL.search(source["title"])):
            raise ValueError("Source verification or allowed content check failed")
        return ({"ref": handle, "source": source["title"], "text": receipt["text"],
                 "version": version, "offset": [unit["start_byte"], unit["end_byte"]]},
                receipt["source_bytes_read"])

    def order(self, arm, query, vector):
        if arm == "atlas":
            return self.bank.orders(vector)["atlas"]
        isolated = self.bank.isolated(vector)
        if arm == "search":
            return flat_orders(isolated, self.lexical.score(query), self.bank.keys)["rrf"]
        if arm == "atlas_dense":
            return isolated
        raise ValueError(f"Unknown search arm {arm}")


def envelope_rows(name, panel):
    """Reuse the source-verified P10 lexical document expansion control."""
    sys.path.insert(0, str(ATLAS / "probes/envelope"))
    from p10 import provenance, verified_documents

    result = [None] * len(panel["units"])
    for doc_id, source, text, units in verified_documents(name, panel):
        for row, fields in provenance(name, doc_id, source, text, units):
            result[row] = " ".join(v for v in fields.values() if v) + "\n" + panel["units"][row]["text"]
    if any(value is None for value in result):
        raise ValueError("Incomplete lexical index roster")
    return result


def authorized_inputs(name):
    assets = [smoke.D2 / (name + ".json"), smoke.D2_V3 / (name + ".json"),
              smoke.D2_V3 / f"pointer-nomic-{name}.json", LABEL_FILES[name],
              *smoke.vector_paths(name)]
    return assets


def rank_restart(directory, bank_path, bank, vector):
    command = [sys.executable, "-I", "-B", str(HERE / "latent.py"), str(bank_path)]
    verifier = subprocess.run(command, cwd=directory, capture_output=True, check=True,
                              input=encode({"vector": vector.tolist()}).encode(), timeout=45)
    expected = {key: order[:100].tolist() for key, order in bank.orders(vector).items()}
    return json.loads(verifier.stdout) == expected


def prepare(directory):
    start_wall, start_cpu = time.monotonic(), time.process_time()
    directory.mkdir()
    assets = [HERE / name for name in ("stage0.py", "harness.py", "judge.py", "e2e_grade.py", "latent.py", "test_harness.py", "PROTOCOL.md")]
    assets += [smoke.SMOKE, smoke.PANEL_FREEZE, TOKENIZER, Path(smoke.__file__),
               ATLAS / "design/DESIGN.md", HERE / "SENTINEL_FIXES.md",
               ATLAS / "reader/score_round2.py", ATLAS / "bench/lexical.py",
               ATLAS / "bench/schema.py", ATLAS / "probes/space/encode.py",
               ATLAS / "probes/envelope/p10.py",
               HERE.parents[2] / "experiments/memory/verified_source_tool.py",
               STORE / "cli/empty.json"]
    encoding = read(LATE_BANK / "ENCODING.json")
    if encoding["freeze_sha256"] != P10_SHA:
        raise ValueError("Late bank belongs to a different freeze")
    p10_freeze = ATLAS / "probes/envelope/FREEZE.json"
    smoke.check_hash(p10_freeze, P10_SHA)
    assets.extend((p10_freeze, LATE_BANK / "ENCODING.json"))
    manifest = read(smoke.SMOKE)
    selected, banks, all_spans, restarts = [], {}, set(), 0
    with cpu_lock():
        for name, ids in TASK_IDS.items():
            guard()
            assets.extend(authorized_inputs(name))
            panel, vectors, queries = smoke.input_panel(name)
            late_path = LATE_BANK / f"{name}-nomic-late.npy"
            smoke.check_hash(late_path, encoding["by_panel"][name]["nomic"]["variants"]["late"]["sha256"])
            assets.append(late_path)
            late = np.load(late_path, allow_pickle=False)
            if late.shape != vectors.shape or late.dtype != np.float16:
                raise ValueError("Late bank shape or type differs from the frozen roster")
            late = smoke.normalized(late.astype(np.float32))
            bank_path = directory / f"{name}.npz"
            with bank_path.open("xb") as f:
                np.savez(f, rows=vectors, late=late, keys=np.arange(len(vectors)))
            assets.append(bank_path)
            banks[name] = {"rows": len(vectors), "dimensions": vectors.shape[1], "bytes": bank_path.stat().st_size}
            bank = LatentBank(bank_path)
            world = World(name, panel, bank)
            labeled = {e["id"]: e for e in sufficient_needs(name, manifest[name]["tasks"], panel)}
            for task_id in ids:
                entry = labeled[task_id]
                if not rank_restart(directory, bank_path, bank, queries[entry["index"]]):
                    raise ValueError("Numeric-only restart mismatch")
                restarts += 1
                task = panel["tasks"][entry["index"]]
                packet = []
                for need in entry["needs"]:
                    if not need["alternatives"]:
                        packet.append({"unresolved": need["label"]})
                        continue
                    alternatives = []
                    for sufficient in need["alternatives"]:
                        spans = []
                        for row in sufficient:
                            witness, _ = world.open(row, f"P{row}")
                            spans.append(witness)
                            all_spans.add((name, row))
                        alternatives.append(spans)
                    packet.append({"need": need["label"], "sufficient_alternatives": alternatives})
                selected.append({**entry, "panel": name, "question": task["question"], "packet": packet})
            print(f"prepared {name}: {len(vectors)} rows", flush=True)
    tasks = directory / "assessor.json"
    write(tasks, selected)
    assets.append(tasks)
    write(directory / "FREEZE.json", {
        "files": {str(p.resolve()): digest(p) for p in assets},
        "arms": ARMS, "tasks": TASK_IDS, "writer": WRITER, "primary": PRIMARY,
        "core_episode_count": 32, "packet_replay_count": 8, "maximum_cli_cost_usd": PRIMARY_BUDGET,
        "minimum_paired_replay_net_wins": 2, "judge_passes": GRADE_PASSES,
        "observer": "uncapped Nomic isolated + late RRF (k=60)", "threads": 4,
        "declared_peak_ram_gb": RAM_GB, "tool_call_cap": CALL_CAP,
        "evidence_token_cap": EVIDENCE_CAP, "opened_byte_cap": SOURCE_BYTE_CAP,
        "default_atlas": "atlas_dense", "late_contribution": "atlas",
        "audit_sample": "25% stratified seeded sample plus judge spread >2",
        "requires_non_anthropic_calibration": True,
        "max_stage_wall_seconds": 1200, "training_tokens": 0,
    })
    write(directory / "prepare.json", {
        "freeze_sha256": digest(directory / "FREEZE.json"), "banks": banks,
        "independent_packet_spans": len(all_spans), "numeric_restart_checks": restarts,
        "cpu_seconds": time.process_time() - start_cpu,
        "wall_seconds": time.monotonic() - start_wall, "gpu_seconds": 0, "training_tokens": 0,
    })
    print("freeze", digest(directory / "FREEZE.json"), flush=True)


class QueryEncoder:
    """Same local encoder snapshot, prefixes and pooling as the persisted rows."""

    def __init__(self):
        # P1 is rooted in the queue's Sutra working directory.
        if Path.cwd().resolve() != SUTRA.resolve() or not os.environ.get("ASTRA_QUEUE_OUTCOME"):
            raise RuntimeError("Run the accelerator phase through the Sutra main queue")
        from astra.tools.thermal_guard import thermal_pace
        thermal_pace(target_c=82, sync_cuda=False)
        import torch
        self.torch = torch
        self.thermal_pace = thermal_pace
        self.lock = threading.Lock()
        self.seconds, self.queries, self.tokens = 0.0, 0, 0
        self.cache = {}

    def load(self):
        from encode import load
        self.tok, self.model = load(MODEL)
        self.torch.set_num_threads(4)

    def __call__(self, query):
        from encode import encode as encode_vector
        with self.lock:
            guard()
            if query not in self.cache:
                with self.torch.inference_mode():
                    result, metered = encode_vector(MODEL, self.tok, self.model, [query], query=True)
                self.cache[query] = smoke.normalized(result["mean"][0].astype(np.float32))
                self.seconds += metered["seconds"]
                self.tokens += metered["tokens"]
                self.queries += 1
            return self.cache[query]


def verify(directory, frozen):
    manifest = directory / "FREEZE.json"
    if digest(manifest) != frozen:
        raise ValueError("Freeze hash mismatch")
    payload = read(manifest)
    for path, expected in payload["files"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Frozen asset changed: {path}")
    return payload


def provider_usage(directory):
    result = {"input_tokens": 0, "output_tokens": 0, "usd": 0.0}
    for path in directory.glob("*.json"):
        receipt = read(path)
        usage = receipt["usage"]
        result["input_tokens"] += sum(usage.get(key, 0) for key in (
            "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        result["output_tokens"] += usage["output_tokens"]
        result["usd"] += receipt["total_cost_usd"]
    return result


def blind_item(key, task, result):
    packet = {"key": key, "question": task["question"], "answer": result["answer"],
              "citations": result["citations"], "packet": task["packet"]}
    if re.search(r"\b(?:atlas_dense|packet_replay|tool_trace|candidate_rows|arm\s*=\s*atlas)\b",
                 encode(packet), re.I):
        raise ValueError("Arm or tool trace marker escaped into judged payload")
    return packet


def run(directory, frozen, calibration_path, audit_ready):
    checked(calibration_path, STORE)
    calibration = read(calibration_path)
    if calibration["pass_gate"] is not True:
        raise RuntimeError("Stage 0 stopped at grader qualification")
    calibration_freeze = read(calibration_path.with_name("FREEZE.json"))
    if (calibration_freeze["judge_sha256"] != digest(HERE / "e2e_grade.py")
            or calibration_freeze["transport_sha256"] != digest(HERE / "judge.py")
            or calibration_freeze["cli_config_sha256"] != digest(STORE / "cli/empty.json")):
        raise RuntimeError("Calibration does not qualify this judge and CLI configuration")
    spec = verify(directory, frozen)
    if audit_ready is None:
        raise RuntimeError("Stage 0 requires the independent audit qualification")
    audit = read(checked(audit_ready, STORE))
    if (audit.get("stage_freeze_sha256") != frozen
            or audit.get("calibration_sha256") != digest(calibration_path)
            or audit.get("pass_gate") is not True
            or audit.get("provider_family") != "OpenAI"):
        raise RuntimeError("Independent audit qualification does not match this run")
    admit()
    started = time.monotonic()
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    worlds = {}
    for name in TASK_IDS:
        guard()
        panel = read(smoke.D2 / f"{name}.json")
        worlds[name] = World(name, panel, LatentBank(directory / f"{name}.npz"),
                             flat=True, expanded=envelope_rows(name, panel))
    ready = time.monotonic()
    encoder = QueryEncoder()
    tasks = read(directory / "assessor.json")
    roster = [(task, arm) for task in tasks for arm in ARMS]
    # Judge IDs are per-candidate digests with no exposed arm or task-group metadata.
    order = sorted(roster, key=lambda pair: sha256(encode(
        [frozen, pair[0]["panel"], pair[0]["id"], pair[1]]).encode()).hexdigest())
    answer_dir = directory / "episodes"
    assess_dir = directory / "grades"
    answer_dir.mkdir()
    assess_dir.mkdir()

    def episode(ticket):
        i, (task, arm) = ticket
        if time.monotonic() - started >= spec["max_stage_wall_seconds"]:
            raise TimeoutError("Stage 0 wall budget exhausted")
        world = worlds[task["panel"]]
        raw = answer_dir / f"episode-{i:02d}"
        def meter(value):
            return len(tokenizer.encode(value, add_special_tokens=False).ids)

        replay = []
        if arm == "packet_replay":
            for need in task["needs"]:
                if need["alternatives"]:
                    replay.extend(min(need["alternatives"], key=lambda rows: sum(
                        meter(encode(world.open(row, "E00")[0])) for row in rows)))
        result = run_episode(arm, world, encoder, meter, task["question"], raw, replay=replay)
        result["writer_usage"] = provider_usage(raw)
        delivered = set(result["rows"])
        result.update({"arm": arm, "panel": task["panel"], "task": task["id"],
                       "evidence_needs": {
                           n["label"]: any(set(s) <= delivered for s in n["alternatives"])
                           if n["alternatives"] else None for n in task["needs"]}})
        write(answer_dir / f"episode-{i:02d}.json", result)
        judge_input = blind_item(f"case-{i:02d}", task, result)
        grade_directory = assess_dir / f"case-{i:02d}"
        grade_directory.mkdir()
        grades = [score_claims(judge_input, PRIMARY, grade_directory / f"pass-{j+1}.json",
                               max_cost=GRADE_CALL_CAP) for j in range(GRADE_PASSES)]
        result["grade"] = sorted(grades, key=lambda g: g["grounded"])[len(grades)//2]
        result["grade_passes"] = grades
        result["judge_usage"] = provider_usage(grade_directory)
        write(assess_dir / f"result-{i:02d}.json", result)
        print(f"scored episode {i:02d} ({task['panel']}/{task['id']}, {arm})", flush=True)
        return result

    # Per-call limits plus a cumulative reported spend check per wave.
    if PRIMARY_BUDGET < len(roster) * (3 * .15 + GRADE_PASSES * GRADE_CALL_CAP):
        raise ValueError("Declared stage budget below the configured worst-case limit")
    from astra.tools.gpu_guard import gpu_guard
    # Keep a queue-owned reservation scoped to the Nomic process.
    with gpu_guard(6, "atlas_e2e0", host_gb=RAM_GB):
        encoder.load()
        loaded = time.monotonic()
        rows = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(order), 4):
                rows.extend(pool.map(episode, enumerate(order[start:start + 4], start)))
                spend = sum(row[k]["usd"] for row in rows for k in ("writer_usage", "judge_usage"))
                if spend > spec["maximum_cli_cost_usd"]:
                    raise RuntimeError("Stage 0 CLI cost exceeded")
        encoder.thermal_pace(target_c=82, sync_cuda=False)
    summary = {}
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summary[arm] = {
            "episodes": len(group),
            "complete": sum(row["grade"]["complete"] for row in group),
            "mean_grounded": sum(row["grade"]["grounded"] for row in group) / len(group),
            "support": sum(v is True for row in group for v in row["evidence_needs"].values()),
            "evidence_tokens": sum(row["delivered_tokens"] for row in group),
            **{f"writer_{k}": sum(row["writer_usage"][k] for row in group)
               for k in ("input_tokens", "output_tokens", "usd")},
        }
    paired = {(row["panel"], row["task"], row["arm"]): row["grade"]["grounded"] for row in rows}
    deltas = [paired[(task["panel"], task["id"], "packet_replay")]
              - paired[(task["panel"], task["id"], "none")] for task in tasks]
    replay_wins = sum(delta >= 1 for delta in deltas)
    replay_losses = sum(delta <= -1 for delta in deltas)
    gate = replay_wins - replay_losses >= spec["minimum_paired_replay_net_wins"]
    write(directory / "RESULT.json", {
        "freeze": frozen, "summary": summary, "pass_gate": gate, "episodes": rows,
        "replay_paired_wins": replay_wins, "replay_paired_losses": replay_losses,
        "flat_search_minus_no_corpus": summary["search"]["mean_grounded"] - summary["none"]["mean_grounded"],
        "stage_wall_seconds": time.monotonic() - started, "lexical_build_wall_seconds": ready-started,
        "model_load_wall_seconds": loaded-ready, "query_encode_wall_seconds": encoder.seconds,
        "query_encodes": encoder.queries, "query_encoder_tokens": encoder.tokens,
        "peak_cuda_bytes": encoder.torch.cuda.max_memory_reserved(), "training_tokens": 0,
        "calibration_sha256": digest(calibration_path),
    })
    Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text("ran " + str(directory / "RESULT.json") + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--freeze-sha")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--audit-ready", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if not directory.is_relative_to(STORE.resolve()) or any(
            word in str(directory).casefold() for word in ("confirm", "holdout", "sealed")):
        raise ValueError("Stage 0 data must be under the designated E2E-0 store")
    if args.phase == "prepare":
        prepare(directory)
    else:
        if not args.freeze_sha or args.calibration is None:
            parser.error("run requires --freeze-sha and --calibration")
        run(directory, args.freeze_sha, args.calibration, args.audit_ready)


if __name__ == "__main__":
    main()
