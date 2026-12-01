"""Frozen Stage 1a lifecycle checks. This does not generate or grade answers."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from time import monotonic, process_time

from revision import (
    StaleParent, UnavailableSource, Workspace, _prepare_bundles, checked, digest,
    json_bytes, race, setup, write,
)


def require(condition, name, results):
    results[name] = bool(condition)
    if not condition:
        raise AssertionError(name)


def refused(action, exception):
    try:
        action()
    except exception:
        return True
    return False


def run(directory):
    started = monotonic()
    cpu_start = process_time()
    directory = checked(directory)
    ws, receipt = setup(directory)
    checks = [
        "serial-head", "source-fixed-refresh", "historical-reopen",
        "supersession-survives-withdrawal", "withdrawal-persistent",
        "withdrawal-record-persistent", "restoration-new-pin-same-bytes",
        "unrelated-withdrawals-current-open", "edited-distractor-tracks",
        "unchanged-collateral", "cross-pin-handle-rejected", "paragraph-integrity",
        "raced-one-stale", "crash-rollback", "crash-after-commit", 
        "corrupt-source-rejected", "rollback-refused",
    ]
    contract = {"checks": checks, "fixture": receipt["freeze_sha256"],
                "test_sha256": digest(Path(__file__).read_bytes())}
    freeze = digest(json_bytes(contract))
    write(directory / "CHECK_FREEZE.json", {"contract": contract, "sha256": freeze})

    p = {row["label"]: row["pin"] for row in receipt["pins"]}
    results = {}
    require(ws.head() == p["G8"] and all(
        ws.pin_at(i) == row["pin"] and row["parent"] == (receipt["pins"][i-1]["pin"] if i else None)
        for i, row in enumerate(receipt["pins"])), "serial-head", results)
    require(p["G1"] != p["G2"] and all(ws.publication(p["G1"])[field] ==
        ws.publication(p["G2"])[field] for field in ("source_hash", "operator_hash")),
        "source-fixed-refresh", results)
    require(ws.open(p["G0"], "old-rule")["sha256"] == ws.open(p["G4"], "old-rule")["sha256"]
        and ws.open(p["G1"], "new-rule")["sha256"] == ws.open(p["G8"], "new-rule")["sha256"],
        "historical-reopen", results)
    require("Obsoletes: 7234" in ws.open(p["G4"], "supersession")["text"],
        "supersession-survives-withdrawal", results)
    require(all(refused(lambda: ws.open(p[label], "new-rule"), UnavailableSource)
        and all(row["id"] != "new-rule" for row in ws.paragraphs(p[label]))
        for label in ("G4", "G4a")), "withdrawal-persistent", results)
    unavailable = ws.publication(p["G4"])["unavailable"]["new-rule"]
    require(unavailable == ws.publication(p["G4a"])["unavailable"]["new-rule"]
        and unavailable["last_pin"] == p["G3"] and not ws.publication(p["G5"])["unavailable"],
        "withdrawal-record-persistent", results)
    require(p["G5"] != p["G3"] and ws.open(p["G5"], "new-rule")["sha256"] ==
        unavailable["source"]["sha256"], "restoration-new-pin-same-bytes", results)
    require(all(ws.open(p[label], "new-rule")["sha256"] == unavailable["source"]["sha256"]
        for label in ("G6", "G7")) and refused(lambda: ws.open(p["G6"], "old-rule"), UnavailableSource)
        and refused(lambda: ws.open(p["G7"], "stale-responses"), UnavailableSource),
        "unrelated-withdrawals-current-open", results)
    require(len({ws.open(p[label], "inventory-notice")["sha256"] for label in ("G2", "G3", "G4a")}) == 3,
        "edited-distractor-tracks", results)
    require(len({ws.open(pin, "freshness")["sha256"] for pin in p.values()}) == 1,
        "unchanged-collateral", results)
    prior = next(row for row in ws.paragraphs(p["G1"]) if row["id"] == "freshness")
    require(refused(lambda: ws.open(p["G2"], "freshness", span=prior), ValueError),
        "cross-pin-handle-rejected", results)
    require(refused(lambda: ws.publish(p["G5"], "rollback-attempt"), StaleParent)
        and ws.head() == p["G8"], "rollback-refused", results)
    reopened = 0
    for pin in p.values():
        for span in ws.paragraphs(pin):
            opened = ws.open(pin, span["id"], span=span)
            if digest(opened["text"].encode()) != span["sha256"]:
                raise AssertionError("paragraph bytes differ")
            reopened += 1
    require(reopened > 0, "paragraph-integrity", results)

    sandbox = directory / "transaction-checks"
    sandbox.mkdir()
    race_ws, outcomes = race(sandbox, directory / "sources")
    winner = [row["pin"] for row in outcomes if not row["stale"]]
    require(winner == [race_ws.head()] and sum(row["stale"] for row in outcomes) == 1
        and refused(lambda: race_ws.pin_at(2), LookupError) and ws.head() == p["G8"],
        "raced-one-stale", results)
    proc = subprocess.run([sys.executable, "-c", (
        "import os,sqlite3,sys; conn=sqlite3.connect(sys.argv[1]); "
        "conn.execute('BEGIN IMMEDIATE'); "
        "conn.execute('UPDATE head SET pin = NULL WHERE singleton = 1'); os._exit(31)"
    ), str(race_ws.path)], check=False, timeout=10, cwd=sandbox)
    require(proc.returncode == 31 and race_ws.head() == winner[0], "crash-rollback", results)
    proc = subprocess.run([sys.executable, "-c", (
        "import os,sys; sys.path.insert(0, sys.argv[1]); from revision import Workspace; "
        "ws=Workspace(sys.argv[2]); ws.publish(ws.head(), " + repr("crash-committed") + "); os._exit(32)"
    ), str(Path(__file__).resolve().parent), str(race_ws.path)], check=False, timeout=10, cwd=sandbox)
    survived = race_ws.publication(race_ws.head())
    require(proc.returncode == 32 and survived["parent"] == winner[0] and
        survived["event"] == "crash-committed", "crash-after-commit", results)

    control = Workspace(sandbox / "corrupt.sqlite3", create=True)
    sources = directory / "sources"
    manifest = json.loads((sources / "SOURCES.json").read_bytes())
    pin = control.publish(None, "initial", _prepare_bundles(sources, manifest, ("old-rule",)))
    with closing(sqlite3.connect(control.path)) as db, db:
        db.execute("UPDATE object SET body = ? WHERE sha = ?",
                   (b"bad", manifest["old-rule"]["sha256"]))
    require(refused(lambda: control.open(pin, "old-rule"), ValueError),
        "corrupt-source-rejected", results)
    if set(results) != set(checks):
        raise AssertionError("Checks differ from freeze")
    output = {"checks": results, "reopened_paragraphs": reopened, "raced": outcomes,
              "freeze_sha256": freeze, "wall_seconds": monotonic() - started,
              "parent_cpu_seconds": process_time() - cpu_start}
    write(directory / "LIFECYCLE_CHECKS.json", output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(run(parser.parse_args().directory)))
