from __future__ import annotations
import argparse, concurrent.futures, datetime as dt, hashlib, importlib.metadata, json, os, platform, time
from pathlib import Path
from zoneinfo import ZoneInfo, _common
import tzdata

ROOT = Path(tzdata.__file__).parent / "zoneinfo"
UTC = dt.timezone.utc
IANA_ARCHIVE_SHA256 = "11810413345FC7805017E27EA9FA4885FD74CD61B2911711AD038F5D28D71474"
ZONE_TAB_SHA256 = "586B4207E6C76722DE82ADCDA6BF49D761F668517F45A673F64DA83B333EECC4"
EPOCH = dt.datetime(1970, 1, 1, tzinfo=UTC)
START = int((dt.datetime(1900, 1, 1, tzinfo=UTC) - EPOCH).total_seconds())
END = int((dt.datetime(2051, 1, 1, tzinfo=UTC) - EPOCH).total_seconds())
STEP = 6 * 60 * 60
KEYS = {
    "unbound": (),
    "numeric_offset": (1,),
    "abbreviation": (2,),
    "dst_flag": (3,),
    "abbreviation_plus_dst": (2, 3),
    "fold_bit": (4,),
}


def utc_at(timestamp):
    return EPOCH + dt.timedelta(seconds=timestamp)


def offset_at(zone, timestamp):
    return utc_at(timestamp).astimezone(zone).utcoffset()


def fold_rows(name, wall, zone):
    rows = []
    for fold in (0, 1):
        local = wall.replace(tzinfo=zone, fold=fold)
        utc = local.astimezone(UTC)
        back = utc.astimezone(zone)
        assert back.replace(tzinfo=None) == wall and back.fold == fold
        rows.append((
            int((utc - EPOCH).total_seconds()),
            int(local.utcoffset().total_seconds()),
            local.tzname(),
            int(local.dst().total_seconds()),
            fold,
        ))
    assert rows[0][0] != rows[1][0] and rows[0][1] != rows[1][1]
    return rows


def project_join(rows, indices):
    return {
        (left[0],) + right[1:4]
        for left in rows for right in rows
        if all(left[i] == right[i] for i in indices)
    }


def audit_zone(name):
    path = ROOT / name
    with path.open("rb") as stream:
        _, transition_times, _, _, _, tz_string = _common.load_data(stream)
    with path.open("rb") as stream:
        zone = ZoneInfo.from_file(stream, key=name)

    transitions = set()
    for stamp in transition_times:
        stamp = int(stamp)
        if START <= stamp < END:
            before = offset_at(zone, stamp - 1)
            after = offset_at(zone, stamp)
            if after < before:
                transitions.add(stamp)

    # TZif stores explicit transitions and a POSIX future rule. Check the
    # future-rule tail after the final explicit transition; future DST changes
    # are months apart, so a six-hour bracket cannot hide a pair.
    last_explicit = max((int(x) for x in transition_times), default=START - 1)
    scan_at = max(START, min(END, last_explicit))
    if scan_at < END:
        previous = scan_at
        previous_offset = offset_at(zone, previous)
        while previous < END:
            current = min(END, previous + STEP)
            current_offset = offset_at(zone, current)
            if current_offset < previous_offset:
                lo, hi = previous, current
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if offset_at(zone, mid) == previous_offset:
                        lo = mid
                    else:
                        hi = mid
                transitions.add(hi)
            previous, previous_offset = current, current_offset

    counts = {"folds": 0, "before_1970": 0, "after_1970": 0}
    errors = {key: {"events": 0, "extra_tuples": 0} for key in KEYS}
    by_year = {}
    examples = []
    for stamp in sorted(transitions):
        instant = utc_at(stamp)
        before = offset_at(zone, stamp - 1)
        after = offset_at(zone, stamp)
        wall = (instant.replace(tzinfo=None) + after + (before - after) / 2)
        rows = fold_rows(name, wall, zone)
        truth = {row[:4] for row in rows}
        counts["folds"] += 1
        counts["before_1970" if instant.year < 1970 else "after_1970"] += 1
        yearly = by_year.setdefault(str(instant.year), {
            "folds": 0, "errors": {key: {"events": 0, "extra_tuples": 0} for key in KEYS},
        })
        yearly["folds"] += 1
        for label, indices in KEYS.items():
            joined = project_join(rows, indices)
            assert truth <= joined, (name, stamp, label, truth - joined)
            if joined != truth:
                errors[label]["events"] += 1
                errors[label]["extra_tuples"] += len(joined - truth)
                yearly["errors"][label]["events"] += 1
                yearly["errors"][label]["extra_tuples"] += len(joined - truth)
            if label in ("numeric_offset", "fold_bit"):
                assert joined == truth, (name, stamp, label)
            if label == "unbound":
                assert len(joined - truth) == 2, (name, stamp, len(joined - truth))
        if len(examples) < 3 and any(
            project_join(rows, indices) != truth
            for label, indices in KEYS.items() if label != "unbound"
        ):
            examples.append({
                "zone": name, "utc_transition": stamp, "local_wall": wall.isoformat(),
                "alternatives": rows,
            })
    return {"zone": name, "counts": counts, "errors": errors, "by_year": by_year, "examples": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(os.environ.get("TEMP", ".")) /
                        "lsr_temporal_ambiguity_global_2025b_1900_2050.json")
    args = parser.parse_args()
    if tzdata.IANA_VERSION != "2025b" or importlib.metadata.version("tzdata") != "2025.2":
        raise RuntimeError("this reproduction is pinned to Python tzdata 2025.2 / IANA 2025b")
    started = time.perf_counter()
    zone_tab = (ROOT / "zone.tab").read_bytes()
    zone_tab_sha256 = hashlib.sha256(zone_tab).hexdigest()
    if zone_tab_sha256.upper() != ZONE_TAB_SHA256:
        raise RuntimeError("the installed zone.tab differs from the pinned IANA 2025b release")
    zones = sorted({
        line.split("\t")[2]
        for line in zone_tab.decode().splitlines()
        if line and not line.startswith("#")
    })
    workers = min(24, os.cpu_count() or 1, len(zones))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        per_zone = list(pool.map(audit_zone, zones, chunksize=2))
    totals = {"folds": 0, "before_1970": 0, "after_1970": 0}
    errors = {key: {"events": 0, "extra_tuples": 0} for key in KEYS}
    by_year = {}
    for row in per_zone:
        for key, value in row["counts"].items():
            totals[key] += value
        for key, value in row["errors"].items():
            errors[key]["events"] += value["events"]
            errors[key]["extra_tuples"] += value["extra_tuples"]
        for year, value in row["by_year"].items():
            yearly = by_year.setdefault(year, {
                "folds": 0, "errors": {key: {"events": 0, "extra_tuples": 0} for key in KEYS},
            })
            yearly["folds"] += value["folds"]
            for key, error in value["errors"].items():
                yearly["errors"][key]["events"] += error["events"]
                yearly["errors"][key]["extra_tuples"] += error["extra_tuples"]
    record = {
        "schema": "lsr-iana-fold-joint-binding-sweep-v1",
        "purpose": "component-level typed-alternative diagnostic; not learned acquisition",
        "iana_version": tzdata.IANA_VERSION,
        "tzdata_package": importlib.metadata.version("tzdata"),
        "iana_source_archive_sha256": IANA_ARCHIVE_SHA256,
        "zone_tab_sha256": zone_tab_sha256,
        "tzdata_zi_sha256": hashlib.sha256((ROOT / "tzdata.zi").read_bytes()).hexdigest(),
        "tzdata_zi_sha256_note": "Compiled-file digest is distribution-specific; use release archive and zone.tab hashes for portable identity.",
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "zone_count": len(zones),
        "range_utc": ["1900-01-01", "2051-01-01-exclusive"],
        "transition_discovery": "TZif explicit transition table plus six-hour scan of the POSIX future-rule tail",
        "parallel_workers": workers,
        "totals": totals,
        "projection_join_errors": errors,
        "by_year": dict(sorted(by_year.items(), key=lambda item: int(item[0]))),
        "examples": [example for row in per_zone for example in row["examples"]][:30],
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": [
            "zone.tab represents the 418 listed canonical geographic zones, not every alias",
            "pre-1970 IANA historical data can be illustrative rather than complete",
            "one midpoint local reading is checked per backward transition",
            "numeric offset and fold distinguish alternatives in this constructed case by design",
        ],
    }
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite sweep output: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2), encoding="utf8")
    print(json.dumps({
        "result": str(out), "zones": len(zones), "workers": workers,
        "totals": totals, "projection_join_errors": errors,
        "elapsed_seconds": round(record["elapsed_seconds"], 2),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
