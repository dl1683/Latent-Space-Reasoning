"""Model-free Linux memory evidence for the ordinary gate; never authorizes it.

Run: python experiments/memory/visible_memory_preflight.py
Self-test: python experiments/memory/visible_memory_preflight.py --self-test
Exit 0 means only the visible memory floor was observed; 2 means stop.
A namespace can hide ancestor limits. The host operator must separately
confirm all applicable limits, backend, custody, watchdog and authorization.
"""

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import tempfile

FLOOR = 12 * 2**30


def _unescape(value):
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), value)


def _number(value):
    value = value.strip()
    if not value.isascii() or not value.isdecimal():
        raise ValueError("invalid memory counter")
    return int(value)


def visible_group(membership, mountinfo):
    """Map the unified membership to an unambiguous visible cgroup2 mount."""
    paths = [line[3:] for line in membership.splitlines() if line.startswith("0::")]
    if len(paths) != 1:
        raise ValueError("unified cgroup membership unavailable")
    raw = paths[0]
    group = PurePosixPath(raw)
    if not group.is_absolute() or ".." in group.parts or raw.endswith(" (deleted)"):
        raise ValueError("unusable cgroup membership")
    matches = set()
    for line in mountinfo.splitlines():
        before, sep, after = line.partition(" - ")
        fields = before.split()
        if not sep or len(fields) < 6 or after.split()[0:1] != ["cgroup2"]:
            continue
        root, point = map(_unescape, fields[3:5])
        mount_root = PurePosixPath(root)
        if group.is_relative_to(mount_root):
            matches.add((Path(point), group.relative_to(mount_root)))
    if len(matches) != 1:
        raise ValueError("cgroup2 mount mapping missing or ambiguous")
    point, relative = matches.pop()
    return point, point / relative


def snapshot(meminfo, root, leaf):
    """A point-in-time bound, not a reservation or continuous guarantee."""
    available = [line.split() for line in meminfo.splitlines() if line.startswith("MemAvailable:")]
    if len(available) != 1 or len(available[0]) != 3 or available[0][2] != "kB":
        raise ValueError("host MemAvailable unavailable")
    host = 1024 * _number(available[0][1])
    root, leaf = root.resolve(), leaf.resolve()
    if not leaf.is_relative_to(root):
        raise ValueError("membership outside visible mount")
    rows = []
    current = leaf
    while True:
        maximum = current / "memory.max"
        usage = current / "memory.current"
        # The actual unified hierarchy root has no memory controller files.
        # A visible namespace root might hide physical ancestors; never
        # treat their absence as proof that there are no further limits.
        if current == root and not maximum.exists() and not usage.exists():
            rows.append({"path": str(current), "limit_bytes": None, "usage_bytes": None,
                         "headroom_bytes": None, "root_counters_absent": True})
        else:
            raw = maximum.read_text().strip()
            limit = None if raw == "max" else _number(raw)
            used = _number(usage.read_text())
            rows.append({"path": str(current), "limit_bytes": limit, "usage_bytes": used,
                         "headroom_bytes": None if limit is None else max(0, limit - used)})
        if current == root:
            break
        current = current.parent
    bound = min([host] + [row["headroom_bytes"] for row in rows if row["headroom_bytes"] is not None])
    return {"host_available_bytes": host, "visible_cgroups": rows,
            "visible_headroom_upper_bound_bytes": bound, "required_bytes": FLOOR,
            "visible_floor_met": bound >= FLOOR, "authorization": False,
            "hidden_ancestors_checked": False}


def self_test():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        leaf = root / "parent" / "leaf"
        leaf.mkdir(parents=True)
        def set_counters(path, limit, used):
            (path / "memory.max").write_text(str(limit))
            (path / "memory.current").write_text(str(used))
        gib = 2**30
        host = "MemAvailable: 33554432 kB\n"
        set_counters(root, "max", gib)
        set_counters(leaf.parent, 16*gib, 6*gib)
        set_counters(leaf, 24*gib, gib)
        assert snapshot(host, root, leaf)["visible_headroom_upper_bound_bytes"] == 10*gib
        assert not snapshot(host, root, leaf)["visible_floor_met"]
        set_counters(leaf.parent, 16*gib, 2*gib)
        assert snapshot(host, root, leaf)["visible_floor_met"]
        assert snapshot("MemAvailable: 1024 kB\n", root, leaf)["visible_headroom_upper_bound_bytes"] == 2**20
        set_counters(leaf.parent, gib, 2*gib)
        assert snapshot(host, root, leaf)["visible_headroom_upper_bound_bytes"] == 0
        (leaf / "memory.current").unlink()
        try:
            snapshot(host, root, leaf)
        except OSError:
            pass
        else:
            raise AssertionError("missing counter was not refused")
        mount = f"1 0 0:1 /parent {root} ro - cgroup2 cgroup2 rw"
        assert visible_group("0::/parent/leaf\n", mount) == (root, root / "leaf")
        try:
            visible_group("0::/other\n", mount)
        except ValueError:
            pass
        else:
            raise AssertionError("unmapped membership was not refused")
        set_counters(leaf, "max", gib)
        (root / "memory.max").unlink()
        (root / "memory.current").unlink()
        assert snapshot(host, root, leaf)["visible_cgroups"][-1]["root_counters_absent"]
    print("8 model-free checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    try:
        root, leaf = visible_group(Path("/proc/self/cgroup").read_text(),
                                   Path("/proc/self/mountinfo").read_text())
        result = snapshot(Path("/proc/meminfo").read_text(), root, leaf)
    except (OSError, ValueError) as error:
        result = {"visible_floor_met": False, "error": str(error), "authorization": False}
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result["visible_floor_met"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
