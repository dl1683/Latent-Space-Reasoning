"""E2E-0 public RFC lifecycle fixture and verified pinned paragraph opener.

The publication pattern follows NativeWorkspace. The derived paragraph index
is an exact rebuild control inspired by joint_corpus_v0, with no latent R.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from threading import Barrier
from time import monotonic, process_time
from urllib.request import urlopen


RFC_URL = "https://www.rfc-editor.org/rfc/rfc{}.txt"
SECTIONS = {
    "old-rule": (7234, b"4.4.", b"5."),
    "new-rule": (9111, b"4.4.", b"5."),
    "origin": (9110, b"4.3.1.", b"4.3.2."),
    "freshness": (7234, b"4.2.2.", b"4.2.3."),
    "post": (9110, b"9.3.3.", b"9.3.4."),
    "safe-methods": (9110, b"9.2.1.", b"9.2.2."),
    "stale-responses": (9111, b"4.2.4.", b"4.3."),
    "cache-overview": (9111, b"2.", b"3."),
}
NOTES = {
    "note-1": b"Fixture inventory: shelf 7. Collection status: draft.\n",
    "note-2": b"Fixture inventory: shelf 7. Collection status: catalogued.\n",
    "note-3": b"Fixture inventory: shelf 9. Collection status: catalogued.\n",
}
EVENTS = (
    ("G0", ("old-rule", "freshness", "note-1"), ()),
    ("G1", ("new-rule", "supersession", "origin", "post", "safe-methods", "stale-responses", "cache-overview"), ()),
    ("G2", (), ()),
    ("G3", ("note-2",), ()),
    ("G4", (), ("new-rule",)),
    ("G4a", ("note-3",), ()),
    ("G5", ("new-rule",), ()),
    ("G6", (), ("old-rule",)),
    ("G7", (), ("stale-responses",)),
    ("G8", ("old-rule", "stale-responses"), ()),
)
PARA_BREAK = re.compile(rb"\n(?:[ \t\r\f]*\n)+")
FORBIDDEN_PATH = re.compile(r"confirm|holdout|sealed|(?:^|[._-])secrets?(?:$|[._-])", re.I)


def digest(value):
    return sha256(value).hexdigest()


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def write(path, obj):
    with path.open("xb") as stream:
        stream.write(json_bytes(obj) + b"\n")


def checked(path):
    path = Path(path)
    resolved = path.resolve()
    if any(FORBIDDEN_PATH.search(piece) for p in (path, resolved) for piece in p.parts):
        raise ValueError("Excluded path")
    return resolved


def extract(raw, first, following):
    def offsets(label):
        return [m.start() for m in re.finditer(rb"(?m)^" + re.escape(label) + rb"[ \t]+[^\r\n]+", raw)]
    starts = offsets(first)
    if len(starts) != 1:
        raise ValueError(f"Non-unique section heading: {first!r}")
    ends = [end for end in offsets(following) if end > starts[0]]
    if not ends:
        raise ValueError(f"Missing next heading: {following!r}")
    start, end = starts[0], ends[0]
    # Keep exact internal page markers, removing only trailing whitespace.
    return start, start + len(raw[start:end].rstrip())


def collect_sources(directory):
    """Fetch exact ranges of public RFCs and keep only the declared sections."""
    directory = checked(directory)
    directory.mkdir(exist_ok=False)
    raw = {}
    for number in (7234, 9111, 9110):
        with urlopen(RFC_URL.format(number), timeout=30) as response:
            data = response.read(1024 * 1024 + 1)
            if not data or len(data) > 1024 * 1024:
                raise ValueError("Unexpected RFC size")
            raw[number] = data

    manifest = {}
    def store(key, body, source, url, start, source_sha):
        if not body or "\ufffd" in body.decode("utf-8"):
            raise ValueError("Incomplete UTF-8 source")
        with (directory / f"{key}.txt").open("xb") as stream:
            stream.write(body)
        manifest[key] = {
            "source": source, "url": url, "sha256": digest(body), "bytes": len(body),
            "upstream_sha256": source_sha, "upstream_range": [start, start + len(body)],
        }

    for key, (number, first, following) in SECTIONS.items():
        source = raw[number]
        start, end = extract(source, first, following)
        identifier = first.decode().rstrip(".")
        store(key, source[start:end], f"RFC {number} section {identifier}",
              f"https://www.rfc-editor.org/rfc/rfc{number}.html#section-{identifier}",
              start, digest(source))

    # Separate custody object: withdrawing §4.4 cannot erase the live header witness.
    source = raw[9111]
    header = re.search(rb"(?m)^Obsoletes:[ \t]+7234\b", source)
    if header is None or header.start() >= 1024:
        raise ValueError("Missing independent supersession witness")
    store("supersession", header.group(), "RFC 9111 publication header",
          "https://www.rfc-editor.org/rfc/rfc9111.html", header.start(), digest(source))
    for key, body in NOTES.items():
        store(key, body, "Synthetic fixture inventory notice", None, 0, digest(body))
    write(directory / "SOURCES.json", manifest)
    return manifest


class StaleParent(RuntimeError):
    pass


class UnavailableSource(LookupError):
    pass


class Workspace:
    def __init__(self, path, *, create=False):
        self.path = checked(path)
        if create:
            self.path.touch(exist_ok=False)
            with self._connect(write=True) as db:
                db.executescript("""
                    CREATE TABLE publication (
                        pin TEXT PRIMARY KEY,
                        generation INTEGER UNIQUE NOT NULL,
                        payload BLOB NOT NULL
                    );
                    CREATE TABLE object (sha TEXT PRIMARY KEY, body BLOB NOT NULL);
                    CREATE TABLE head (singleton INTEGER PRIMARY KEY CHECK(singleton=1), pin TEXT);
                    INSERT INTO head VALUES (1, NULL);
                """)
        elif not self.path.is_file():
            raise FileNotFoundError(self.path)

    def _connect(self, *, write=False):
        mode = "rw" if write else "ro"
        return closing(sqlite3.connect(f"{self.path.as_uri()}?mode={mode}", uri=True, timeout=15))

    @staticmethod
    def _head(db):
        return db.execute("SELECT pin FROM head WHERE singleton = 1").fetchone()[0]

    def head(self):
        with self._connect() as db:
            return self._head(db)

    def pin_at(self, generation):
        with self._connect() as db:
            row = db.execute("SELECT pin FROM publication WHERE generation = ?", (generation,)).fetchone()
            if row is None:
                raise LookupError(generation)
            return row[0]

    @staticmethod
    def _publication(db, pin):
        row = db.execute("SELECT payload FROM publication WHERE pin = ?", (pin,)).fetchone()
        if row is None:
            raise LookupError(pin)
        if digest(row[0]) != pin:
            raise ValueError("Publication digest mismatch")
        return json.loads(row[0])

    def publication(self, pin):
        with self._connect() as db:
            return self._publication(db, pin)

    @staticmethod
    def _object(db, sha):
        row = db.execute("SELECT body FROM object WHERE sha = ?", (sha,)).fetchone()
        if row is None or digest(row[0]) != sha:
            raise ValueError("Archive object unavailable or corrupt")
        return row[0]

    @classmethod
    def _store(cls, db, body):
        sha = digest(body)
        db.execute("INSERT OR IGNORE INTO object VALUES (?, ?)", (sha, body))
        if cls._object(db, sha) != body:
            raise ValueError("Archive content address collision")
        return sha

    @classmethod
    def _rebuild(cls, db, active):
        index = []
        for source_id, row in sorted(active.items()):
            body = cls._object(db, row["sha256"])
            cuts = list(PARA_BREAK.finditer(body))
            starts = [0, *(m.end() for m in cuts)]
            stops = [*(m.start() for m in cuts), len(body)]
            for start, stop in zip(starts, stops, strict=True):
                chunk = body[start:stop]
                offset = len(chunk) - len(chunk.lstrip())
                start += offset
                stop = start + len(chunk.strip())
                if start < stop:
                    index.append({"id": source_id, "start": start, "stop": stop,
                                  "sha256": digest(body[start:stop])})
        return json_bytes(index)

    def publish(self, expected, event, source_payloads=(), withdraw=()):
        """CAS over one history, with all writes and head advance in one transaction."""
        source_payloads, withdraw = tuple(source_payloads), tuple(withdraw)
        changed = {key for key, _, _ in source_payloads}
        removed = set(withdraw)
        if len(changed) != len(source_payloads) or len(removed) != len(withdraw) or changed & removed:
            raise ValueError("Overlapping or duplicate source IDs")
        with self._connect(write=True) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self._head(db) != expected:
                raise StaleParent(expected)
            parent = self._publication(db, expected) if expected else {
                "generation": -1, "active": {}, "unavailable": {},
            }
            active = dict(parent["active"])
            unavailable = dict(parent["unavailable"])
            for source_id in withdraw:
                unavailable[source_id] = {"source": active.pop(source_id), "last_pin": expected}
            for source_id, record, body in source_payloads:
                if len(body) != record["bytes"] or digest(body) != record["sha256"]:
                    raise ValueError(f"Wrong source bytes for {source_id}")
                body.decode("utf-8")
                self._store(db, body)
                active[source_id] = record
                unavailable.pop(source_id, None)

            index = self._rebuild(db, active)
            payload = {
                "generation": parent["generation"] + 1, "event": event, "parent": expected,
                "active": active, "unavailable": unavailable, "source_hash": digest(json_bytes(active)),
                "operator_hash": self._store(db, index), "operator": "exact-paragraph-rebuild-v0",
            }
            encoded = json_bytes(payload)
            pin = digest(encoded)
            db.execute("INSERT INTO publication VALUES (?, ?, ?)", (pin, payload["generation"], encoded))
            db.execute("UPDATE head SET pin = ? WHERE singleton = 1", (pin,))
        return pin

    def paragraphs(self, pin):
        with self._connect() as db:
            pub = self._publication(db, pin)
            return [dict(row, pin=pin) for row in json.loads(self._object(db, pub["operator_hash"]))]

    def open(self, pin, source_id, *, span=None):
        """Reopen an active source or a verified paragraph at exactly this pin."""
        with self._connect() as db:
            pub = self._publication(db, pin)
            row = pub["active"].get(source_id)
            if row is None:
                raise UnavailableSource(source_id)
            body = self._object(db, row["sha256"])
            if len(body) != row["bytes"]:
                raise ValueError("Source length mismatch")
            result = dict(row, id=source_id, pin=pin, text=body.decode("utf-8"))
            if span is not None:
                index = json.loads(self._object(db, pub["operator_hash"]))
                locator = {key: value for key, value in span.items() if key != "pin"}
                if span.get("pin") != pin or span.get("id") != source_id or locator not in index:
                    raise ValueError("Paragraph handle is outside this pin")
                start, stop = span["start"], span["stop"]
                part = body[start:stop]
                if digest(part) != span["sha256"]:
                    raise ValueError("Paragraph digest mismatch")
                result.update(source_sha256=row["sha256"], sha256=span["sha256"], start=start, stop=stop,
                              bytes=len(part), text=part.decode("utf-8"))
            return result


def _prepare_bundles(source_dir, manifest, names):
    objects = []
    for name in names:
        if name not in SECTIONS and name not in NOTES and name != "supersession":
            raise ValueError("Unexpected source ID")
        stable_id = "inventory-notice" if name in NOTES else name
        objects.append((stable_id, manifest[name], checked(source_dir / f"{name}.txt").read_bytes()))
    return tuple(objects)


def worker(directory):
    """Source-only subprocess consumes the frozen bundle. It has no question input."""
    started = monotonic()
    cpu_start = process_time()
    directory = checked(directory)
    freeze = json.loads((directory / "FREEZE.json").read_bytes())
    contract = freeze["contract"]
    if digest(json_bytes(contract)) != freeze["sha256"] or digest(Path(__file__).read_bytes()) != contract["code"]:
        raise ValueError("Freeze verification failed")
    source_dir = directory / "sources"
    manifest_path = source_dir / "SOURCES.json"
    manifest_bytes = manifest_path.read_bytes()
    if digest(manifest_bytes) != contract["source_manifest"]:
        raise ValueError("Source manifest digest mismatch")
    manifest = json.loads(manifest_bytes)
    ws = Workspace(directory / "publications.sqlite3", create=True)
    pins = []
    for label, changes, withdraw in contract["events"]:
        event_started, event_cpu_start = monotonic(), process_time()
        before = ws.head()
        pin = ws.publish(before, label, _prepare_bundles(source_dir, manifest, changes), withdraw)
        pub = ws.publication(pin)
        pins.append({"pin": pin, "label": label, "parent": before, "source_hash": pub["source_hash"],
                     "operator_hash": pub["operator_hash"], "active": sorted(pub["active"]),
                     "unavailable": sorted(pub["unavailable"]), "paragraphs": len(ws.paragraphs(pin)),
                     "wall_seconds": monotonic() - event_started,
                     "cpu_seconds": process_time() - event_cpu_start})
    write(directory / "receipt.json", {
        "freeze_sha256": freeze["sha256"], "pins": pins,
        "build_wall_seconds": monotonic() - started, "build_cpu_seconds": process_time() - cpu_start,
        "retained_database_bytes": ws.path.stat().st_size,
        "gpu_seconds": 0, "training_tokens": 0,
        "scope": "Lifecycle fixture only. No writer, grader, R, or latent ranking exercised.",
    })


def setup(directory):
    """Prepare a fresh external output directory, freeze, then publish source-only."""
    started = monotonic()
    directory = checked(directory)
    directory.mkdir(parents=True, exist_ok=False)
    collect_sources(directory / "sources")
    contract = {
        "code": digest(Path(__file__).read_bytes()),
        "source_manifest": digest((directory / "sources" / "SOURCES.json").read_bytes()),
        "events": EVENTS,
        "phase": "Stage 1a publication fixture, before question release",
    }
    write(directory / "FREEZE.json", {"contract": contract, "sha256": digest(json_bytes(contract))})
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(directory)],
                   check=True, cwd=directory / "sources", timeout=60)
    receipt = json.loads((directory / "receipt.json").read_bytes())
    write(directory / "setup_cost.json", {"total_wall_seconds": monotonic() - started,
                                        "publication_cpu_seconds": receipt["build_cpu_seconds"],
                                        "gpu_seconds": 0, "training_tokens": 0})
    return Workspace(directory / "publications.sqlite3"), receipt


def race(directory, source_dir):
    """Competing writers on an isolated history cannot affect experimental pins."""
    ws = Workspace(checked(directory / "race.sqlite3"), create=True)
    manifest = json.loads((source_dir / "SOURCES.json").read_bytes())
    parent = ws.publish(None, "race-parent", _prepare_bundles(source_dir, manifest, ("old-rule",)))
    barrier = Barrier(2)

    def attempt(number):
        barrier.wait(timeout=10)
        event = f"race-{number}"
        try:
            pin = ws.publish(parent, event, _prepare_bundles(source_dir, manifest, (f"note-{number}",)))
        except StaleParent:
            return {"event": event, "stale": True}
        return {"event": event, "stale": False, "pin": pin}

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, (1, 2)))
    return ws, outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args.directory)
    else:
        _, receipt = setup(args.directory)
        print(json.dumps(receipt))


if __name__ == "__main__":
    main()
