"""Private per-bank checkpoints and deferred scoring for the fixed 8B comparison.

No launcher. The caller owns exclusive admission and a separate output
directory for each approved run. Never retry an interrupted bank implicitly.
"""
from hashlib import sha256
import json
import os
from pathlib import Path

from atlas.benchmarks.native_multimodal_eval import QUERY, grade_bank, validate_traces
from atlas.benchmarks.native_multimodal_panel import REVISION, _csv, panel


def _digest(value):
    return sha256(json.dumps(value, allow_nan=False, sort_keys=True,
                             separators=(",", ":")).encode()).hexdigest()


def _publish(path, data):
    """Single writer. A partial write leaves a visible stop marker."""
    temp = path.with_suffix(".partial")
    if path.exists():
        raise FileExistsError(path)
    with temp.open("x", encoding="utf-8") as out:
        json.dump(dict(data=data, checksum=_digest(data)), out, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    # Atomic create without replacing another writer's completed result.
    os.link(temp, path)
    temp.unlink()


class Collection:
    def __init__(self, folder, dataset, images, *, run_id):
        self.folder = Path(folder)
        if not run_id or not self.folder.is_dir():
            raise ValueError("expected a dedicated private run folder and run ID")
        self.banks = list(panel(dataset, images))
        self.jobs = []
        self.keys = []
        for hidden, (pin, ids, records, cases) in zip(_csv("hidden"), self.banks, strict=True):
            if hidden["bank"] != pin["bank"]:
                raise ValueError("title banks misaligned")
            questions = tuple(q for q, _, _ in cases)
            self.jobs.append((pin, hidden, ids, records, questions))
            self.keys.append(_digest([run_id, REVISION, QUERY, pin, hidden, ids, questions]))

    def _path(self, index):
        return self.folder / (self.jobs[index][0]["bank"] + ".json")

    def _validate(self, index, data):
        pin, _, ids, records, questions = self.jobs[index]
        if data["key"] != self.keys[index]:
            raise ValueError("checkpoint identity mismatch")
        validate_traces(data["result"], pin, ids, records, questions)

    def _load(self, index):
        envelope = json.loads(self._path(index).read_text(encoding="utf-8"))
        data = envelope["data"]
        if _digest(data) != envelope["checksum"]:
            raise ValueError("damaged checkpoint")
        self._validate(index, data)
        return data

    def next_index(self):
        """Check for a contiguous completed prefix without reading support labels."""
        files = set(self.folder.iterdir())
        for i in range(len(self.jobs)):
            if self._path(i) not in files:
                if files:
                    raise ValueError("interrupted bank, gap or unexpected files")
                return i
            self._load(i)
            files.remove(self._path(i))
        if files:
            raise ValueError("unexpected files in completed run")
        return len(self.jobs)

    def begin(self, index):
        if self.next_index() != index:
            raise ValueError("unexpected bank")
        with self._path(index).with_suffix(".started").open("x") as stream:
            stream.write(self.keys[index])
            stream.flush()
            os.fsync(stream.fileno())
        return self.jobs[index]

    def finish(self, index, result, telemetry):
        path = self._path(index)
        marker = path.with_suffix(".started")
        if marker.read_text() != self.keys[index]:
            raise ValueError("wrong run")
        data = dict(key=self.keys[index], result=result, telemetry=telemetry)
        self._validate(index, data)
        _publish(path, data)
        self._load(index)
        marker.unlink()

    def grade(self):
        if self.next_index() != len(self.jobs):
            raise ValueError("incomplete panel")
        return [row for i, bank in enumerate(self.banks)
                for row in grade_bank(self._load(i)["result"], *bank)]
