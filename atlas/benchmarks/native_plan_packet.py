"""A source-free description of legal read continuations for a pinned host inventory."""
from dataclasses import dataclass
from itertools import permutations
import json

from atlas.benchmarks.portable_pointers import _extend


def _encode(value):
    return json.dumps(value, separators=(",", ":")).encode("ascii")


@dataclass(frozen=True)
class Packet:
    original: tuple
    baseline: tuple
    branches: tuple
    costs: tuple

    def __post_init__(self):
        ids = set()
        for plan in (self.original, self.baseline):
            if not 1 <= len(plan) <= 8 or len(set(plan)) != len(plan):
                raise ValueError("invalid plan")
            ids.update(plan)
        if self.original[:4] != self.baseline[:4] or len(self.branches) != len(self.prefix):
            raise ValueError("inconsistent protected reads")
        for row in self.branches:
            if len(row) > 32 or len(set(row)) != len(row) or set(row).intersection(self.prefix):
                raise ValueError("invalid branch")
            ids.update(row)
        if any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("invalid position")
        if (tuple(i for i, _ in self.costs) != tuple(sorted(ids))
                or any(type(i) is not int or type(n) is not int or n <= 0 for i, n in self.costs)):
            raise ValueError("inconsistent source sizes")
        if self.budget > 4096:
            raise ValueError("excessive byte cap")

    @property
    def prefix(self):
        return self.original[:4]

    @property
    def budget(self):
        sizes = dict(self.costs)
        return sum(sizes[i] for i in self.baseline)

    @classmethod
    def build(cls, original, baseline, sizes, neighbors, *, depth=32):
        if type(depth) is not int or not 0 <= depth <= 32:
            raise ValueError("invalid branch depth")
        prefix = original[:4]
        rows = tuple(tuple(j for j in neighbors(i) if j not in prefix)[:depth] for i in prefix)
        ids = sorted(set(original).union(baseline, *rows))
        return cls(tuple(original), tuple(baseline), rows, tuple((i, sizes[i]) for i in ids))

    def encode(self):
        return _encode(dict(v=1, original=self.original, baseline=self.baseline,
                            branches=self.branches, costs=self.costs))

    @classmethod
    def decode(cls, blob):
        obj = json.loads(blob)
        if obj["v"] != 1:
            raise ValueError("unknown packet version")
        result = cls(tuple(obj["original"]), tuple(obj["baseline"]),
                     tuple(map(tuple, obj["branches"])), tuple(map(tuple, obj["costs"])))
        if result.encode() != blob:
            raise ValueError("noncanonical packet")
        return result

    def resolve(self, action):
        """Resolve 'base', [] or one/two destination IDs. Reject impossible requests."""
        if action == "base":
            return self.baseline
        if (not isinstance(action, (tuple, list)) or len(action) > 2
                or any(type(i) is not int for i in action) or len(set(action)) != len(action)):
            raise ValueError("expected at most two distinct destinations")
        if not any(all(i in row for i, row in zip(action, rows))
                   for rows in permutations(self.branches, len(action))):
            raise ValueError("no distinct supporting branches")
        sizes = dict(self.costs)
        proposed = self.prefix + tuple(action)
        if len(proposed) > len(self.baseline) or sum(sizes[i] for i in proposed) > self.budget:
            raise ValueError("unaffordable destinations")
        return tuple(_extend(self.original, sizes, lambda i: (i,), action, 4,
                             self.budget, len(self.baseline)))

    def expand(self, pointers):
        from atlas.benchmarks.native_plan_menu import build_menu
        if any(i >= len(pointers) or pointers[i].byte_end - pointers[i].byte_start != n
               for i, n in self.costs):
            raise ValueError("source costs disagree with inventory")
        rows = dict(zip(self.prefix, self.branches))
        return build_menu(pointers, self.original, self.baseline, rows.__getitem__)

    def action_for(self, plan):
        """Convert a chosen menu order to a minimal action without opening sources."""
        plan = tuple(plan)
        if any(type(i) is not int for i in plan):
            raise ValueError("expected integer source positions")
        if plan == self.baseline:
            return "base"
        for count in range(3):
            action = list(plan[len(self.prefix):len(self.prefix)+count])
            try:
                if self.resolve(action) == plan:
                    return action
            except ValueError:
                continue
        raise ValueError("plan does not belong to this request")


def measure(menu, original, sizes, table, target):
    """Check transport, then report only sizes and coverage flags."""
    baseline = menu.plans[0]
    row = dict(flat_bytes=len(_encode([p[4:] for p in menu.plans])))
    for depth in (0, 1, 2, 4, 8, 16, 32):
        blob = Packet.build(original, baseline, sizes, table.neighbors, depth=depth).encode()
        received = Packet.decode(blob)
        restored = received.expand(menu.pointers)
        if depth == 32 and restored.plans != menu.plans:
            raise ValueError("changed full menu")
        row[f"d{depth}_bytes"] = len(blob)
        row[f"d{depth}_plans"] = len(restored.plans)
        row[f"d{depth}_bound"] = int(any(target.issubset(p) for p in restored.plans))
    return row
