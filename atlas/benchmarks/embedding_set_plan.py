"""Greedy joint evidence planning on a binary source map.

Use request.allocate_joint(bank) on the original hybrid MapSession or
supply a local scoring callback as in embedding_map_session.md. Keep the
same frozen candidate pool, first affordable lead, call cap and byte cap.
Each selected span is scored at selection time, before any source opens.
The planner sees only candidate metadata and the bank's sign codes.

X contains unit sign vectors for candidate sources. Each span inherits its
source's row. Let K = I + X X.T and b_i = sqrt(K_ii * value_i), where the
value is the hybrid final score or a reader estimate. For set S define

    F(S) = b[S].T @ inverse(K[S,S]) @ b[S]

Each singleton has exactly its supplied utility. EvidenceState tracks the
Schur complement and residual signal after every inclusion. For candidate
i the exact change in F is residual_i squared divided by the conditional
diagonal. Choose the best affordable gain greedily. This is a heuristic
for evidence coverage, with no guarantee of optimal selection or factual
accuracy. Conditioning can increase a score and is not a hard duplicate
filter. The unit diagonal penalty keeps duplicate rows nonsingular.

Replay compare(bank, request, paths) as in embedding_budget_plan on the
restored 6606-source map. Pass the per-question trace.opened dictionaries
to embedding_hybrid_controls.assess using prefixes of two, four and eight
reads. Static ignores all interactions. Lead updates only once. Joint
updates after every selection. Shifted assigns sign rows to different
candidates by rolling half the shortlist length, preserving the original
singleton utilities. No generation, new embedding calls or labels at
planning time. These are reused TRAIN questions.

                      Prose /560                  Code /160
                Two   Four  Full  W/L vs base    Two   Four  Full
    Base        237    402   466       -         123    142   151
    Static      237    402   466       -         123    142   151
    Lead        267    412   465     9/10        115    129   146
    Joint       267    411   456    12/22        115    124   141
    Shifted     229    384   453    10/23        121    136   150

Static matched every original read sequence. Joint changed 524 prose
sets and used 4226 reads / 1468131 bytes vs 4197 / 1465330 for base.
On the 380 prose cases without a direct support heading link, Joint
completed 217 vs 183 at two reads but 319 vs 328 at eight. At eight
it tied Shifted on these cases with 14 wins and 14 losses. On code
Joint won one and lost eleven against base. Independent vectors with
explicit links previously achieved 470 prose and 148 code completions.

Lead and Joint necessarily match through read two. Only the first
update accounts for their early gain. Later updates lost nine net prose
sets vs Lead. Source similarity can penalize genuinely complementary
passages on the same topic. These results do not establish a benefit
from repeated conditioning. Keep the original plan as default and use
this as an experimental control for reader estimates.
"""
import numpy as np

from atlas.benchmarks.embedding_budget_plan import BudgetPlan
from atlas.benchmarks.embedding_source_map import BinaryRows
from atlas.benchmarks.verified_opens import OpenLedger


class EvidenceState:
    """Incremental marginal values for candidates in a single original ranking."""

    def __init__(self, rows, values):
        x = np.asarray(rows, dtype=np.float64)
        prior = np.asarray(values, dtype=np.float64)
        if (x.ndim != 2 or prior.shape != (len(x),) or not np.isfinite(x).all()
                or not np.isfinite(prior).all() or (prior < 0).any()):
            raise ValueError("invalid rows or utilities")
        self._kernel = x @ x.T + np.eye(len(x))
        self._signal = np.sqrt(prior * self._kernel.diagonal())
        if not np.isfinite(self._signal).all():
            raise ValueError("row or utility magnitude too large")
        self._selected = np.zeros(len(x), dtype=bool)

    def gains(self):
        gains = self._signal ** 2 / np.where(self._selected, 1., self._kernel.diagonal())
        gains[self._selected] = 0.
        return gains

    def include(self, index):
        if type(index) is not int or not 0 <= index < len(self._signal) or self._selected[index]:
            raise ValueError("expected a new candidate index")
        column = self._kernel[:, index].copy()
        pivot = column[index]
        self._signal -= column * (self._signal[index] / pivot)
        self._kernel -= np.outer(column, column) / pivot
        self._selected[index] = True


def plan(bank, request, *, mode="joint", values=None):
    """Choose the highest affordable marginal gain at each step. Keep the lead."""
    if mode not in ("joint", "lead", "shifted", "static"):
        raise ValueError("unknown planning mode")
    if bank._binding is not request.preview._binding or not isinstance(bank.table, BinaryRows):
        raise ValueError("expected this binary map generation")
    report = request.describe()
    meta = report["candidates"]
    pointers = tuple(row[0] for row in request.preview._details)
    if values is None:
        if any(r["final_score"] is None for r in meta):
            raise ValueError("supply values for a map-only request")
        values = [r["final_score"] for r in meta]
    values = np.asarray(values, dtype=np.float64)
    ids = [bank._source_pos[p.source_id] for p in pointers]
    x = np.unpackbits(bank.table.codes[ids], axis=1).astype(np.float64) * 2 - 1
    x /= np.sqrt(x.shape[1])
    if mode == "shifted":
        x = np.roll(x, len(x) // 2, axis=0)
    state = EvidenceState(x, values)
    sizes = np.array([r["size"] for r in meta])
    left = report["max_bytes"]
    remaining = np.ones(len(meta), dtype=bool)
    order = []
    utilities = np.zeros(len(meta))
    for step in range(min(len(meta), report["max_calls"])):
        valid = remaining & (sizes <= left)
        if step:
            valid &= values > 0
        if not valid.any():
            break
        gain = state.gains() if step and mode != "static" else values
        i = int(np.argmax(np.where(valid, gain, -np.inf))) if step else int(np.flatnonzero(valid)[0])
        if step and gain[i] <= 0:
            break
        utilities[i] = gain[i]
        order.append(pointers[i])
        remaining[i] = False
        left -= sizes[i]
        if mode in ("joint", "shifted") or (mode == "lead" and step == 0):
            state.include(i)
    bank._binding.validate()
    return BudgetPlan(request, tuple(order), tuple(map(float, utilities)))


def compare(bank, request, paths):
    traces = {}
    for name in ("base", "static", "lead", "joint", "shifted"):
        selection = request if name == "base" else plan(bank, request, mode=name)
        ledger = OpenLedger(paths, request.preview.max_calls, request.preview.max_bytes)
        pairs, trace = selection.record(ledger)
        if ledger.verified != len(pairs) or trace.opened[:1] != traces.get("base", trace).opened[:1]:
            raise RuntimeError("expected verified reads with one fixed lead")
        traces[name] = trace
    if traces["static"].opened != traces["base"].opened:
        raise RuntimeError("static values did not reproduce the original ranking")
    return traces
