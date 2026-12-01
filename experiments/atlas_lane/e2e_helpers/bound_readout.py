"""E2E-0 helper: score R -> O paths without collapsing witness bindings.

Inputs must come from one pinned publication. Scores are supplied by the
caller (not probabilities); model compatibility, semantic admission, exact
source verification and answer grading remain the caller's responsibility.
No source text, model inference, persistent writes or evidence closure here.
"""
from dataclasses import dataclass
from math import isfinite
from numbers import Real


@dataclass(frozen=True)
class ClaimScore:
    witness: int
    head: int
    tail: int
    score: float


@dataclass(frozen=True)
class PathScore:
    witness: int
    head: int
    middle: int
    target: int
    score: float


@dataclass(frozen=True)
class Readout:
    paths: tuple[PathScore, ...]
    visits: int
    status: str


def _score(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("expected finite compatibility in [0, 1]")
    return float(value)


def _address(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative opaque integer address")
    return value


def bound_readout(seeds, claims, identity, *, max_visits=10000, max_paths=100):
    """Two bound transitions, then rank complete paths (never units).

    seeds: head-occurrence -> compatibility; claims: distinct ClaimScore rows;
    identity(tail): iterable of (target-occurrence, compatibility) rows, lazily
    computed in the same publication. Zero is a disabled route. No implicit
    reverse edge, self-edge, document join, or semantic equality is inferred.
    A caller may include a self-edge when appropriate. Work limits return
    partial candidates explicitly; scanned means this supplied universe only.
    """
    if type(max_visits) is not int or max_visits < 1 or type(max_paths) is not int or max_paths < 1:
        raise ValueError("positive integer limits required")
    seeds = {_address(k): _score(v) for k, v in seeds.items()}
    paths, witnesses, visits = [], set(), 0

    def finish(status):
        ordered = sorted(paths, key=lambda p: (-p.score, p.witness, p.head, p.middle, p.target))
        if status == "scanned" and len(ordered) > max_paths:
            status = "path_limit"
        return Readout(tuple(ordered[:max_paths]), visits, status)

    for claim in claims:
        if visits == max_visits:
            return finish("work_limit")
        visits += 1
        w, a, b = map(_address, (claim.witness, claim.head, claim.tail))
        if w in witnesses:
            raise ValueError("duplicate witness row address")
        witnesses.add(w)
        # Step 1: retain the exact head/claim/tail binding.
        first = seeds.get(a, 0.0) * _score(claim.score)
        if not first:
            continue
        seen = set()
        for c, compatibility in identity(b):
            if visits == max_visits:
                return finish("work_limit")
            visits += 1
            c = _address(c)
            if c in seen:
                raise ValueError("duplicate target in identity row")
            seen.add(c)
            # Step 2: the identity scorer is called on THIS tail, not its unit.
            second = first * _score(compatibility)
            if second:
                paths.append(PathScore(w, a, b, c, second))
    return finish("scanned")


if __name__ == "__main__":
    import unittest

    class Tests(unittest.TestCase):
        def test_competing_claims_and_direction(self):
            rows = [ClaimScore(0, 1, 2, .5), ClaimScore(1, 1, 2, .75),
                    ClaimScore(2, 2, 1, 1), ClaimScore(3, 1, 3, 1)]
            # Tail 3 shares a hypothetical document with tail 2, not its identity.
            links = {2: [(4, .8)], 3: []}
            out = bound_readout({1: 1}, rows, links.__getitem__)
            self.assertEqual([(p.witness, p.target) for p in out.paths], [(1, 4), (0, 4)])
            self.assertAlmostEqual(out.paths[0].score, .6)
            self.assertAlmostEqual(out.paths[1].score, .4)

        def test_off_sham_restore(self):
            seed = {1: 1}
            rows = [ClaimScore(0, 1, 2, 1)]
            links = {2: [(4, 1)], 3: []}
            read = lambda r: bound_readout(seed, r, links.__getitem__)
            on = read(rows)
            self.assertEqual(len(on.paths), 1)
            self.assertFalse(read([]).paths)
            self.assertFalse(read([ClaimScore(0, 1, 3, 1)]).paths)
            self.assertEqual(on, read(rows))

        def test_limits_and_bad_scores(self):
            rows = [ClaimScore(0, 1, 2, 1)]
            links = lambda _: [(4, .5), (5, 1)]
            self.assertEqual(bound_readout({1: 1}, rows, links, max_visits=2).status, "work_limit")
            top = bound_readout({1: 1}, rows, links, max_paths=1)
            self.assertEqual((top.status, top.paths[0].target), ("path_limit", 5))
            for bad in (-.5, float("nan"), 1.1):
                with self.assertRaises(ValueError):
                    bound_readout({1: 1}, [ClaimScore(0, 1, 2, bad)], links)
            with self.assertRaises(ValueError):
                bound_readout({1: 1}, rows + rows, links)

    unittest.main()
