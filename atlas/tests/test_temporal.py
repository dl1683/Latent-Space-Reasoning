"""Which pictures a closer look at a video takes, and whether the movement it then measures is the movement that was there."""
import numpy as np
import pytest

from atlas import temporal

FILM = 24_000 / 1001  # 23.976
ROWS, COLUMNS = np.mgrid[:temporal.TINY[0], :temporal.TINY[1]].astype(np.float32)
FLAT = np.zeros(temporal.TINY, np.float32)


def times(fps, seconds=10, origin=0):
    """When the pictures are shown, cut to whole milliseconds."""
    return [origin + int(k * 1000 / fps) for k in range(round(fps * seconds))]


def taken(at, picture=lambda t: FLAT):
    track, kept = temporal.DenseTrack(), []
    for t in at:
        if track.wants(t):
            track.add(t, picture(t))
            kept.append(t)
    assert track.result()["frames"] == len(kept)
    return track, kept


def shaking(hz, origin=0):
    """A textured block that swings to and fro before a background that stays."""
    texture = lambda x: 128 + 40 * np.sin(0.55 * x + 0.21 * ROWS) + 35 * np.sin(0.47 * ROWS - 0.33 * x)

    def picture(t):
        out = texture(COLUMNS)
        out[24:72, 32:96] = texture(COLUMNS - 1.4 * np.sin(2 * np.pi * hz * (t - origin) / 1000 + 0.4))[24:72, 32:96]
        return out.astype(np.float32)
    return picture


@pytest.fixture
def unmeasured(monkeypatch):
    """Only which pictures are taken matters."""
    monkeypatch.setattr(temporal, "block_shifts", lambda a, b: (np.zeros((16, 2)), np.zeros(16, bool)))


# Ten seconds of 60 fps end at 9983 ms, which is nearest to the tick at 10 s: hence one more.
@pytest.mark.parametrize("fps, frames", [(FILM, 240), (24, 240), (25, 240), (30, 240), (60, 241)])
@pytest.mark.parametrize("origin", [0, 1, 17_500])
def test_a_closer_look_takes_24_pictures_a_second_wherever_it_begins(unmeasured, fps, frames, origin):
    at = times(fps, origin=origin)
    track, kept = taken(at)
    assert len(kept) == frames and (fps > 24 or kept == at)
    assert [(a, b) for a, b, _ in track.moves] == list(zip(kept, kept[1:]))  # the times are those of the pictures, not of the ticks


def test_asking_changes_nothing_and_time_never_runs_backwards(unmeasured):
    track = temporal.DenseTrack()
    assert track.wants(500) and track.wants(9000) and track.origin_ms is track.last_bucket is None
    track.add(500, FLAT)
    assert [track.wants(t) for t in (541, 541, 520, 500, 400)] == [True, True, False, False, False]
    assert (track.origin_ms, track.last_bucket) == (500, 0)


def test_uneven_times_and_gaps(unmeasured):
    wobble = np.random.default_rng(0).integers(-8, 9, 240)
    at = [max(0, t + int(w)) for t, w in zip(times(24), wobble)]
    assert taken(at)[1] == at  # less than half a tick either way
    gap = temporal.DENSE_GAP_MS
    track, kept = taken(at := [0, 41, 83, 83 + gap, 84 + 2 * gap, 125 + 2 * gap])
    assert kept == at
    assert [(a, b) for a, b, _ in track.moves] == [(0, 41), (41, 83), (83, 83 + gap), (84 + 2 * gap, 125 + 2 * gap)]  # not across the longer one
    assert track.result()["covered_ms"] == 83 + gap + 41


@pytest.mark.parametrize("fps, hz, origin", [(24, 8, 0), (24, 10, 0), (24, 10, 17_500), (FILM, 10, 1), (60, 10, 0)])
def test_rapid_movement_is_measured_at_its_true_rate(fps, hz, origin):
    """With every third picture of 24 fps left out, 10 Hz looked like 12 reversals a second, and 8 Hz like an oscillation of 4."""
    found = taken(times(fps, 5, origin), shaking(hz, origin))[0].result()
    assert found["reversals_per_s"] == pytest.approx(2 * hz, abs=0.5)
    assert found["oscillation"] == pytest.approx(4 * np.sin(np.pi * hz / 24) ** 2, rel=0.05)
    assert temporal.dense_signal(found) == f"rapid back-and-forth movement, about {found['reversals_per_s']:.0f} reversals per second"


def stepping(steps, gaps=(), pan=1):
    """What is measured of a block that moves by `steps` pixels, from picture to picture, against a background that moves by `pan`.
    `gaps` are the times in ms before some of the pictures, by index, and otherwise those of 24 fps."""
    at = np.cumsum([0] + [dict(gaps).get(k, 42 if k % 3 else 41) for k in range(1, len(steps) + 1)]).tolist()
    place = dict(zip(at, np.cumsum([0.0, *steps])))
    texture = lambda x: 128 + 40 * np.sin(0.55 * x + 0.21 * ROWS) + 35 * np.sin(0.47 * ROWS - 0.33 * x)

    def picture(t):
        out = texture(COLUMNS - pan * at.index(t))
        out[24:72, 32:96] = texture(COLUMNS - pan * at.index(t) - place[t])[24:72, 32:96]
        return out.astype(np.float32)
    track, kept = taken(at, picture)
    assert kept == at
    return track


def turns(track):
    found = track.result()
    return found["reversals_per_s"] * found["covered_ms"] / 1000


def without_gaps(track):
    """The whole result as it was before gaps were told apart, when signs were compared across them."""
    moved, seconds = np.array([m for *_, m in track.moves]), sum(b - a for a, b, _ in track.moves) / 1000
    power = (moved ** 2).sum(axis=(0, 2))
    swing = (np.diff(moved, axis=0) ** 2).sum(axis=(0, 2)) / (1.0 + power)
    at = int((swing * np.sqrt(power)).argmax())
    path = moved[:, at, int((moved[:, at] ** 2).sum(axis=0).argmax())]
    signs = np.sign(path[np.abs(path) >= 0.25])
    return path, {"frames": track.frames, "pairs": len(moved), "covered_ms": round(seconds * 1000), "oscillation": round(float(swing[at]), 3),
                  "reversals_per_s": round(float((np.diff(signs) != 0).sum() / seconds), 2),
                  "displacement_px": round(float(np.sqrt(power[at] / len(moved))), 3)}


@pytest.mark.parametrize("gap, expected", [(250, 1), (251, 0), (300, 0)])
def test_a_turn_is_not_counted_across_a_gap(gap, expected):
    """Steady one way, then steady the other way: it was seen to turn only if the pictures on both sides were compared."""
    track = stepping([1] * 6 + [-1] * 6, {7: gap})
    assert len(track.moves) == 11 + expected
    assert turns(track) == pytest.approx(expected, abs=0.01)
    assert expected or track.result()["reversals_per_s"] == 0.0


def test_turns_on_either_side_of_a_gap_are_counted():
    assert turns(stepping([1] * 4 + [-1] * 4 + [1] * 4 + [-1] * 4, {9: 300})) == pytest.approx(2, abs=0.01)


def test_a_turn_through_small_movement_is_counted():
    track = stepping([1, 1, 1, 0.1, 0.1, -1, -1, -1])
    small = np.abs(without_gaps(track)[0][3:5])
    assert ((0 < small) & (small < 0.25)).all()
    assert turns(track) == pytest.approx(1, abs=0.01)


@pytest.mark.parametrize("pan", [0, 1])  # small movement is measured as none at all, or as a little
@pytest.mark.parametrize("seed", range(3))
def test_without_gaps_the_whole_result_is_as_before(seed, pan):
    steps = np.random.default_rng(seed).choice([-1.2, -1, -0.1, 0, 0.1, 1, 1.2], 48)
    track = stepping(steps, pan=pan)
    path, before = without_gaps(track)
    small = np.abs(path[np.abs(path) < 0.25])
    assert small.size and (small > 0).any() == bool(pan) and before["reversals_per_s"] > 0
    assert track.result() == before
