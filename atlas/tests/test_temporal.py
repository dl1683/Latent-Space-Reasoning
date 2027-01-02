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


STEADY = "steady movement without rapid reversals"


def given(moved):
    """A track of 24 fps for which the displacement of each part, `(pairs, parts, 2)`, is already known."""
    track, at = temporal.DenseTrack(), times(24, 10)
    track.moves, track.frames = list(zip(at, at[1:], moved)), len(moved) + 1
    return track


def test_a_part_that_moves_steadily_is_found_beside_parts_that_stay():
    """Its displacement never changes, so no part swings at all: that must not make it the first part, which stays and is not asked for."""
    texture = lambda x: np.round(128 + 40 * np.cos(np.pi * x / 8) + 40 * np.cos(np.pi * (ROWS - 35.5) / 12))
    track = temporal.DenseTrack((3, 6, 4, 8))
    assert np.flatnonzero(track.inside).tolist() == [5]
    for k in range(25):
        picture = texture(COLUMNS)
        picture[24:48] = texture(COLUMNS - k)[24:48]
        track.add(int(k * 1000 / 24), picture.astype(np.float32))
    found = track.result()
    assert without_gaps(track)[1]["displacement_px"] == 0.0  # the first part, as it was
    assert found["displacement_px"] >= 0.9 and found["oscillation"] == found["reversals_per_s"] == 0.0
    assert temporal.dense_signal(found) == STEADY


@pytest.mark.parametrize("step, expected", [(1.0, STEADY), (0.2, None), (0.0, None)])
def test_steady_movement_is_told_wherever_it_is(step, expected):
    for tile in range(16):
        moved = np.zeros((24, 16, 2))
        moved[:, tile, 0] = step
        found = given(moved).result()
        assert (found["displacement_px"], found["oscillation"], found["reversals_per_s"]) == (step, 0.0, 0.0)
        assert temporal.dense_signal(found) == expected


def test_a_part_that_swings_goes_before_one_that_moves_further():
    moved = np.zeros((24, 16, 2))
    moved[:, 3, 0], moved[::2, 9, 0], moved[1::2, 9, 0] = 3, 1, -1
    found = given(moved).result()
    assert found["displacement_px"] == 1.0 and found["oscillation"] > 3
    assert temporal.dense_signal(found).startswith("rapid back-and-forth movement")


def test_a_part_that_barely_moves_does_not_hide_one_that_moves_steadily():
    """One part moves by a pixel from picture to picture. The part beside it moves by one pixel once, which is a swing, but too little to tell."""
    texture = lambda x: np.round(128 + 40 * np.cos(np.pi * x / 8) + 40 * np.cos(np.pi * (ROWS - 35.5) / 12))
    track = temporal.DenseTrack((3, 6, 4, 12))
    assert np.flatnonzero(track.inside).tolist() == [5, 6]
    for k in range(25):
        picture = texture(COLUMNS)
        picture[24:48, :64], picture[24:48, 64:] = texture(COLUMNS - k)[24:48, :64], texture(COLUMNS + (k >= 12))[24:48, 64:]
        track.add(int(k * 1000 / 24), picture.astype(np.float32))
    before, found = without_gaps(track)[1], track.result()
    assert before["displacement_px"] == pytest.approx(0.2, abs=0.02) and temporal.dense_signal(before) is None
    assert found["displacement_px"] >= 0.9 and found["oscillation"] == found["reversals_per_s"] == 0.0
    assert temporal.dense_signal(found) == STEADY


@pytest.mark.parametrize("swings, drifts, expected", [
    (0.001, 1.0, 1.0), (0.1, 1.0, 1.0), (0.249, 1.0, 1.0),  # too little to tell
    (0.8, 1.0, 0.8),  # enough, so it goes first
    (0.1, 0.2, 0.1),  # neither is enough: as before
])
def test_a_part_that_swings_goes_first_only_if_it_moves_enough(swings, drifts, expected):
    moved = np.zeros((24, 16, 2))
    moved[::2, 3, 0], moved[1::2, 3, 0], moved[:, 9, 0] = swings, -swings, drifts
    track = given(moved)
    found, before = track.result(), without_gaps(track)[1]
    assert found["displacement_px"] == expected and before["displacement_px"] == swings
    assert (found == before) == (expected == swings)


def test_where_one_part_swings_most_the_whole_result_is_as_before():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        moved = rng.normal(0, rng.uniform(0.05, 2, (1, 16, 1)), (int(rng.integers(3, 30)), 16, 2)) + rng.normal(0, 1, (1, 16, 2))
        power = (moved ** 2).sum(axis=(0, 2))
        priority = (np.diff(moved, axis=0) ** 2).sum(axis=(0, 2)) / (1.0 + power) * np.sqrt(power)
        assert (priority == priority.max()).sum() == 1
        track = given(moved)
        assert track.result() == without_gaps(track)[1]


def filmed(plan):
    """The rows of a video of four pictures a second, of which each letter of `plan` is one: in `a` a block swings to and fro before a
    background that stays, in `s` the last picture stays, in `p` the camera moves by 5 pixels from picture to picture, in `c` every
    picture is a new scene, and in `n` only the first, which then stays."""
    texture = lambda x: 128 + 40 * np.sin(0.55 * x + 0.21 * ROWS) + 35 * np.sin(0.47 * ROWS - 0.33 * x)
    track, chance, picture = temporal.VisualTrack(0), np.random.default_rng(0), None
    for k in range(4 * len(plan)):
        if (kind := plan[k // 4]) == "a":
            light = texture(COLUMNS)
            light[24:72, 32:96] = texture(COLUMNS - 3 * (k % 2))[24:72, 32:96]
            picture = np.repeat(light[..., None], 3, axis=2).astype(np.uint8)
        elif kind == "p":
            picture = np.repeat(texture(COLUMNS - 5 * k)[..., None], 3, axis=2).astype(np.uint8)
        elif kind == "c" or kind == "n" and k % 4 == 0:
            picture = np.kron(chance.integers(0, 256, (12, 16, 3)), np.ones((8, 8, 1))).astype(np.uint8)
        assert track.wants(250 * k) == (True, k % 2 == 0)
        track.add(250 * k, picture, None if k % 2 else picture)
    rows = temporal.empty_rows(0, 1000 * len(plan))
    track.fill(rows)
    # A second of nothing but cuts counts as one with movement, but how much is unknown, and its grid is empty.
    assert (rows["flags"] & temporal.FLAG_MOTION_VALID != 0).all()
    known = np.isfinite(rows["visual_features"][:, temporal.V["comp_motion_mean"]])
    assert (known == [kind != "c" for kind in plan]).all() and not rows["motion_grid"][~known].any()
    assert (rows["flags"][~known] & temporal.FLAG_SHOT_BOUNDARY != 0).all()
    return rows


def local(rows, i, j):
    return [text for text in temporal.describe(rows, i, j)[0] if text.startswith("localized motion")]


@pytest.mark.parametrize("plan, i, expected", [
    ("aaaaaaaaaa" "ccc", 10, []),  # unknown is not less
    ("aaaaaaaaaa" "caca", 10, ["localized motion present"]),  # as much as before, wherever it is known
    ("cacccacccc" "aaa", 10, ["localized motion present"]),  # and not more than before
    ("cccccccccc" "aaa", 10, ["localized motion present"]),  # nothing to compare with
    ("aaaaaaaaaa" "sss", 10, ["localized motion decreased"]),  # known to be none
    ("asssssssss" "aaa", 10, ["localized motion increased"]),
])
def test_movement_in_seconds_of_nothing_but_cuts_is_unknown_and_not_none(plan, i, expected):
    rows = filmed(plan)
    assert local(rows, i, len(plan)) == expected
    if plan[i] == "s":
        assert (rows["visual_features"][i:, temporal.V["comp_motion_mean"]] == 0).all()
        assert not (rows["flags"][i:] & temporal.FLAG_SHOT_BOUNDARY).any()


@pytest.mark.parametrize("query, where", [("", ""), ("fidgeting on the left", " in the left part")])
@pytest.mark.parametrize("plan, i, j, heard, base", [
    ("aaaaaaaaaa" "sss", 10, 13, "decreased", (0, 10_000)),
    ("asssssssss" "aaa", 10, 13, "increased", (0, 10_000)),
    ("aaaaaaaaaaaaa", 10, 13, "present", (0, 10_000)),
    ("aaa" "ssssssssss", 0, 3, "higher than right after", (3000, 13_000)),
])
def test_without_cuts_all_that_is_told_is_as_before(plan, i, j, heard, base, query, where):
    rows = filmed(plan)
    assert not (rows["flags"] & temporal.FLAG_SHOT_BOUNDARY).any()
    told = temporal.describe(rows, i, j, temporal.parse_temporal_query(query) if query else None)
    assert told == ((f"localized motion {heard}{where}",), base)


@pytest.mark.parametrize("plan, i, cuts, expected", [
    ("aaaaaaaaaa" "caca", 10, 4, False),  # a second right after a cut begins with one
    ("aaaaaaaaaa" "n", 10, 1, False),  # one cut, and then nothing moves
    ("aaaaaaaaaa" "ns", 10, 1, False),
    ("pppppppppp" "ppp", 10, 0, True),
    ("aaaaaaaaaa" "nppp", 10, 2, True),  # a cut does not hide a camera that then moves
])
def test_a_cut_is_not_a_moving_camera(plan, i, cuts, expected):
    rows = filmed(plan)
    raw, left = (rows["visual_features"][i:, temporal.V[name]].astype(float) * 255 for name in ("raw_motion_mean", "comp_motion_mean"))
    assert np.nanmean(raw) >= 6 and np.nanmean(left) <= np.nanmean(raw) / 3  # all seconds together look like one
    assert (rows["flags"][i:] & temporal.FLAG_SHOT_BOUNDARY != 0).sum() == cuts
    assert ("whole picture moved, as with a moving camera" in temporal.describe(rows, i, len(plan))[0]) == expected


def test_cohort_measures_have_physical_floors_and_respect_sentinels_and_short_clips():
    const = temporal.empty_rows(0, 120_000)
    const["flags"] = (temporal.FLAG_APPEARANCE_VALID | temporal.FLAG_MOTION_VALID
                      | temporal.FLAG_COMP_VALID | temporal.FLAG_ACOUSTIC_VALID)
    const["visual_features"], const["visual_features"][:, 7:] = 0.2, 0.0
    const["acoustic_features"] = 0.5
    const["acoustic_features"][:, temporal.A["log_rms"]] = -32.0
    const["acoustic_features"][:, temporal.A["pitch_median"]] = 130.0
    const["acoustic_features"][:, temporal.A["pitch_disp"]] = 1.2
    cm = temporal._measures(const, None)
    for key in ("visual_step", "luma_jump", "color_jump", "jitter", "camera_flow",
                "pitch_shift", "timbre_shift", "hesitation", "av_diverge"):
        assert float(cm[key][0].max()) == 0.0, key
    for n_sec in (2, 13):
        short = const[:n_sec].copy()
        short["flags"] ^= temporal.FLAG_ACOUSTIC_VALID
        short["acoustic_features"] = np.nan
        assert all(np.isfinite(v).all() for v, _ in temporal._measures(short, None).values())
        assert len(temporal.rank_windows(short, temporal.parse_temporal_query("slides; pitch; defensive"), 2)) == 1

    sent = const[:30].copy()
    sent["acoustic_features"][:, temporal.A["log_rms"]] = -56.0
    sent["acoustic_features"][:15, temporal.A["pitch_median"]] = temporal.UNDEFINED
    sent["acoustic_features"][15:, temporal.A["pitch_median"]] = 260.0
    sent["acoustic_features"][15:, temporal.A["voicing_conf"]] = 0.30
    sm = temporal._measures(sent, None, ("loud", "true_silence", "pitch_shift"))
    assert (sm["loud"][0] > 0).all() and (sm["true_silence"][0] > 0.5).all() and float(sm["pitch_shift"][0].max()) == 0.0

    turns = const[:75].copy()
    turns["acoustic_features"][:25, temporal.A["pitch_median"]] = 115.0
    turns["acoustic_features"][25:, temporal.A["pitch_median"]] = 215.0
    turns["acoustic_features"][58, temporal.A["pitch_median"]] = 310.0
    ps = temporal._measures(turns, None, ("pitch_shift",))["pitch_shift"][0]
    assert float(ps[5:20].max()) == 0.0 and float(ps[43:55].max()) == 0.0 and ps[25] > 0.4 and ps[58] > 0.4

    deck, cam = const[:40].copy(), const[:40].copy()
    for arr, bg in ((deck, 0.002), (cam, 0.05)):
        arr["visual_features"][:, temporal.V["raw_motion_mean"]] = bg
        arr["visual_features"][20, temporal.V["raw_motion_peak"]] = 0.12
    assert temporal._measures(deck, None, ("visual_step",))["visual_step"][0][20] > 0.4
    assert float(temporal._measures(cam, None, ("visual_step",))["visual_step"][0][20]) == 0.0
    assert "localized screen update without full scene cut" in temporal.describe(deck, 18, 23)[0]


def test_faceted_queries_overview_dense_threshold_and_physical_descriptions():
    import re

    assert temporal.parse_temporal_query("no sound at all").weights == {"true_silence": 1.0}
    assert temporal.parse_temporal_query("flickers between bright and dark").concepts == ("flicker",)
    multi = temporal.parse_temporal_query("pitch shift; slide changes; silence")
    assert multi.concepts == ("pitch", "slides", "silence")
    assert multi.weights == {"pitch_var": 1.0, "visual_step": 1.0, "true_silence": 1.0}
    assert temporal.parse_temporal_query("multiple slide transitions").weights == {"cut_cluster": 1.0}
    assert temporal.dense_signal({"displacement_px": 0.4, "oscillation": 1.2, "reversals_per_s": 1.4}).startswith("rapid")
    assert temporal.dense_signal({"displacement_px": 0.4, "oscillation": 1.2, "reversals_per_s": 1.3}) is None

    rows = temporal.empty_rows(0, 60_000)
    rows["flags"] = (temporal.FLAG_APPEARANCE_VALID | temporal.FLAG_MOTION_VALID
                     | temporal.FLAG_COMP_VALID | temporal.FLAG_ACOUSTIC_VALID)
    rows["visual_features"], rows["visual_features"][:, 7:] = 0.15, 0.001
    rows["acoustic_features"] = 0.3
    rows["acoustic_features"][:, temporal.A["log_rms"]] = -30.0
    rows["acoustic_features"][:, temporal.A["pitch_median"]] = 140.0
    rows["acoustic_features"][:, temporal.A["pitch_disp"]] = 1.5
    rows["visual_features"][10, temporal.V["raw_motion_peak"]] = 0.18
    rows["acoustic_features"][30:35, temporal.A["pitch_median"]] = 240.0
    rows["acoustic_features"][30:35, temporal.A["pitch_disp"]] = 5.0
    rows["acoustic_features"][48:53, temporal.A["onset_rate"]] = 4.5
    overview = temporal.salient_overview(rows, k=4)
    assert 1 <= len(overview) <= 4 and [w.start_ms for w in overview] == sorted(w.start_ms for w in overview)
    banned = re.compile(r"nervous|anxi|defensive|emotion|lying|angry|hesitat|stress|pauses?\s+became|speech|speaker", re.I)
    for q in ("defensive speaker", "pitch shift", "hesitation and pauses", "slide update", "silent visual change"):
        for w in temporal.rank_windows(rows, temporal.parse_temporal_query(q), 3):
            assert not any(banned.search(s) for s in w.signals), (q, w.signals)

    long_clip = temporal.empty_rows(0, 1_200_000)
    long_clip["flags"], long_clip["visual_features"] = temporal.FLAG_APPEARANCE_VALID, 0.0
    for idx in range(15):
        long_clip["visual_features"][50 * idx:50 * idx + 15, temporal.V["brightness"]] = 1.0
    for idx in range(5):
        long_clip["visual_features"][800 + 50 * idx:805 + 50 * idx, temporal.V["brightness"]] = 0.05
    assert len(temporal.rank_windows(long_clip, temporal.parse_temporal_query("bright"), k=20)) == 20


def test_visual_only_description_does_not_claim_stable_volume_on_attenuation():
    """Regression for Issue #6 (#8274701634): one-sided log_rms cohort misses drops, so
    describe() must not claim acoustic level stayed near baseline during a measured drop."""
    rows = temporal.empty_rows(0, 120_000)
    rows["flags"] = (temporal.FLAG_APPEARANCE_VALID | temporal.FLAG_MOTION_VALID
                     | temporal.FLAG_COMP_VALID | temporal.FLAG_ACOUSTIC_VALID)
    rows["visual_features"] = 0.0
    rows["visual_features"][:, temporal.V["brightness"]] = 0.4
    rows["visual_features"][:, temporal.V["raw_motion_mean"]] = 0.002
    rows["visual_features"][60, temporal.V["raw_motion_peak"]] = 0.25
    rows["visual_features"][60, temporal.V["brightness"]] = 0.9
    rows["acoustic_features"] = 0.0
    rows["acoustic_features"][:, temporal.A["log_rms"]] = -25.0
    rows["acoustic_features"][60:65, temporal.A["log_rms"]] = -52.0  # -27 dB drop

    cm = temporal._measures(rows, None, ("visual_only", "av_coupled"))
    assert float(cm["visual_only"][0][60]) >= 0.45
    assert float(cm["av_coupled"][0][60]) == 0.0
    signals, _ = temporal.describe(rows, 58, 63)
    assert "visual change without detected acoustic rise" in signals
    assert all("stayed near baseline" not in s or "acoustic level" not in s for s in signals)


def test_av_coupled_brief_vs_sustained_rank_windows_baseline():
    """Characterizes real rank_windows() pooling trade-off for av_coupled (Issue #6 #8276894695):
    mean pooling currently stays default because adding av_coupled to IMPULSE globally trades off
    sustained synchrony containment for brief impulse recall."""
    rows = temporal.empty_rows(0, 120_000)
    rows["flags"] = (temporal.FLAG_APPEARANCE_VALID | temporal.FLAG_MOTION_VALID
                     | temporal.FLAG_COMP_VALID | temporal.FLAG_ACOUSTIC_VALID)
    rows["visual_features"] = 0.0
    rows["visual_features"][:, temporal.V["brightness"]] = 0.3
    rows["visual_features"][:, temporal.V["raw_motion_mean"]] = 0.002
    rows["acoustic_features"] = 0.0
    rows["acoustic_features"][:, temporal.A["log_rms"]] = -35.0
    # Brief 1s strong coupled spike at s=24 vs sustained 20s moderate coupled segment at s=80..100
    rows["visual_features"][24, temporal.V["raw_motion_peak"]] = 0.30
    rows["acoustic_features"][24, temporal.A["log_rms"]] = -8.0
    rows["visual_features"][80:100, temporal.V["raw_motion_peak"]] = 0.14
    rows["acoustic_features"][80:100, temporal.A["log_rms"]] = -20.0

    q = temporal.TemporalQuery(weights={"av_coupled": 1.0})
    assert "av_coupled" not in temporal.IMPULSE  # owner decision: do not add globally
    wins = temporal.rank_windows(rows, q, k=2)
    assert len(wins) == 2
    # Mean pooling surfaces the sustained region inside top-2 results.
    assert any(80_000 <= w.start_ms and w.end_ms <= 100_000 for w in wins)
