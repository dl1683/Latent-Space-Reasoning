"""What can be seen and heard in each second of a video, as one flat row of numbers, and the files those rows are kept in.

A row only measures: brightness, movement, loudness, pitch and how they change together. It never says who moves or why.
Every group of measurements has a validity flag. Where a group was not measured its numbers are NaN and its flag is off, so
that a second nobody could decode is never mistaken for a still or silent one. In a group that was measured every number is
finite: one that is undefined there, such as the pitch of a sound without one, is `UNDEFINED`, which none of them can really be
(for `av_lag_peak`, `LAG_UNDEFINED`).

Decoding is the caller's: this takes small pictures and mono sound. It needs only NumPy.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import mmap
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

import numpy as np

from . import chunk
from .extract import canonical_json

SCHEMA, ROW_MS, GRID = "atlas.video.v1", 1000, (12, 16)
(FLAG_APPEARANCE_VALID, FLAG_MOTION_VALID, FLAG_COMP_VALID, FLAG_COMP_UNCERTAIN, FLAG_ACOUSTIC_VALID, FLAG_CROSS_MODAL_VALID,
 FLAG_SHOT_BOUNDARY, FLAG_GAP) = (1 << n for n in range(8))
# FLAG_COMP_VALID: the movement of the camera was established for at least one pair of pictures, and `motion_grid` is of such
# pairs only. FLAG_COMP_UNCERTAIN: for some pair it was not. If there was no other, the two were compared without a shift, and
# what the camera did may be in the grid. FLAG_GAP: a stream was to have something in this second, and some of it could not be read.

VISUAL_FEATURES = ("brightness", "contrast", "saturation", "color_diversity", "color_change", "sharpness", "shot_change",
                   "raw_motion_mean", "raw_motion_peak", "comp_motion_mean", "comp_motion_peak", "active_cell_frac")
# In this order, all of the sound alone and none of words: the mean level in dB and how much it varies; the shares of the second
# that sound and that are pauses; the usual seconds between onsets; the pitch in Hz and how far it strays, in semitones; how fast
# the spectrum changes; peaks of loudness per second of sound; onsets per second; how long it sounds at a time; how periodic it is.
ACOUSTIC_FEATURES = ("log_rms", "rms_var", "activity_frac", "pause_density", "cadence", "pitch_median", "pitch_disp",
                     "spectral_flux", "acoustic_peak_rate", "onset_rate", "active_run_mean", "voicing_conf")
CROSS_MODAL_FEATURES = ("motion_z", "audio_z", "av_coincidence", "av_lag_peak")
SAMPLE_COUNTS = ("appearance_frames", "motion_frames", "audio_frames", "comp_valid_frames")
TEMPORAL_ROW_V1 = np.dtype([
    ("start_ms", "<u4"), ("duration_ms", "<u2"), ("flags", "<u2"), ("motion_grid", "u1", GRID),
    ("visual_features", "<f2", (len(VISUAL_FEATURES),)), ("acoustic_features", "<f2", (len(ACOUSTIC_FEATURES),)),
    ("cross_modal_features", "<f2", (len(CROSS_MODAL_FEATURES),)), ("sample_counts", "<u2", (len(SAMPLE_COUNTS),))])
UNDEFINED, LAG_UNDEFINED = -1.0, -9.0
V = {name: i for i, name in enumerate(VISUAL_FEATURES)}
A = {name: i for i, name in enumerate(ACOUSTIC_FEATURES)}

# Pictures. The first of every `MOTION_MS` is compared with the one before it, the first of every `LOOK_MS` is looked at for
# itself. Both are chosen by their time alone, so where a video is cut into tasks changes nothing.
LOOK_MS, LOOK_EDGE, MOTION_MS, TINY, MAX_PAIR_MS = 500, 256, 250, (96, 128), 2000
MAX_SHIFT = TINY[0] // 4, TINY[1] // 4
TILES, TEXTURE_MIN, TILES_MIN, SPREAD_MIN, STILL_MAX, SUPPORT_MIN = (4, 4), 3.0, 4, 3, 2.5, 0.6
AGREE_MIN = 0.65  # the share of the textured tiles that must agree on what the camera did: half of a new picture is no agreement
GRID_GAIN, ACTIVE_LEVEL, WIDE_LEVEL, CUT_MIN = 4.0, 6.0, 12.0, 0.2  # of 255 levels, but for the last
# A new slide may keep its colors and its margins: it is a cut too if so much is left in so much of the picture, brightness taken out.
STRUCTURAL_CUT_MIN, STRUCTURAL_CUT_WIDE = 30.0, 0.25
# Sound.
RATE, FRAME, HOP, PER_ROW = 16_000, 512, 160, 100
CONTEXT_ROWS, AHEAD = 9, 30  # seconds before a row, and frames after it, that its loudness and pauses are judged by
BELOW_LOUD, QUIETEST, LOUDEST = 25.0, -60.0, -30.0
PAUSE, FLICKER, ONSET_ROWS = 20, 3, 5
PITCH_HZ, VOICED_MIN, VOICED_FRAMES = (70, 400), 0.6, 5
# Both together.
BASE_MIN, BASE_MAX, Z_MAX, MOTION_FLOOR, SOUND_FLOOR, LAG_MAX = 10, 20, 8.0, 0.01, 1.5, 3
# A lag is told only if every one from -`LAG_MAX` to `LAG_MAX` could be judged by so many seconds, and the best agrees so well. With
# fewer, or less, one is found in about every fourth stretch of movement and sound that have nothing to do with each other.
LAG_MIN_PAIRS, LAG_MIN_R = 15, 0.70
RESAMPLING = "swr:fltp:mono:16000"
# How far the times of its packets may stray from the count of samples; beyond that there is a hole. And how much may be missing
# where a stream begins or ends, for a codec pads its first and its last frame.
JITTER_S, EDGE_S = 0.02, 0.2

FOLDER, MAX_ROWS = "temporal_shards", 6 * 3600
JOIN_MS, JOIN_AT = 600_000, 20  # shards are joined up to this length, once so many short ones follow one another
_HEX64 = re.compile(r"[0-9a-f]{64}")
_OWNED = re.compile(r"[0-9a-f]{32}\.npy(?:\.tmp\.[0-9a-f]{32})?")  # the only files in the folder that are ever touched


class TemporalError(ValueError):
    """A shard that is not exactly what it should be. `reason` is a stable machine-readable code."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def temporal_spec() -> str:
    """Identifies everything a row depends on. Rows of another specification are measured again."""
    layout = [SCHEMA, [[name, str(kind[0])] for name, kind in TEMPORAL_ROW_V1.fields.items()], VISUAL_FEATURES,
              ACOUSTIC_FEATURES, CROSS_MODAL_FEATURES, SAMPLE_COUNTS, ROW_MS]
    pictures = [LOOK_MS, LOOK_EDGE, MOTION_MS, TINY, MAX_PAIR_MS, MAX_SHIFT, TILES, TEXTURE_MIN, TILES_MIN, SPREAD_MIN,
                STILL_MAX, SUPPORT_MIN, AGREE_MIN, GRID_GAIN, ACTIVE_LEVEL, WIDE_LEVEL, CUT_MIN, STRUCTURAL_CUT_MIN,
                STRUCTURAL_CUT_WIDE, "explicit_presentation_v1", "structural_cut_v1"]
    sound = [RATE, FRAME, HOP, CONTEXT_ROWS, AHEAD, BELOW_LOUD, QUIETEST, LOUDEST, PAUSE, FLICKER, ONSET_ROWS, PITCH_HZ,
             VOICED_MIN, VOICED_FRAMES, RESAMPLING, JITTER_S, EDGE_S, UNDEFINED]
    both = ["joint", BASE_MIN, BASE_MAX, Z_MAX, MOTION_FLOOR, SOUND_FLOOR, LAG_MAX, LAG_UNDEFINED,
            {"lag_min_pairs": LAG_MIN_PAIRS, "lag_min_r": LAG_MIN_R}]
    return "temporal.v1:" + hashlib.sha256(canonical_json([layout, pictures, sound, both])).hexdigest()[:16]


def empty_rows(start_ms: int, end_ms: int) -> np.ndarray:
    """One row for every second from `start_ms`, which begins one, to `end_ms`. Nothing is measured yet, and all say so."""
    rows = np.zeros(-(-(end_ms - start_ms) // ROW_MS), TEMPORAL_ROW_V1)
    rows["start_ms"] = np.arange(start_ms, end_ms, ROW_MS)
    rows["duration_ms"] = np.minimum(end_ms - rows["start_ms"].astype(np.int64), ROW_MS)
    for name in ("visual_features", "acoustic_features", "cross_modal_features"):
        rows[name] = np.nan
    return rows


# --- Pictures ----------------------------------------------------------------------------------------------------------
def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.299, 0.587, 0.114], np.float32)


def _colors(rgb: np.ndarray) -> np.ndarray:
    """The shares of 64 coarse colors."""
    coarse = (rgb >> 6).reshape(-1, 3) @ np.array([16, 4, 1], np.uint8)
    return np.bincount(coarse, minlength=64) / coarse.size


def _apart(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).sum() / 2)


def _cells(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The mean of each of `shape` equal parts of a tiny picture."""
    return values.reshape(shape[0], TINY[0] // shape[0], shape[1], TINY[1] // shape[1]).mean(axis=(1, 3))


def shifted(image: np.ndarray, dx: float, dy: float) -> tuple[np.ndarray, np.ndarray]:
    """`image` moved right by `dx` and down by `dy`, and which of its pixels were inside the original."""
    def along(size: int, by: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        at = np.arange(size, dtype=np.float32) - np.float32(by)
        low = np.clip(np.floor(at), 0, size - 1).astype(np.intp)
        return low, np.minimum(low + 1, size - 1), np.clip(at - low, 0, 1), (at >= 0) & (at <= size - 1)

    (y0, y1, fy, in_y), (x0, x1, fx, in_x) = along(image.shape[0], dy), along(image.shape[1], dx)
    rows = image[y0] * (1 - fy)[:, None] + image[y1] * fy[:, None]
    return rows[:, x0] * (1 - fx) + rows[:, x1] * fx, in_y[:, None] & in_x


_WINDOW = np.outer(np.hanning(TINY[0]), np.hanning(TINY[1])).astype(np.float32)


def _shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """The `(dx, dy)` by which most of `a` moved to become `b`: the peak of their phase correlation, then the place near
    it, to a quarter of a pixel, that leaves the least difference."""
    cross = np.fft.rfft2((b - b.mean()) * _WINDOW) * np.conj(np.fft.rfft2((a - a.mean()) * _WINDOW))
    surface = np.fft.irfft2(cross / np.sqrt(np.abs(cross) + 1e-6), s=TINY)
    reach = [np.r_[0:most + 1, size - most:size] for most, size in zip(MAX_SHIFT, TINY)]
    near = surface[np.ix_(*reach)]
    y, x = np.unravel_index(int(near.argmax()), near.shape)
    dy, dx = (float(r[i] - size if r[i] > size // 2 else r[i]) for r, i, size in zip(reach, (y, x), TINY))

    def left(dx: float, dy: float) -> float:
        moved, inside = shifted(a, dx, dy)
        apart = (b - moved)[inside]
        return float(np.abs(apart - apart.mean()).mean())

    best = left(dx, dy)
    for step in (0.5, 0.25):
        tried = [(left(dx + i * step, dy + j * step), dx + i * step, dy + j * step)
                 for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
        if min(tried)[0] < best - 1e-3:
            best, dx, dy = min(tried)
    return dx, dy


class Pair(NamedTuple):
    """How two successive tiny pictures differ, in levels of brightness. `raw` is what differs in each cell of the grid, and
    `left` what still does once the shift and the change in brightness of the whole picture are taken out."""
    raw: np.ndarray
    left: np.ndarray
    shift: tuple[float, float]
    sure: bool  # is the shift, or that there is none, established by most parts of the picture that have any texture
    whole: bool  # could every cell be compared; those that a moving camera has only just uncovered cannot


def compare(a: np.ndarray, b: np.ndarray) -> Pair:
    """Compare the brightness of two tiny pictures. A shift counts only if most textured parts of the picture agree on it, and
    they lie all over it, so that one moving thing is not taken for the camera."""
    def rest(dx: float, dy: float) -> tuple[np.ndarray, np.ndarray]:
        moved, inside = shifted(a, dx, dy)
        apart = b - moved
        return np.where(inside, np.abs(apart - np.median(apart[inside])), 0.0), inside

    raw, still = np.abs(b - a), rest(0.0, 0.0)[0]
    textured = np.sqrt(np.maximum(_cells(a * a, TILES) - _cells(a, TILES) ** 2, 0)) >= TEXTURE_MIN
    dx, dy = _shift(a, b) if raw.max() > 1 else (0.0, 0.0)
    enough = textured.sum() >= TILES_MIN and min(textured.any(axis=0).sum(), textured.any(axis=1).sum()) >= SPREAD_MIN
    unmoved = _cells(still, TILES)
    if enough and (dx or dy):
        moved, inside = rest(dx, dy)
        seen = _cells(inside.astype(np.float32), TILES)
        after = _cells(moved, TILES) / np.maximum(seen, 1e-6)
        judged = textured & (seen >= 0.25) & (unmoved > 1.0)
        agree = judged & (after < SUPPORT_MIN * unmoved)
        if judged.sum() >= TILES_MIN and agree.sum() >= AGREE_MIN * textured.sum():
            share = _cells(inside.astype(np.float32), GRID)
            left = np.where(share >= 0.25, _cells(moved, GRID) / np.maximum(share, 1e-6), 0.0)
            return Pair(_cells(raw, GRID), left, (dx, dy), True, bool((share >= 0.25).all()))
    sure = enough and (unmoved[textured] <= STILL_MAX).mean() >= AGREE_MIN
    return Pair(_cells(raw, GRID), _cells(still, GRID), (0.0, 0.0), bool(sure), True)


class VisualTrack:
    """Collects the pictures of a part of a video, in the order of their time, and then fills its rows. Those from up to
    `MAX_PAIR_MS` before it are only compared with. Holds no picture but the last tiny one."""

    def __init__(self, start_ms: int):
        self.start_ms, self.cell, self.look_cell = start_ms, -1, -1
        self.tiny: tuple[int, np.ndarray, np.ndarray] | None = None
        self.look: tuple[int, np.ndarray] | None = None
        self.looks: dict[int, list[list[float]]] = {}  # row -> the measurements of each picture
        self.pairs: dict[int, list[tuple[Pair, float, bool]]] = {}  # row -> (pair, how much of a cut it is, whether it is one)

    def wants(self, t_ms: int) -> tuple[bool, bool]:
        """Whether a picture shown at `t_ms` is to be compared, and whether it is to be looked at."""
        return t_ms // MOTION_MS != self.cell, t_ms // LOOK_MS != self.look_cell

    def add(self, t_ms: int, tiny: np.ndarray, look: np.ndarray | None) -> None:
        """`tiny` is the RGB picture squeezed into `TINY`; `look`, if it is wanted, the one with a longest edge of `LOOK_EDGE`."""
        row = (t_ms - self.start_ms) // ROW_MS
        light, colors = _luma(tiny), _colors(tiny)
        if self.tiny is not None and t_ms - self.tiny[0] <= MAX_PAIR_MS and row >= 0:
            pair = compare(self.tiny[1], light)
            wide = float((pair.raw >= WIDE_LEVEL).mean())
            score = _apart(self.tiny[2], colors) * wide
            structural = (wide >= STRUCTURAL_CUT_WIDE and float((pair.left >= WIDE_LEVEL).mean()) >= STRUCTURAL_CUT_WIDE
                          and float(pair.left.mean()) >= STRUCTURAL_CUT_MIN)
            cut = not pair.sure and ((wide >= 0.5 and score >= CUT_MIN) or structural)
            self.pairs.setdefault(row, []).append((pair, score, cut))
        self.cell, self.tiny = t_ms // MOTION_MS, (t_ms, light, colors)
        if look is None:
            return
        light, colors = _luma(look) / 255, _colors(look)
        if row >= 0:
            shares = colors[colors > 0]
            edges = (light[1:-1, 1:-1] * 4 - light[:-2, 1:-1] - light[2:, 1:-1] - light[1:-1, :-2] - light[1:-1, 2:]
                     if min(light.shape) > 2 else np.zeros(1))
            change = _apart(self.look[1], colors) if self.look and t_ms - self.look[0] <= MAX_PAIR_MS else np.nan
            self.looks.setdefault(row, []).append([
                light.mean(), light.std(), (look.max(axis=2) - look.min(axis=2)).mean() / 255,
                -(shares * np.log(shares)).sum() / np.log(64), change, edges.var()])
        self.look_cell, self.look = t_ms // LOOK_MS, (t_ms, colors)

    def fill(self, rows: np.ndarray) -> None:
        for row, looks in self.looks.items():
            if row < len(rows):
                seen = np.array(looks)
                rows["visual_features"][row, :6] = seen.mean(axis=0)
                changes = seen[:, V["color_change"]]
                rows["visual_features"][row, V["color_change"]] = UNDEFINED if np.isnan(changes).all() else np.nanmax(changes)
                rows["sample_counts"][row, 0] = len(looks)
                rows["flags"][row] |= FLAG_APPEARANCE_VALID
        for row, pairs in self.pairs.items():
            if row >= len(rows):
                continue
            sure = [p for p, _, _ in pairs if p.sure]
            used = sure or [p for p, _, cut in pairs if not cut]
            out, raw = rows["visual_features"][row], np.array([p.raw for p, _, _ in pairs])
            out[V["shot_change"]] = max(score for _, score, _ in pairs)
            out[V["raw_motion_mean"]], out[V["raw_motion_peak"]] = raw.mean() / 255, raw.max() / 255
            if used:
                left = np.array([p.left for p in used])
                peak = left.max(axis=0)
                rows["motion_grid"][row] = np.minimum(np.rint(peak * GRID_GAIN), 255)
                out[V["comp_motion_mean"]], out[V["comp_motion_peak"]] = left.mean() / 255, peak.max() / 255
                out[V["active_cell_frac"]] = (peak >= ACTIVE_LEVEL).mean()
            rows["sample_counts"][row, 1], rows["sample_counts"][row, 3] = len(pairs), len(sure)
            rows["flags"][row] |= FLAG_MOTION_VALID | (FLAG_COMP_VALID if sure else 0) | (
                FLAG_SHOT_BOUNDARY if any(cut for _, _, cut in pairs) else 0) | (
                0 if len(sure) == len(pairs) and all(p.whole for p in sure) else FLAG_COMP_UNCERTAIN)


# --- Sound -------------------------------------------------------------------------------------------------------------
def _runs(on: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.view(np.int8), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _pitch(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`(Hz, how periodic from 0 to 1)` of each frame: the shortest lag that is nearly the best one."""
    x = x - x.mean(axis=1, keepdims=True)
    low, high = RATE // PITCH_HZ[1], RATE // PITCH_HZ[0]
    lags = np.arange(low - 1, high + 2)
    spectrum = np.fft.rfft(x, 2 * FRAME, axis=1)
    alike = np.fft.irfft(spectrum.real ** 2 + spectrum.imag ** 2, axis=1)[:, lags]
    energy = np.concatenate([np.zeros((len(x), 1)), np.cumsum(x.astype(np.float64) ** 2, axis=1)], axis=1)
    alike = alike / np.sqrt(energy[:, FRAME - lags] * (energy[:, -1:] - energy[:, lags]) + 1e-12)
    middle = alike[:, 1:-1]
    tops = (middle >= alike[:, :-2]) & (middle >= alike[:, 2:]) & (middle >= 0.9 * middle.max(axis=1, keepdims=True))
    each, at = np.arange(len(x)), tops.argmax(axis=1)
    before, best, after = alike[each, at], middle[each, at], alike[each, at + 2]
    bend = before - 2 * best + after
    lag = low + at + np.where(bend < -1e-9, 0.5 * (before - after) / np.where(bend < -1e-9, bend, 1.0), 0.0)
    return RATE / lag, np.where(tops.any(axis=1), np.clip(best, 0, 1), 0.0)


def fill_acoustic(rows: np.ndarray, sound: np.ndarray, covered: np.ndarray, first: int) -> None:
    """Measure the mono `sound` at `RATE`, which begins at sample `first` of the timeline, a multiple of `HOP`. It should begin
    `CONTEXT_ROWS` seconds before the rows and go on for `AHEAD` frames after them. `covered` tells the samples that were
    really decoded: a frame with any other counts as not heard."""
    want = (int(rows["start_ms"][-1]) // ROW_MS + 1) * PER_ROW + AHEAD - first // HOP  # frames from `first` on
    short = max(0, want * HOP + FRAME - sound.size)
    sound, covered = np.pad(sound, (0, short)), np.pad(covered, (0, short))
    heard = np.concatenate([[0], np.cumsum(covered)])
    starts = np.arange(want) * HOP
    valid = heard[starts + FRAME] - heard[starts] == FRAME
    loud, flux, pitch, periodic = (np.zeros(want) for _ in range(4))
    window, last = np.hanning(FRAME).astype(np.float32), np.zeros(FRAME // 2 + 1, np.float32)
    for a in range(0, want, PER_ROW):  # a second at a time, to hold little
        b = min(a + PER_ROW, want)
        x = np.lib.stride_tricks.sliding_window_view(sound[a * HOP:(b - 1) * HOP + FRAME], FRAME)[::HOP]
        power = (x.astype(np.float64) ** 2).mean(axis=1)
        loud[a:b] = 10 * np.log10(power + 1e-10)
        shape = np.abs(np.fft.rfft(x * window, axis=1)).astype(np.float32)
        total = shape.sum(axis=1, keepdims=True)
        shape = np.where(total > 1e-3, shape / np.maximum(total, 1e-9), 0)
        flux[a:b] = np.maximum(shape - np.concatenate([last[None], shape[:-1]]), 0).sum(axis=1)
        pitch[a:b], periodic[a:b] = _pitch(x)
        last = shape[-1]
    loud[~valid] = -100.0
    flux[1:][~valid[:-1]] = 0  # nothing is known of what came before
    smooth = np.convolve(loud, np.ones(5) / 5, "same")

    for row in rows:
        a = int(row["start_ms"]) // ROW_MS * PER_ROW - first // HOP
        here = slice(a, a + PER_ROW)
        count = int(valid[here].sum())
        row["sample_counts"][2] = count
        if count < max(10, row["duration_ms"] / 20):
            continue
        begin, end = max(0, a - CONTEXT_ROWS * PER_ROW), a + PER_ROW
        known = loud[begin:end][valid[begin:end]]
        level = min(LOUDEST, max(QUIETEST, float(np.percentile(known, 95)) - BELOW_LOUD))
        active = valid[begin:end + AHEAD] & (loud[begin:end + AHEAD] > level)
        for i, j in _runs(valid[begin:end + AHEAD] & ~active):
            if 0 < i and j < active.size and j - i < FLICKER:
                active[i:j] = True
        a, end = a - begin, end - begin
        paused = np.zeros(active.size, bool)
        for i, j in _runs(valid[begin:begin + active.size] & ~active):
            paused[i:j] = j - i >= PAUSE
        runs = _runs(active)
        onsets = np.array([i for i, _ in runs if 0 < i < end and valid[begin + i - 1]])
        near = onsets[onsets >= end - ONSET_ROWS * PER_ROW]
        now, seconds = active[a:end], active[a:end].sum() / PER_ROW
        voiced = now & (periodic[here] >= VOICED_MIN)
        hz = pitch[here][voiced]
        lengths = [min(j, end) - i for i, j in runs if i < end and j > a]
        tones = 12 * np.log2(hz / np.median(hz)) if hz.size >= VOICED_FRAMES else None
        peaks = 0
        for i in np.flatnonzero(now) + a + begin:
            around = smooth[max(0, i - 5):i + 6]
            if smooth[i] == around.max() and smooth[i - 1:i].max(initial=-200) < smooth[i]:
                sides = smooth[max(0, i - 15):i + 1].min(), smooth[i:i + 16].min()
                peaks += smooth[i] - max(sides) >= 3
        row["acoustic_features"] = (
            loud[here][valid[here]].mean(), np.maximum(loud[here][valid[here]], -80).std(), now.sum() / count,
            paused[a:end].sum() / count, np.median(np.diff(near)) / PER_ROW if near.size > 1 else UNDEFINED,
            np.median(hz) if tones is not None else UNDEFINED, 1.4826 * np.median(np.abs(tones)) if tones is not None else UNDEFINED,
            flux[here][now].mean() if now.any() else 0.0, peaks / seconds if seconds >= 0.1 else UNDEFINED,
            ((onsets >= a) & (onsets < end)).sum() / (count / PER_ROW), np.mean(lengths) / PER_ROW if lengths else 0.0,
            periodic[here][now].mean() if now.any() else UNDEFINED)
        row["flags"] |= FLAG_ACOUSTIC_VALID


# --- Both together -----------------------------------------------------------------------------------------------------
def fill_cross_modal(rows: np.ndarray, before: np.ndarray) -> None:
    """How unusual movement and loudness are against the seconds before, `av_coincidence` (the smaller of the two changes,
    negative if they go opposite ways) and `av_lag_peak` (seconds by which the sound follows the movement, at best agreement, if there
    is enough to tell). The comparison is with at least `BASE_MIN` of the last `BASE_MAX` seconds, and never goes back beyond a cut. Only seconds count
    in which both were measured and nothing is missing. `before` holds the rows that come right before these."""
    whole = np.concatenate([before, rows])
    flags = whole["flags"]
    moved = whole["visual_features"][:, V["comp_motion_peak"]].astype(np.float64)
    loud = whole["acoustic_features"][:, A["log_rms"]].astype(np.float64)
    needed = FLAG_MOTION_VALID | FLAG_COMP_VALID | FLAG_ACOUSTIC_VALID
    joint = (flags & (needed | FLAG_GAP) == needed) & np.isfinite(moved) & np.isfinite(loud)
    moved[~joint] = loud[~joint] = np.nan
    seconds = whole["start_ms"].astype(np.int64) // ROW_MS

    def unusual(x: np.ndarray, base: slice, at: int, floor: float) -> float:
        known = x[base][~np.isnan(x[base])]
        if known.size < BASE_MIN or np.isnan(x[at]):
            return np.nan
        middle = np.median(known)
        return float(np.clip((x[at] - middle) / max(1.4826 * np.median(np.abs(known - middle)), floor), -Z_MAX, Z_MAX))

    for at in range(len(before), len(whole)):
        if flags[at] & FLAG_SHOT_BOUNDARY:
            continue
        cuts = np.flatnonzero(flags[:at] & FLAG_SHOT_BOUNDARY)
        first = max(int(np.searchsorted(seconds, seconds[at] - BASE_MAX)), int(cuts[-1]) + 1 if cuts.size else 0)
        zs = unusual(moved, slice(first, at), at, MOTION_FLOOR), unusual(loud, slice(first, at), at, SOUND_FLOOR)
        if np.isnan(zs).any():
            continue
        out = whole["cross_modal_features"][at]
        out[:2] = zs
        out[2] = min(map(abs, zs)) * np.sign(zs[0] * zs[1])
        x, y = np.full((2, BASE_MAX + 1), np.nan)
        places = seconds[first:at + 1] - (seconds[at] - BASE_MAX)
        x[places], y[places] = moved[first:at + 1], loud[first:at + 1]
        best, lag_at, pairs = LAG_MIN_R, LAG_UNDEFINED, {}
        for lag in sorted(range(-LAG_MAX, LAG_MAX + 1), key=abs):
            u, w = (x[:x.size - lag], y[lag:]) if lag >= 0 else (x[-lag:], y[:lag])
            both = ~np.isnan(u) & ~np.isnan(w)
            pairs[lag] = u[both], w[both]
        for lag, (u, w) in pairs.items() if min(u.size for u, _ in pairs.values()) >= LAG_MIN_PAIRS else ():
            if u.std() > MOTION_FLOOR / 4 and w.std() > SOUND_FLOOR / 4:
                if (r := float(np.corrcoef(u, w)[0, 1])) > best + 1e-6:
                    best, lag_at = r, lag
        out[3] = lag_at
        whole["flags"][at] |= FLAG_CROSS_MODAL_VALID
    rows[:] = whole[len(before):]


# --- Shards ------------------------------------------------------------------------------------------------------------
def own_folder(folder: str | Path, *, create: bool = False) -> Path:
    """The real path of `folder`, which must be a plain folder named `FOLDER` right inside a plain folder, that of the index.
    `TemporalError` if either is a link or a junction, or leads anywhere else; FileNotFoundError if there is none. To be asked
    before anything in it is read, written or deleted."""
    folder = Path(folder)
    if folder.name != FOLDER:
        raise TemporalError("invalid_shard")
    if create and not os.path.lexists(folder):
        with contextlib.suppress(FileExistsError):
            os.mkdir(folder)
    try:
        return chunk.plain_child_dir(folder)
    except FileNotFoundError:
        raise
    except OSError as exc:  # a link, a junction, no folder, or one that cannot be told from these
        raise TemporalError("shard_redirected") from exc


def shard_files(folder: str | Path) -> dict[str, int]:
    """The size of each file in `folder` that is by its name one of ours. Links and anything else are left out."""
    try:
        with os.scandir(own_folder(folder)) as entries:
            return {e.name: e.stat(follow_symlinks=False).st_size for e in entries
                    if _OWNED.fullmatch(e.name) and e.is_file(follow_symlinks=False)}
    except FileNotFoundError:
        return {}


def delete_shards(folder: str | Path, names: Iterable[str]) -> bool:
    """Delete these files of ours, and tell whether all of them are gone. Where the folder leads is looked at before each."""
    done = True
    for name in names:
        if not _OWNED.fullmatch(name):
            raise TemporalError("invalid_shard")
        try:
            (own_folder(folder) / name).unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        except OSError:  # somebody still reads it
            done = False
    return done


def shard_path(folder: str | Path, identity: Sequence[Any], spec: str, start_ms: int, end_ms: int) -> Path:
    """Where the rows of `[start_ms, end_ms)` of exactly this file are kept, inside `folder`, whose name is `FOLDER`. `identity`
    is its `(source_id, occurrence_id, raw_sha256)`. The name is only ever made here: a path that is told is never used."""
    folder = Path(folder)
    source_id, occurrence_id, raw_sha256 = identity
    if (folder.name != FOLDER or not isinstance(source_id, str) or not _HEX64.fullmatch(str(raw_sha256))
            or not isinstance(spec, str) or type(start_ms) is not int or type(end_ms) is not int or not 0 <= start_ms < end_ms):
        raise TemporalError("invalid_shard")
    return folder / (hashlib.sha256(canonical_json([source_id, occurrence_id, raw_sha256, spec, start_ms, end_ms])).hexdigest()[:32] + ".npy")


def _check_rows(rows: np.ndarray) -> None:
    """Refuse rows that are out of order or overlap, that claim no time, or that call a group measured of which a number is not
    finite. No number is ever infinite, whatever the flags say."""
    starts, lengths = rows["start_ms"].astype(np.int64), rows["duration_ms"].astype(np.int64)
    if not (0 < rows.size <= MAX_ROWS and (lengths > 0).all() and (lengths <= ROW_MS).all()
            and (starts[1:] >= (starts + lengths)[:-1]).all()):
        raise TemporalError("shard_malformed")
    seen = rows["visual_features"]
    for flag, numbers in ((FLAG_APPEARANCE_VALID, seen[:, :V["shot_change"]]), (FLAG_MOTION_VALID, seen[:, V["shot_change"]:V["comp_motion_mean"]]),
                          (FLAG_COMP_VALID, seen[:, V["comp_motion_mean"]:]), (FLAG_ACOUSTIC_VALID, rows["acoustic_features"]),
                          (FLAG_CROSS_MODAL_VALID, rows["cross_modal_features"])):
        if np.isinf(numbers).any() or np.isnan(numbers[rows["flags"] & flag != 0]).any():
            raise TemporalError("shard_not_finite")


def encode_shard(rows: np.ndarray) -> bytes:
    if rows.dtype != TEMPORAL_ROW_V1 or rows.ndim != 1:
        raise TemporalError("shard_malformed")
    _check_rows(rows)
    out = io.BytesIO()
    np.save(out, rows, allow_pickle=False)
    return out.getvalue()


def shard_reference(rows: np.ndarray, data: bytes, start_ms: int, end_ms: int) -> dict[str, Any]:
    return {"start_ms": start_ms, "end_ms": end_ms, "rows": len(rows), "sha256": hashlib.sha256(data).hexdigest()}


def save_temporal_shard(folder: str | Path, identity: Sequence[Any], spec: str, rows: np.ndarray, start_ms: int,
                        end_ms: int) -> dict[str, Any]:
    """Write the rows of `[start_ms, end_ms)` and return the reference by which they are found again. Readers see all of the
    file or none of it. Nothing is written through a link."""
    shard_path(folder, identity, spec, start_ms, end_ms)  # refuses what is no shard before anything is made
    data = encode_shard(rows)
    folder = own_folder(folder, create=True)
    path = shard_path(folder, identity, spec, start_ms, end_ms)
    if chunk._is_link_or_junction(path):
        raise TemporalError("shard_redirected")
    tmp = path.with_name(f"{path.name}.tmp.{uuid.uuid4().hex}")
    try:
        with open(tmp, "xb") as fh:
            try:
                chunk._verify_scanned_handle(chunk._canonical_handle_path(fh.fileno()), tmp, folder, ())
            except OSError as exc:  # the folder was replaced since it was looked at
                raise TemporalError("shard_redirected") from exc
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        for wait in (0.05, 0.2, 0.5, None):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:  # on Windows, while somebody reads the file that is replaced
                if wait is None:
                    raise
                time.sleep(wait)
        own_folder(folder)  # still the one that was written to
    finally:
        tmp.unlink(missing_ok=True)
    return shard_reference(rows, data, start_ms, end_ms)


def load_temporal_shard(path: str | Path, *, expected_sha256: str, expected_rows: int) -> np.ndarray:
    """The rows of a shard, read-only and mapped from its file. `TemporalError` unless the very bytes that are mapped have the
    expected digest, and are exactly so many rows in order. Nothing in the file is ever executed."""
    if not _HEX64.fullmatch(str(expected_sha256)) or type(expected_rows) is not int or not 0 < expected_rows <= MAX_ROWS:
        raise TemporalError("invalid_shard")
    size = expected_rows * TEMPORAL_ROW_V1.itemsize
    try:
        folder = own_folder(Path(path).parent)
        with chunk.open_verified(folder / Path(path).name, folder) as (fh, about):
            if not size < about.st_size <= size + 4096:
                raise TemporalError("shard_malformed")
            data = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    except chunk.CustodyViolationError as exc:
        raise TemporalError("shard_redirected") from exc
    except OSError as exc:
        raise TemporalError("shard_missing" if isinstance(exc, FileNotFoundError) else "shard_unreadable") from exc
    try:
        return _mapped_rows(data, expected_sha256, expected_rows)
    except TemporalError:
        with contextlib.suppress(BufferError):  # so that a refused file can be deleted at once, also on Windows
            data.close()
        raise


def _mapped_rows(data: mmap.mmap, sha256: str, count: int) -> np.ndarray:
    if hashlib.sha256(data).hexdigest() != sha256:
        raise TemporalError("shard_digest_mismatch")
    try:
        version = np.lib.format.read_magic(data)
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(data)
    except (ValueError, SyntaxError, TypeError) as exc:
        raise TemporalError("shard_malformed") from exc
    size = count * TEMPORAL_ROW_V1.itemsize
    if (version, shape, fortran, dtype) != ((1, 0), (count,), False, TEMPORAL_ROW_V1) or len(data) - data.tell() != size:
        raise TemporalError("shard_malformed")
    _check_rows(np.frombuffer(data, TEMPORAL_ROW_V1, count, data.tell()).copy())
    return np.frombuffer(data, TEMPORAL_ROW_V1, count, data.tell())


def load_reference(folder: str | Path, identity: Sequence[Any], spec: str, shard: Mapping[str, Any]) -> np.ndarray:
    """The rows that a kept reference names, which must also be of the time it names, all of it."""
    rows = load_temporal_shard(shard_path(folder, identity, spec, shard["start_ms"], shard["end_ms"]),
                               expected_sha256=shard["sha256"], expected_rows=shard["rows"])
    ends = rows["start_ms"].astype(np.int64) + rows["duration_ms"]
    if rows["start_ms"][0] != shard["start_ms"] or ends[-1] != shard["end_ms"] or (rows["start_ms"][1:] != ends[:-1]).any():
        raise TemporalError("shard_malformed")
    return rows


def join_shards(folder: str | Path, identity: Sequence[Any], spec: str, shards: Sequence[Mapping[str, Any]], *,
                finished: bool) -> list[dict[str, Any]]:
    """`shards` with those that follow one another joined into new files of up to `JOIN_MS`, once the video is finished or there
    are `JOIN_AT` short ones. This keeps the list of them short. The old files stay until nothing refers to them."""
    loose = sum(s["end_ms"] - s["start_ms"] < JOIN_MS for s in shards)
    if len(shards) < 2 or not finished and loose < JOIN_AT:
        return [dict(s) for s in shards]
    groups: list[list[Mapping[str, Any]]] = []
    for shard in shards:
        if groups and groups[-1][-1]["end_ms"] == shard["start_ms"] and shard["end_ms"] - groups[-1][0]["start_ms"] <= JOIN_MS:
            groups[-1].append(shard)
        else:
            groups.append([shard])
    return [dict(group[0]) if len(group) == 1 else save_temporal_shard(
        folder, identity, spec, np.concatenate([load_reference(folder, identity, spec, s) for s in group]),
        group[0]["start_ms"], group[-1]["end_ms"]) for group in groups]


# --- What a question asks for ------------------------------------------------------------------------------------------
WINDOW_ROWS, CENTRE_CELLS, KNOWN_MIN, PENALTY, MAX_SIGNALS = (5, 10, 15), 8, 0.4, 0.5, 4
MAX_SPAN_MS = 15_000  # the longest part of a video that is shown at once
BASELINE_ROWS, BASELINE_MIN = 20, 3
# What words ask to have measured, and how much each measurement of `_measures` counts. Nothing here says what anybody feels: a word
# such as `defensive` only asks for movement and sound that change together, and that is all that is ever told of it.
_CONCEPTS: tuple[tuple[str, str, dict[str, float]], ...] = (
    ("jitter", r"jitter\w*|shak(?:e[sn]?|ing|y|iness)|tremors?|trembl\w+|restless\w*|fidget\w*|twitch\w*|wobbl\w+|nervous\w*|agitat\w+",
     {"local": 1.0, "flutter": 0.5, "raw": 0.25}),
    ("motion", r"mov(?:e[sd]?|ing|ements?)|motions?|gestur\w+|wav(?:es?|ing)|activity|energetic|energy", {"local": 1.0, "raw": 0.4}),
    ("cadence", r"cadence\w*|rhythm\w*|tempo|pace[sd]?|pacing", {"pace_shift": 1.0, "runs_shift": 0.6, "pace": 0.4, "rhythm": 0.2}),
    ("pauses", r"hesita\w+|paus(?:e[sd]?|ing)|falter\w*|stammer\w*|stutter\w*|halting\w*", {"pauses": 1.0, "rhythm": 0.5}),
    ("silence", r"silen(?:ce|t)\w*", {"silence": 1.0}),
    ("shift", r"defensiv\w*|guarded\w*|tens(?:e|ion)|uncomfortabl\w+|demeanou?r|behaviou?r\w*|shift(?:s|ed|ing)?",
     {"together": 1.0, "motion_shift": 0.7, "sound_shift": 0.7, "flutter": 0.3, "rhythm": 0.3}),
    ("color", r"colou?r(?:s|ful\w*|ed)?|vivid\w*|vibran\w+|saturat\w+", {"saturation": 1.0, "diversity": 0.7, "contrast": 0.3}),
    ("bright", r"bright\w*", {"bright": 1.0}),
    ("dark", r"dark\w*|dim", {"dark": 1.0}),
    ("scene", r"scenes?|cuts?|transitions?|shots?|montage", {"cut": 1.0, "color_change": 0.4}),
    ("sound", r"loud\w*|nois[ey]\w*|music\w*|sounds?|audio|voices?|speech|speaks?|speaking|talk(?:s|ing)?|shout\w*", {"loud": 1.0}),
)
_CONCEPTS = tuple((name, re.compile(rf"(?<![a-z0-9_])(?:{words})(?![a-z0-9_])"), weights) for name, words, weights in _CONCEPTS)
_ORDERED = re.compile(r"(?<![a-z0-9_])(?:sequence|first|then|order|chronolog\w+|before|after|next|finally|last)(?![a-z0-9_])")
_SIDES = {  # rows, columns of `motion_grid`
    "left": (0, GRID[0], 0, GRID[1] // 2), "right": (0, GRID[0], GRID[1] // 2, GRID[1]),
    "upper": (0, GRID[0] // 2, 0, GRID[1]), "lower": (GRID[0] // 2, GRID[0], 0, GRID[1]),
    "middle": (GRID[0] // 4, GRID[0] * 3 // 4, GRID[1] // 4, GRID[1] * 3 // 4)}
_SIDE_WORDS = {"left": r"left", "right": r"right(?! (?:before|after|now|away|when|at|as)\b)", "upper": r"upper|top", "lower": r"lower|bottom",
               "middle": r"cent(?:er|re)|central|middle"}
_ANYTHING = {"local": 1.0, "raw": 0.4, "loud": 0.6, "cut": 0.4}
MOVING = frozenset(("local", "flutter", "raw", "together", "motion_shift"))


class TemporalQuery(NamedTuple):
    """What a question asks to have measured. Without `concepts` nothing it says can be, and any activity counts."""
    weights: Mapping[str, float]
    concepts: tuple[str, ...] = ()
    region: tuple[int, int, int, int] | None = None  # the rows and columns of `motion_grid` that count
    where: str = ""
    ordered: bool = False


def parse_temporal_query(query: str) -> TemporalQuery:
    text, weights = query.lower(), {}
    concepts = tuple(name for name, words, _ in _CONCEPTS if words.search(text))
    for name, _, given in _CONCEPTS:
        if name in concepts:
            weights = {k: max(weights.get(k, 0.0), given.get(k, 0.0)) for k in {**weights, **given}}
    sides = [side for side, words in _SIDE_WORDS.items() if re.search(rf"(?<![a-z0-9_])(?:{words})(?![a-z0-9_])", text)]
    for pair in ({"left", "right"}, {"upper", "lower"}):  # both of them is no side
        sides = [s for s in sides if not (pair <= set(sides) and s in pair)]
    region = None
    if sides:
        a, b, c, d = zip(*(_SIDES[s] for s in sides))
        region = max(a), min(b), max(c), min(d)
        weights = {"local": 1.0, **weights}
    ordered = _ORDERED.search(text) is not None
    if ordered and not concepts:
        concepts, weights = ("sequence",), {"cut": 1.0, "change": 1.0, **weights}
    elif region and not concepts:
        concepts = ("region",)
    return TemporalQuery(weights or _ANYTHING, concepts, region, " ".join(sides), ordered)


class Window(NamedTuple):
    """A part of a video as it answers a question. `coverage` is the share of its seconds of which nothing is
    missing, times the share of what was asked that is known there; `row_coverage` is the share of them without a gap."""
    start_ms: int
    end_ms: int
    score: float
    signals: tuple[str, ...]
    baseline_ms: tuple[int, int] | None
    coverage: float
    row_coverage: float


def _strongest(grid: np.ndarray, region: tuple[int, int, int, int] | None) -> tuple[np.ndarray, np.ndarray]:
    """For each row the movement in the most active cells of a part of the picture, in levels, and that part's share of all of it."""
    a, b, c, d = region or (0, GRID[0], 0, GRID[1])
    inside = grid[:, a:b, c:d].reshape(len(grid), -1).astype(np.float32) / GRID_GAIN
    whole = grid.reshape(len(grid), -1).sum(axis=1, dtype=np.float64) / GRID_GAIN
    share = np.where(whole > 0, inside.sum(axis=1) / np.maximum(whole, 1e-9), 0.0) if region else np.ones(len(grid))
    return np.sort(inside, axis=1)[:, -CENTRE_CELLS:].mean(axis=1), share


def _follows(rows: np.ndarray) -> np.ndarray:
    """Whether each row begins where the one before it ends."""
    ends = rows["start_ms"].astype(np.int64) + rows["duration_ms"]
    return np.concatenate([[False], rows["start_ms"][1:] == ends[:-1]])


def _measures(rows: np.ndarray, region: tuple[int, int, int, int] | None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """`(value from 0 to 1, whether it is known)` of each second, by what it measures. Movement counts both as it is seen and with
    that of the camera taken out, so that neither hides the other."""
    flags = rows["flags"]
    seen, moves, hears, both = (flags & f != 0 for f in (FLAG_APPEARANCE_VALID, FLAG_MOTION_VALID, FLAG_ACOUSTIC_VALID, FLAG_CROSS_MODAL_VALID))
    look, sound, joint = (rows[n].astype(np.float32) for n in ("visual_features", "acoustic_features", "cross_modal_features"))
    of = lambda table, at, known: np.where(known, np.nan_to_num(table[:, at]), 0.0)
    soft = lambda x, half: x / (x + half)
    apart = moves & np.isfinite(look[:, V["comp_motion_mean"]])
    level, share = _strongest(rows["motion_grid"], region)
    local = np.where(apart, soft(level, 12.0) * share, 0.0)
    follows = _follows(rows)

    def change(x: np.ndarray, known: np.ndarray, most: float) -> tuple[np.ndarray, np.ndarray]:
        usable = follows & known & np.concatenate([[False], known[:-1]])
        return np.where(usable, np.minimum(np.abs(np.diff(x, prepend=x[:1])) / most, 1.0), 0.0), usable

    flutter, active = change(local, apart, 0.5), of(sound, A["activity_frac"], hears)
    cut = np.where(moves & (flags & FLAG_SHOT_BOUNDARY != 0), 1.0, 0.0)
    colors = np.clip(of(look, V["color_change"], seen), 0.0, 1.0)
    shift = lambda name: (np.minimum(np.abs(of(joint, CROSS_MODAL_FEATURES.index(name), both)) / 4, 1.0), both)
    bright = np.clip(of(look, V["brightness"], seen), 0.0, 1.0)

    def strays(name: str) -> tuple[np.ndarray, np.ndarray]:
        """How far a length of time is from what is usual in this video: 1 if it is four times or a quarter of that."""
        x = of(sound, A[name], hears)
        known = hears & (x > 0)  # without two onsets there is no time between them
        return np.where(known, np.minimum(np.abs(np.log2(np.maximum(x, 1e-3) / (np.median(x[known]) if known.any() else 1.0))) / 2, 1.0), 0.0), known

    cadence = of(sound, A["cadence"], hears)
    return {"local": (local, apart), "flutter": flutter, "raw": (soft(of(look, V["raw_motion_mean"], moves) * 255, 8.0), moves),
            "cut": (cut, moves), "color_change": (colors, seen), "change": (np.maximum.reduce([cut, colors, flutter[0]]), moves | seen),
            "saturation": (np.minimum(of(look, V["saturation"], seen) / 0.6, 1.0), seen),
            "diversity": (of(look, V["color_diversity"], seen), seen), "contrast": (np.minimum(of(look, V["contrast"], seen) * 4, 1.0), seen),
            "bright": (bright, seen), "dark": (np.where(seen, 1 - bright, 0.0), seen),
            "silence": (of(sound, A["pause_density"], hears), hears), "active": (active, hears), "rhythm": change(active, hears, 0.5),
            "pace": (np.where(cadence > 0, np.minimum(0.25 / np.maximum(cadence, 1e-3), 1.0), 0.0), cadence > 0),
            "pace_shift": strays("cadence"), "runs_shift": strays("active_run_mean"),
            "loud": (np.where(hears, np.clip((of(sound, A["log_rms"], hears) + 60) / 50, 0, 1), 0.0), hears),
            "together": shift("av_coincidence"), "motion_shift": shift("motion_z"), "sound_shift": shift("audio_z")}


def rank_windows(rows: np.ndarray, query: TemporalQuery, k: int, *, near: Sequence[tuple[int, int, float]] = ()) -> list[Window]:
    """Up to `k` parts of 5, 10 or 15 seconds that do not overlap, best first; of a shorter video there is one of
    its own length. What is asked for counts by its level and by how far that is above what is usual in this video, over all that is
    asked, known there or not; missing seconds and movement that may be the camera's count against it. `near` lists `(start_ms, end_ms, weight)` of
    words that match, which make what is beside them count more. A question about order gets the best of `k` equal parts of the video, in
    the order of their time, and so does one of which nothing can be measured. Equal ones go by their time."""
    if not len(rows) or k < 1:
        return []
    measures = _measures(rows, query.region)
    sums = {name: (np.concatenate([[0.0], np.cumsum(np.where(known, x, 0.0))]), np.concatenate([[0], np.cumsum(known)]))
            for name, (x, known) in measures.items()}
    asked = {name: a for name, a in query.weights.items() if a > 0}
    if not asked:
        return []
    total = sum(asked.values())
    whole = rows["flags"] & FLAG_GAP == 0
    any_known = np.logical_or.reduce([measures["silence" if name == "pauses" else name][1] for name in asked])
    good = np.concatenate([[0], np.cumsum(whole & any_known)])
    unsure = np.concatenate([[0], np.cumsum(rows["flags"] & FLAG_COMP_UNCERTAIN != 0)])
    moving = sum(a for name, a in asked.items() if name in MOVING) / total
    energy = sum(a * measures["silence" if name == "pauses" else name][0] for name, a in asked.items()) / total
    mass, turn = (np.concatenate([[0.0], np.cumsum(x)]) for x in (energy, energy * (np.arange(len(rows)) + 0.5)))
    begins = rows["start_ms"].astype(np.int64)
    ends = begins + rows["duration_ms"]
    spans = [*np.flatnonzero(~_follows(rows)).tolist(), len(rows)]
    found: list[np.ndarray] = []
    for step, most in enumerate(WINDOW_ROWS):
        parts = [(a, min(most, b - a), b) for a, b in zip(spans, spans[1:]) if b - a >= most or step == 0]
        if not parts:
            continue
        i = np.concatenate([np.arange(a, b - size + 1) for a, size, b in parts])
        n = np.concatenate([np.full(b - size + 1 - a, size) for a, size, b in parts])
        j = i + n

        def level(name: str) -> tuple[np.ndarray, np.ndarray]:
            x, known = sums[name]
            count = known[j] - known[i]
            return np.where(count > 0, (x[j] - x[i]) / np.maximum(count, 1), 0.0), count >= KNOWN_MIN * n

        top, bottom = np.zeros(len(i)), np.zeros(len(i))
        for name, a in asked.items():
            if name == "pauses":  # a pause is one only between sounds
                (quiet, usable), (active, _) = level("silence"), level("active")
                s = np.minimum(1.0, 2 * np.minimum(quiet, active))
            else:
                s, usable = level(name)
            if usable.any():
                usual = float(np.median(s[usable]))
                spread = 3 * 1.4826 * float(np.median(np.abs(s[usable] - usual))) + 0.05
                s = 0.7 * s + 0.3 * np.where(s > 0.02, np.clip((s - usual) / spread, 0, 1), 0)
            top += np.where(usable, a * s, 0.0)
            bottom += np.where(usable, a, 0.0)
        row_cov = (good[j] - good[i]) / n
        coverage = row_cov * (bottom / total)
        against = (1 - row_cov) + 0.5 * moving * (unsure[j] - unsure[i]) / n
        held = mass[j] - mass[i]
        middle = np.where(held > 1e-6, 1 - np.abs((turn[j] - turn[i]) / np.maximum(held, 1e-6) - (i + j) / 2) / (n / 2), 0.0)
        score = top / (1e-6 + total) - PENALTY * against + 0.01 * step + 0.02 * middle  # the last two only decide between equals
        for a, b, weight in near:
            score = score + 0.2 * weight * np.clip(np.minimum(ends[j - 1], b) - np.maximum(begins[i], a), 0, None) / (ends[j - 1] - begins[i])
        found.append(np.stack([begins[i], ends[j - 1], score, coverage, i, j], axis=1)[bottom > 0])
    table = np.concatenate(found) if found else np.zeros((0, 6))
    table = table[np.lexsort((table[:, 0] - table[:, 1], table[:, 0], -np.round(table[:, 2], 6)))]
    alive, chosen = np.ones(len(table), bool), []
    apart = query.ordered or not query.concepts
    part = ((table[:, 0] + table[:, 1]) / 2 - begins[0]) * k // max(1, ends[-1] - begins[0])
    while len(chosen) < k and alive.any():
        best = int(alive.argmax())
        chosen.append(best)
        shared = np.minimum(table[:, 1], table[best, 1]) - np.maximum(table[:, 0], table[best, 0])
        alive &= shared <= 0
        if apart:
            alive &= part != part[best]
    if apart:
        chosen.sort(key=lambda at: table[at, 0])
    out = []
    for start, end, score, coverage, i, j in (table[at] for at in chosen):
        signals, base = describe(rows, int(i), int(j), query)
        row_coverage = round(float((rows["flags"][int(i):int(j)] & FLAG_GAP == 0).mean()), 3)
        out.append(Window(int(start), int(end), round(float(score), 4), signals, base, round(float(coverage), 3), row_coverage))
    return out


def describe(rows: np.ndarray, i: int, j: int, query: TemporalQuery | None = None) -> tuple[tuple[str, ...], tuple[int, int] | None]:
    """What can be seen and heard in the rows from `i` to `j`, in plain words, what was asked for first, and `(start_ms, end_ms)` of what
    it is compared with: up to `BASELINE_ROWS` seconds right before, or right after if there are too few before."""
    asked, region, where = (query.weights, query.region, query.where) if query else ({}, None, "")
    joins = _follows(rows)
    low, high = i, j
    while low > max(0, i - BASELINE_ROWS) and joins[low]:
        low -= 1
    while high < min(len(rows), j + BASELINE_ROWS) and joins[high]:
        high += 1
    base = slice(low, i) if i - low >= BASELINE_MIN else slice(j, high) if high - j >= BASELINE_MIN else None
    here, flags = rows[i:j], rows["flags"][i:j]

    def mean(table: str, at: int, flag: int, part: slice | None = slice(i, j), above: float = -np.inf) -> float:
        if part is None:
            return np.nan
        known = rows[table][part, at].astype(np.float64)[rows["flags"][part] & flag != 0]
        known = known[np.isfinite(known) & (known > above)]
        return float(known.mean()) if known.size else np.nan

    def moved(part: slice | None) -> float:
        if part is None:
            return np.nan
        known = (rows["flags"][part] & FLAG_MOTION_VALID != 0) & np.isfinite(rows["visual_features"][part, V["comp_motion_mean"]])
        return float(_strongest(rows["motion_grid"][part][known], region)[0].mean()) if known.any() else np.nan

    said: list[tuple[str, str]] = []  # (what is measured, what is told); a comparison with nothing, NaN, is never true
    look = lambda name, part=slice(i, j): mean("visual_features", V[name], FLAG_MOTION_VALID if "motion" in name else FLAG_APPEARANCE_VALID, part)
    hear = lambda name, part=slice(i, j): mean("acoustic_features", A[name], FLAG_ACOUSTIC_VALID, part)
    now, then, place = moved(slice(i, j)), moved(base), f" in the {where} part" if where else ""
    if now >= 4 and now >= 1.5 * then + 1:
        said.append(("local", "localized motion increased" + place))
    elif then >= 4 and then >= 1.5 * now + 1:
        said.append(("local", "localized motion decreased" + place))
    elif now >= ACTIVE_LEVEL:
        said.append(("local", "localized motion present" + place))
    raw = look("raw_motion_mean") * 255
    # Whether the camera moved is judged by the same seconds for both, without those with a cut, which is no movement.
    raw_col = rows["visual_features"][i:j, V["raw_motion_mean"]].astype(np.float64)
    comp_col = rows["visual_features"][i:j, V["comp_motion_mean"]].astype(np.float64)
    steady = (flags & FLAG_MOTION_VALID != 0) & (flags & FLAG_SHOT_BOUNDARY == 0) & np.isfinite(raw_col) & np.isfinite(comp_col)
    if steady.any() and (cam_raw := float(raw_col[steady].mean()) * 255) >= 6 and float(comp_col[steady].mean()) * 255 <= cam_raw / 3:
        said.append(("raw", "whole picture moved, as with a moving camera"))
    if (flags & FLAG_COMP_UNCERTAIN != 0).mean() >= 0.5 and (now >= 4 or raw >= 6):
        said.append(("raw", "camera and subject motion not separated"))
    if cuts := int((flags & FLAG_SHOT_BOUNDARY != 0).sum()):
        said.append(("cut", "scene transition" if cuts == 1 else f"{cuts} seconds with a scene transition"))
    if look("saturation") >= 0.45:
        said.append(("saturation", "high color saturation"))
    elif look("saturation") >= look("saturation", base) + 0.12:
        said.append(("saturation", "color saturation increased"))
    if look("color_diversity") >= 0.5:
        said.append(("diversity", "many different colors"))
    if abs(change := look("brightness") - look("brightness", base)) >= 0.15:
        said.append(("bright" if change > 0 else "dark", "picture became " + ("brighter" if change > 0 else "darker")))
    paused, before = hear("pause_density"), hear("pause_density", base)
    if hear("activity_frac") >= 0.05 and paused >= before + 0.12:
        said.append(("pauses", "elevated pause fraction"))
    elif hear("activity_frac", base) >= 0.05 and before >= paused + 0.12:
        said.append(("pauses", "reduced pause fraction"))
    elif 0.25 <= paused <= 0.9:
        said.append(("pauses", f"high acoustic pause fraction, about {paused:.0%}"))
    elif paused > 0.9:
        said.append(("silence", "almost no sound"))
    if abs(change := hear("log_rms") - hear("log_rms", base)) >= 6:
        said.append(("loud", "sound became " + ("louder" if change > 0 else "quieter")))
    for name, feature, what in (("pace_shift", "cadence", "time between onsets of sound"), ("runs_shift", "active_run_mean", "stretches of sound")):
        lasts, usual = (mean("acoustic_features", A[feature], FLAG_ACOUSTIC_VALID, part, above=0.0) for part in (slice(i, j), base))
        if lasts >= 1.5 * usual or usual >= 1.5 * lasts:
            said.append((name, f"{what} became " + ("longer" if lasts > usual else "shorter")))
    joint = here["cross_modal_features"][flags & FLAG_CROSS_MODAL_VALID != 0, CROSS_MODAL_FEATURES.index("av_coincidence")].astype(np.float64)
    if joint.size and abs(most := joint[np.abs(joint).argmax()]) >= 2:
        said.append(("together", "movement and sound changed " + ("together" if most > 0 else "in opposite directions")))
    if base is not None and base.start >= j:  # nothing changed into this: it is only compared with what follows
        said = [(name, re.sub(r"(increased|decreased|became \w+)", lambda m: {"increased": "higher", "decreased": "lower"}.get(
            m[1], m[1].removeprefix("became ")) + " than right after", text)) for name, text in said]
        said = [(name, text + " compared with right after" * text.endswith("d pause fraction")) for name, text in said]
    said.sort(key=lambda one: -asked.get(one[0], 0.0))
    times = lambda part: (int(rows["start_ms"][part.start]), int(rows["start_ms"][part.stop - 1]) + int(rows["duration_ms"][part.stop - 1]))
    return tuple(text for _, text in said[:MAX_SIGNALS]) or ("no clear change measured",), base and times(base)


# --- A closer look -----------------------------------------------------------------------------------------------------
DENSE_FPS, DENSE_REACH, DENSE_GAP_MS = 24, 3, 250
DENSE_PAIRS, DENSE_COVERED = 3, 0.5  # pictures that must have been compared with the one before, and the share of the time they are of


def block_shifts(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """By how many pixels, `(dx, dy)`, each of `TILES` parts of the tiny picture `a` moved to become `b`, and which have any texture to tell."""
    reach, padded = DENSE_REACH, np.pad(a, DENSE_REACH, mode="edge")
    size = 2 * reach + 1
    left = np.stack([_cells(np.abs(b - padded[reach - y:reach - y + TINY[0], reach - x:reach - x + TINY[1]]), TILES).reshape(-1)
                     for y in range(-reach, reach + 1) for x in range(-reach, reach + 1)])
    best, still, each = left.argmin(axis=0), left[size * reach + reach], np.arange(left.shape[1])
    y, x = best // size, best % size
    out = np.stack([x, y], axis=1).astype(np.float64) - reach
    for axis, (at, stride) in enumerate(((x, 1), (y, size))):  # to a part of a pixel, where both neighbours were tried
        inside = (at > 0) & (at < size - 1)
        lower, upper = (left[np.where(inside, best + s, best), each] for s in (-stride, stride))
        bend = lower - 2 * left[best, each] + upper
        out[:, axis] += np.where(inside & (bend > 1e-6), 0.5 * (lower - upper) / np.where(bend > 1e-6, bend, 1.0), 0.0)
    out[(still <= 1.0) | (left[best, each] >= 0.85 * still)] = 0.0
    return out, np.sqrt(np.maximum(_cells(a * a, TILES) - _cells(a, TILES) ** 2, 0)).reshape(-1) >= TEXTURE_MIN


class DenseTrack:
    """How the parts of a picture move from one picture to the next, up to `DENSE_FPS` times a second. Movement that most parts share
    is taken for the camera's and left out. With a `region`, the rows and columns of `motion_grid` as in `TemporalQuery`, only the parts in
    it count, and what the camera did is taken out only if they mostly did it too: nothing outside can make them seem to move.
    A picture belongs to the nearest tick since the first one, for times cut to whole milliseconds fall just short of their own."""

    def __init__(self, region: Sequence[int] | None = None) -> None:
        a, b, c, d = region or (0, GRID[0], 0, GRID[1])
        high, wide = GRID[0] // TILES[0], GRID[1] // TILES[1]
        self.inside = np.array([a <= y * high and (y + 1) * high <= b and c <= x * wide and (x + 1) * wide <= d
                                for y in range(TILES[0]) for x in range(TILES[1])])
        self.last: tuple[int, np.ndarray] | None = None
        self.origin_ms: int | None = None
        self.last_bucket: int | None = None
        self.moves: list[tuple[int, int, np.ndarray]] = []  # (from, to, displacement of each part)
        self.frames = 0

    def _bucket(self, t_ms: int) -> int:
        return ((t_ms - self.origin_ms) * DENSE_FPS + 500) // 1000

    def wants(self, t_ms: int) -> bool:
        return self.last is None or (t_ms > self.last[0] and self._bucket(t_ms) > self.last_bucket)

    def add(self, t_ms: int, light: np.ndarray) -> None:
        if self.origin_ms is None:
            self.origin_ms = t_ms
        if self.last is not None and 0 < t_ms - self.last[0] <= DENSE_GAP_MS:
            moved, textured = block_shifts(self.last[1], light)
            if textured.sum() >= TILES_MIN:
                common = np.median(moved[textured], axis=0)
                here = textured & self.inside
                own = np.median(moved[here], axis=0) if here.any() else np.zeros(2)
                if ((np.abs(moved[textured] - common).max(axis=1) <= 0.75).mean() >= AGREE_MIN
                        and np.hypot(*(own - common)) <= 0.5 * np.hypot(*common)):
                    moved = np.where(textured[:, None], moved - common, 0.0)
            self.moves.append((self.last[0], t_ms, np.where(self.inside[:, None], moved, 0.0)))
        self.last, self.last_bucket, self.frames = (t_ms, light), self._bucket(t_ms), self.frames + 1

    def result(self) -> dict[str, Any]:
        """Of the part that swings most: `oscillation`, the squared changes of its displacement over the squared displacements, which is 0
        for a steady drift and up to 4 for one that turns round every time; how often a second it turns round; how far it moves. `pairs` and `covered_ms` tell
        how much of the time was really compared, for `is_enough`."""
        out = {"frames": self.frames, "pairs": len(self.moves), "covered_ms": sum(b - a for a, b, _ in self.moves),
               "oscillation": 0.0, "reversals_per_s": 0.0, "displacement_px": 0.0}
        if len(self.moves) < DENSE_PAIRS:
            return out
        moved, seconds = np.array([m for *_, m in self.moves]), sum(b - a for a, b, _ in self.moves) / 1000
        joined = np.array([a[1] == b[0] for a, b in zip(self.moves, self.moves[1:])])
        turned = ((np.diff(moved, axis=0)[joined]) ** 2).sum(axis=(0, 2))
        power = (moved ** 2).sum(axis=(0, 2))
        swing = turned / (1.0 + power)
        priority = swing * np.sqrt(power)
        eligible = np.array([round(float(x), 3) >= 0.25 for x in np.sqrt(power / len(moved))])
        if eligible.any():  # one that moves too little for `dense_signal` must not hide one that moves enough
            priority = np.where(eligible, priority, -np.inf)
        at = int(np.where(priority == priority.max(), power, -np.inf).argmax())  # if none swings, the one that moves most
        path = moved[:, at, int((moved[:, at] ** 2).sum(axis=0).argmax())]
        previous = reversals = 0
        for i, value in enumerate(path):
            if i and not joined[i - 1]:
                previous = 0
            if abs(value) >= 0.25:
                sign = int(np.sign(value))
                reversals += int(previous != 0 and previous != sign)
                previous = sign
        out |= {"oscillation": round(float(swing[at]), 3), "reversals_per_s": round(float(reversals / seconds), 2),
                "displacement_px": round(float(np.sqrt(power[at] / len(moved))), 3)}
        return out


def is_enough(found: Mapping[str, Any]) -> bool:
    """Whether a closer look saw enough of `[start_ms, end_ms)` to say anything of it, also that nothing moves."""
    return (found["frames"] >= 2 and found["pairs"] >= DENSE_PAIRS
            and found["covered_ms"] >= DENSE_COVERED * (found["end_ms"] - found["start_ms"]))


def dense_signal(found: Mapping[str, Any], where: str = "") -> str | None:
    """What a closer look says of the movement, if anything."""
    place = f" in the {where} part" if where else ""
    if found["displacement_px"] >= 0.25 and found["oscillation"] >= 0.8 and found["reversals_per_s"] >= 2:
        return f"rapid back-and-forth movement{place}, about {found['reversals_per_s']:.0f} reversals per second"
    return f"steady movement{place} without rapid reversals" if found["displacement_px"] >= 0.25 and found["reversals_per_s"] < 1 else None


def observed(rows: np.ndarray) -> np.ndarray:
    """In which of these rows anything at all was measured."""
    return rows["flags"] & (FLAG_APPEARANCE_VALID | FLAG_MOTION_VALID | FLAG_ACOUSTIC_VALID) != 0


def is_observed(rows: np.ndarray) -> bool:
    """Whether anything at all was measured in any of these rows."""
    return bool(observed(rows).any())


# --- Parts of a video that can be named --------------------------------------------------------------------------------
def covered_spans(shards: Iterable[Mapping[str, Any]]) -> list[tuple[int, int]]:
    """The parts of a video that were measured without a break."""
    out: list[tuple[int, int]] = []
    for s in shards:
        out[-1:] = [(out[-1][0], s["end_ms"])] if out and out[-1][1] == s["start_ms"] else [*out[-1:], (s["start_ms"], s["end_ms"])]
    return out


def subwindows(start_ms: int, end_ms: int, spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """What of `[start_ms, end_ms)` lies in `spans`, cut into equal parts of at most `MAX_SPAN_MS`."""
    out = []
    for a, b in ((max(a, start_ms), min(b, end_ms)) for a, b in spans):
        if a < b:
            n = -((a - b) // MAX_SPAN_MS)
            out += [(a + (b - a) * i // n, a + (b - a) * (i + 1) // n) for i in range(n)]
    return out
