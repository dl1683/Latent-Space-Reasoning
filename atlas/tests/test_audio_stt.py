"""Speech in WAV files, from the folder to the agent's reply. The first test uses the real model and a real recording, and is
skipped where they are not on this computer; the others need neither."""
import builtins
import collections
import hashlib
import io
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
import tracemalloc
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from atlas import _moonshine, embed, mcp_living, media_obs, media_worker, nli_worker, traces, worker_sup
from atlas import daemon as daemon_module
from atlas.media_obs import MediaCensus, MediaObservationStore
from atlas.traces import Generation
from atlas.worker_sup import WorkerSupervisor
from test_media_worker import FALL, RATE, RISE, quiet, run, seen, task, wav
from test_v2b_e2e import ask, picture, pointer, put, read_all, refused, running, until

REPO = Path(__file__).resolve().parents[2]
SNAPSHOT = Path("hub", f"models--{_moonshine.REPO.replace('/', '--')}", "snapshots", _moonshine.REVISION)
SECRET = "hunter2" + "zebra"
GEN = Generation("a" * 64, 1, 1, "b" * 64)
TALK = np.concatenate([RISE, quiet(0.4), FALL, quiet(0.4)])  # two seconds that sound like speech might

# The real worker, which then notes how much memory it used and whether it loaded what it must not.
MEASURED = """
import ctypes, json, os, sys
from atlas import media_worker
code = media_worker.main()
if os.name == "nt":
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "a", "b", "c", "d", "PagefileUsage", "PeakPagefileUsage")]
    counters, k32 = Counters(cb=ctypes.sizeof(Counters)), ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    assert k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    peak = counters.PeakWorkingSetSize
else:
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
with open(os.environ["TEST_RECEIPT"], "a") as f:
    f.write(json.dumps({"peak": peak, "torch": "torch" in sys.modules, "onnx": "onnxruntime" in sys.modules}) + "\\n")
raise SystemExit(code)
"""
# The worker with a stand-in for the model, which says where the sound it is given begins, or what the file TEST_SAYS has for the
# number of the window. TEST_CRASH_AT ends the process there. While TEST_LOCK exists no recording can be opened to transcribe it,
# nor, if it says "all", for anything else.
SPEAKER = """
import json, os
from pathlib import Path
from atlas import _moonshine, media_worker

class Speaker:
    def transcribe(self, sound, deadline):
        start, _ = sound
        if start == int(os.environ.get("TEST_CRASH_AT", -1)):
            os._exit(3)
        if "TEST_SAYS" in os.environ:
            if not (text := json.loads(Path(os.environ["TEST_SAYS"]).read_text()).get(str(round(start / 16000 / 24.5)), "nothing else")):
                raise _moonshine.Abstained("empty_output")
            return text
        return f"marker{start // 16000} spoken here"

read_source = media_worker.read_source
def locked(task):
    lock = Path(os.environ.get("TEST_LOCK", "no such file"))
    if lock.exists() and ("start_sample" in task or lock.read_text() == "all"):
        raise media_worker.Refused("unreadable")
    return read_source(task)

media_worker.read_source = locked
media_worker._speech_input = lambda wav, start, end: (start, end)
_moonshine.find_model = lambda: ("ready", ".")
_moonshine.load = lambda folder: Speaker()
raise SystemExit(media_worker.main())
"""
# Loaded by every Python process that has its folder on the path: notes each attempt to reach another computer.
WATCH = """
import os, sys
def watch(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "urllib.Request"):
        where = args[1][0] if event == "socket.connect" and isinstance(args[1], tuple) else args[1] if event == "socket.connect" else args[0]
        if where not in ("127.0.0.1", "::1", "localhost", None):
            with open(os.environ["TEST_NETWORK"], "a") as f:
                f.write(f"{event} {where}\\n")
sys.addaudithook(watch)
"""


def first_path(*candidates):
    return next((p for p in candidates if p and Path(p).exists()), None)


def real_model():
    hub = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    return first_path(os.environ.get(_moonshine.MODEL_DIR_ENV), hub / SNAPSHOT, *REPO.glob(f"data_local/*/_cache/hf/{SNAPSHOT.as_posix()}"))


def use_model(monkeypatch, model):
    """Name the model so that the links of the Hugging Face cache, which only that may have, are followed."""
    in_cache = model.parts[-len(SNAPSHOT.parts) + 1:] == SNAPSHOT.parts[1:]
    monkeypatch.setenv(*("HF_HUB_CACHE", str(model.parents[2])) if in_cache else (_moonshine.MODEL_DIR_ENV, str(model)))


def recording(name):
    return first_path(*REPO.glob(f"data_local/*/_cache/wav16k/{name}"))


@pytest.fixture
def workers(tmp_path, monkeypatch):
    """A folder for stand-in workers, and an environment in which no model is found unless a test names one."""
    folder = tmp_path / "workers"
    put(folder, {"measured_media.py": MEASURED, "speaking_media.py": SPEAKER})
    for name in (*_moonshine.PATH_ENVS, _moonshine.SWITCH_ENV):
        monkeypatch.delenv(name, raising=False)
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path / "home"))
    monkeypatch.setenv("PYTHONPATH", str(folder))
    monkeypatch.setenv(embed.BGE_ONNX_ENV, str(folder / "none"))
    monkeypatch.setenv(nli_worker.MODEL_DIR_ENV, str(folder / "none"))
    monkeypatch.setenv("TEST_RECEIPT", str(tmp_path / "receipt.jsonl"))
    return folder


@pytest.fixture
def speaking(workers, monkeypatch):
    monkeypatch.setattr(daemon_module, "MEDIA_MODULE", "speaking_media")
    monkeypatch.setattr(_moonshine, "find_model", lambda: ("ready", Path(".")))
    return workers


class Says:
    """In this process, a model that says the text for the number of the window, or fails with the exception given for it."""

    def __init__(self, monkeypatch, texts):
        self.texts, self.starts = texts, []
        monkeypatch.setattr(media_worker, "_speech_input", lambda w, start, end: start)
        monkeypatch.setattr(_moonshine, "find_model", lambda: ("ready", Path(".")))
        monkeypatch.setattr(_moonshine, "load", lambda folder: self)

    def transcribe(self, start, deadline):
        self.starts.append(start)
        text = self.texts[round(start / RATE / 24.5)]
        if isinstance(text, Exception):
            raise text
        return text


def read(sound, start=0, before=None):
    """One request for the windows from `start` on, answered in this process."""
    result = {"observations": []}
    media_worker.read_speech(media_worker.parse_wav(sound), {"start_sample": start, "context_sample": before}, result, math.inf)
    return result


def turns(sound):
    """Every request until the recording is done, as the daemon makes them."""
    out, start, before = [], 0, None
    while not out or not out[-1]["complete"]:
        out.append(read(sound, start, before))
        assert out[-1]["next_sample"] > start, out[-1]
        start, before = out[-1]["next_sample"], out[-1]["context_sample"]
    return out


def long_talk(seconds):
    return wav(np.tile(TALK, math.ceil(seconds * RATE / TALK.size))[:int(seconds * RATE)], 2)


def spans(observations):
    return [(o["metadata"]["start_ms"], o["metadata"]["end_ms"]) for o in observations]


# --- 1. the whole way, with the real model ----------------------------------------------------

def test_what_is_said_in_a_real_recording_is_found_and_opened(workers, tmp_path, monkeypatch, record_property):
    model, clip = real_model(), recording("jacket-75d32149ff.wav")
    if not (model and clip):
        pytest.skip("the speech model or the recording is not on this computer")
    use_model(monkeypatch, Path(model))
    monkeypatch.setattr(daemon_module, "MEDIA_MODULE", "measured_media")
    root = tmp_path / "calls"
    put(root, {"call.wav": Path(clip).read_bytes(), "readme.md": "# Calls\n\nRecordings of the earnings calls.\n"})
    with running(root) as daemon:
        served = read_all(daemon)
        answer = ask(daemon, "atlas_map", query="NVIDIA 117", modality="audio")
        [hit] = [f for f in answer["media"]["found"] if f["kind"] == "audio_transcript"]
        assert hit["ptr_id"].startswith("mptr:") and "#audio:t=0-" in hit["ptr_id"] and hit["text"].startswith("[00:00.000\u201300:13.")
        assert "render=true" not in answer["hint"]
        about = ask(daemon, "atlas_open", ptr_id=hit["ptr_id"])
        [said] = about["observations"]
        assert all(word in said["text"] for word in ("NVIDIA", "89", "117", "75")), said
        assert about["trust_tier"] == "derived_untrusted" and about["transcript_verified"] is False
        assert about["raw_sha256"] == hashlib.sha256(Path(clip).read_bytes()).hexdigest() and "render" not in about["hint"]
        assert about["transcription"] == {"stt_status": "complete", "done_ms": 13600, "total_ms": 13600}
        whole = ask(daemon, "atlas_open", ptr_id=pointer(daemon, "call.wav", "audio"))["observations"]
        assert [o["kind"] for o in whole] == ["audio_activity", "audio_transcript"] and whole[0]["transcript_text"] is None

        bad = hit["ptr_id"].partition("#")[0] + "#audio:t=0-5000"  # nobody ever transcribed this range
        assert refused(daemon, bad) == "stale_media_pointer"
        (root / "call.wav").write_bytes(wav(RISE))
        until(lambda: daemon.bundle.media_census.media_rev > served.media_census.media_rev, "the new recording is listed")
        assert refused(daemon, hit["ptr_id"]) == "stale_media_pointer"
        assert daemon.bundle.generation == served.generation
    receipts = [json.loads(line) for line in Path(os.environ["TEST_RECEIPT"]).read_text().splitlines()]
    assert any(r["onnx"] for r in receipts) and not any(r["torch"] for r in receipts)
    peak = max(r["peak"] for r in receipts if r["onnx"]) / 2**20
    record_property("peak_working_set_mib", round(peak, 1))
    print(f"\npeak working set of the worker: {peak:.1f} MiB\ntranscript: {said['text']}")
    assert peak < 400


# --- 2. nothing is made up where nobody speaks ------------------------------------------------

def test_tones_noise_and_silence_never_reach_the_model(monkeypatch):
    says = Says(monkeypatch, [])
    t = np.arange(RATE * 60) / RATE
    for sound in (0.3 * np.sin(2 * np.pi * 440 * t), np.random.default_rng(1).normal(0, 0.1, t.size), quiet(60)):
        for part in (sound[:RATE * 3], sound):
            out = turns(wav(part, 2))
            assert not any(o["observations"] or o["gaps"] for o in out) and out[-1]["next_sample"] == part.size
    assert says.starts == []


# --- 3. no model, or not the right one --------------------------------------------------------

def tampered(folder):
    put(folder, {name: "not the model" for name in _moonshine.FILES})
    return folder


def test_a_model_is_found_offline_and_only_with_the_pinned_bytes(workers, tmp_path, monkeypatch):
    def none(*a, **k):
        raise AssertionError("the network was used")
    monkeypatch.setattr(socket, "socket", none)
    monkeypatch.setattr(socket, "getaddrinfo", none)
    own, hub = tmp_path / "home" / ".cache" / "latent-atlas" / "moonshine-tiny-hybrid", tmp_path / "hf"
    assert _moonshine.find_model() == ("model_missing", None)
    pinned = {name: hashlib.sha256(name.encode()).hexdigest() for name in _moonshine.FILES}
    put(hub / SNAPSHOT, {name: name for name in pinned})
    monkeypatch.setenv("HF_HOME", str(hub))
    assert _moonshine.find_model() == ("model_invalid", None)  # not the bytes that are pinned
    monkeypatch.setattr(_moonshine, "FILES", pinned)
    assert _moonshine.find_model() == ("ready", hub / SNAPSHOT)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "elsewhere"))
    assert _moonshine.find_model() == ("model_missing", None)
    monkeypatch.delenv("HF_HUB_CACHE")
    put(own, {name: name for name in pinned})
    assert _moonshine.find_model() == ("ready", own)
    for wrong in (tampered(tmp_path / "wrong"), tmp_path / "absent"):  # one that was asked for is never replaced by another
        monkeypatch.setenv(_moonshine.MODEL_DIR_ENV, str(wrong))
        assert _moonshine.find_model() == ("model_invalid", None)
    monkeypatch.setenv(_moonshine.SWITCH_ENV, "off")
    assert _moonshine.find_model() == ("disabled", None)


@pytest.mark.parametrize("status", ["model_missing", "model_invalid", "disabled"])
def test_without_a_model_sound_is_still_located_and_nothing_goes_online(workers, tmp_path, monkeypatch, status):
    network = tmp_path / "network.txt"
    put(workers, {"sitecustomize.py": WATCH})
    monkeypatch.setenv("TEST_NETWORK", str(network))
    if status == "model_invalid":
        monkeypatch.setenv(_moonshine.MODEL_DIR_ENV, str(tampered(tmp_path / "wrong")))
    elif status == "disabled":
        monkeypatch.setenv(_moonshine.SWITCH_ENV, "off")
    root = tmp_path / "calls"
    put(root, {"call.wav": wav(TALK)})
    [asked] = run(audio_wavs=[task(root / "call.wav", start_sample=0)])
    assert (asked["status"], asked["stt_status"], asked["next_sample"], asked["observations"]) == ("ok", status, 0, [])
    with running(root) as daemon:
        assert read_all(daemon).media_obs.transcript_progress["call.wav"][2]["next_sample"] == 0
        about = ask(daemon, "atlas_open", ptr_id=pointer(daemon, "call.wav", "audio"))
        [heard] = about["observations"]
        assert heard["kind"] == "audio_activity" and heard["acoustic_occurrences"]
        assert about["transcription"]["stt_status"] == status and "render" not in about["hint"]
    if status == "model_invalid":
        done = subprocess.run([sys.executable, "-m", "atlas.entrypoint", "selftest"], capture_output=True, text=True, cwd=REPO,
                              env={**os.environ, "PYTHONPATH": os.pathsep.join((str(workers), str(REPO)))}, timeout=120)
        assert done.returncode == 0, done.stdout + done.stderr
    assert not network.exists(), network.read_text()


def link(at, to):
    """A link to a folder that needs no privilege on Windows."""
    at.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(to), str(at))
    else:
        at.symlink_to(to, target_is_directory=True)


@pytest.fixture
def pinned(workers, monkeypatch):
    """Names as contents, so that a model with the pinned bytes can be made anywhere."""
    monkeypatch.setattr(_moonshine, "FILES", {name: hashlib.sha256(name.encode()).hexdigest() for name in _moonshine.FILES})
    return lambda folder, *but: put(folder, {name: name for name in _moonshine.FILES if not name.startswith(tuple(but) or "-")})


def test_a_link_that_leads_out_of_the_folder_of_the_model_is_refused(pinned, tmp_path, monkeypatch):
    outside, chosen, own = tmp_path / "outside", tmp_path / "chosen", tmp_path / "home" / ".cache" / "latent-atlas" / "moonshine-tiny-hybrid"
    pinned(outside)  # the very bytes that are pinned: only the place is wrong
    for folder in (chosen, own):
        pinned(folder, "onnx/")
        link(folder / "onnx", outside / "onnx")
    assert _moonshine.find_model() == ("model_invalid", None)
    monkeypatch.setenv(_moonshine.MODEL_DIR_ENV, str(chosen))
    assert _moonshine.find_model() == ("model_invalid", None)
    with pytest.raises(PermissionError):
        _moonshine._read(chosen, _moonshine.ENCODER)
    inside = tmp_path / "inside"  # one that stays in the folder is fine, and so is a link to the folder itself
    pinned(inside, "onnx/")
    pinned(inside / "real")
    link(inside / "onnx", inside / "real" / "onnx")
    link(tmp_path / "alias", inside)
    for folder in (inside, tmp_path / "alias"):
        monkeypatch.setenv(_moonshine.MODEL_DIR_ENV, str(folder))
        assert _moonshine.find_model() == ("ready", folder)


def test_links_of_the_hugging_face_cache_may_lead_to_its_own_blobs_only(pinned, tmp_path, monkeypatch):
    repo = tmp_path / "hf" / SNAPSHOT.parents[1]
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    pinned(tmp_path / "hf" / SNAPSHOT, "onnx/")
    pinned(repo / "blobs")
    link(tmp_path / "hf" / SNAPSHOT / "onnx", repo / "blobs" / "onnx")
    assert _moonshine.find_model() == ("ready", tmp_path / "hf" / SNAPSHOT)
    monkeypatch.setenv(_moonshine.MODEL_DIR_ENV, str(tmp_path / "hf" / SNAPSHOT))  # a folder that was named has no such rule
    assert _moonshine.find_model() == ("model_invalid", None)
    monkeypatch.delenv(_moonshine.MODEL_DIR_ENV)
    other = tmp_path / "hf" / "hub" / "models--someone--else"
    pinned(other)
    (tmp_path / "hf" / SNAPSHOT / "onnx").unlink() if os.name != "nt" else os.rmdir(tmp_path / "hf" / SNAPSHOT / "onnx")
    link(tmp_path / "hf" / SNAPSHOT / "onnx", other / "onnx")
    assert _moonshine.find_model() == ("model_invalid", None)


@pytest.mark.parametrize("path", [r"\\server\share\model", "//server/share/model", r"\/server/share/model", r"\\?\UNC\server\share\model",
                                  r"\??\UNC\server\share\model"])
def test_a_model_on_another_computer_is_refused_without_a_look_at_it(workers, tmp_path, monkeypatch, path):
    put(tmp_path / "probe", {"probe_env.py": "import json, os\nprint(json.dumps({'ok': True, 'path': os.environ['ATLAS_STT_MODEL_DIR']}))"})
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "probe"))
    looked = []

    def guard(where, name):
        real = getattr(where, name)

        def call(at, *a, **k):
            if isinstance(at, (str, Path)) and "server" in str(at):
                looked.append((name, str(at)))
                raise AssertionError(f"{name} was asked about {at}")
            return real(at, *a, **k)
        monkeypatch.setattr(where, name, call)

    for where, name in ((os, "stat"), (os, "lstat"), (os.path, "realpath"), (builtins, "open"), (Path, "resolve"), (Path, "stat"), (io, "open")):
        guard(where, name)
    monkeypatch.setenv(_moonshine.MODEL_DIR_ENV, path)
    assert _moonshine.find_model() == ("model_invalid", None)
    done = worker_sup.WorkerSupervisor().run_job("probe_env", {})
    assert done.status == "ok" and done.payload["path"] == path  # as it was, so that the worker refuses it too
    monkeypatch.delenv(_moonshine.MODEL_DIR_ENV)
    monkeypatch.setenv("HF_HOME", path)
    assert _moonshine.find_model() == ("model_invalid", None)
    assert looked == []


def test_a_link_to_another_computer_is_refused_before_resolution(tmp_path, monkeypatch):
    folder, linked = tmp_path / "model", [tmp_path / "model" / _moonshine.ENCODER]
    monkeypatch.setattr(os.path, "islink", lambda path: Path(path) == linked[0])
    monkeypatch.setattr(os, "readlink", lambda path: r"\\server\share\model.onnx")

    def resolved(*args, **kwargs):
        raise AssertionError("a network link was resolved")

    monkeypatch.setattr(Path, "resolve", resolved)
    with pytest.raises(PermissionError):
        _moonshine._place(folder, _moonshine.ENCODER)
    linked[0] = folder
    monkeypatch.setenv(_moonshine.MODEL_DIR_ENV, str(folder))
    with pytest.raises(PermissionError):
        worker_sup._Tree("never_started")


def test_the_model_is_made_from_the_very_bytes_that_were_checked(pinned, tmp_path, monkeypatch):
    folder, made = tmp_path / "chosen", []
    about = json.dumps({"decoder_num_attention_heads": 8, "decoder_start_token_id": 1, "eos_token_id": 2, "decoder_num_hidden_layers": 6,
                        "decoder_num_key_value_heads": 8, "hidden_size": 288, "vocab_size": 32768})
    pinned(folder)
    put(folder, {"config.json": about})
    monkeypatch.setitem(_moonshine.FILES, "config.json", hashlib.sha256(about.encode()).hexdigest())
    class SlottedSession:
        __slots__ = ()

        def get_outputs(self):
            return []

    session = lambda model, **k: made.append(model) or SlottedSession()
    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(SessionOptions=types.SimpleNamespace, InferenceSession=session))
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=types.SimpleNamespace(from_str=made.append)))
    monkeypatch.setenv(_moonshine.MODEL_DIR_ENV, str(folder))
    _moonshine.Transcriber(folder)
    assert made == ["tokenizer.json", _moonshine.ENCODER.encode(), _moonshine.DECODER.encode()]

    status, found = _moonshine.find_model()
    encoder = folder / _moonshine.ENCODER
    times = encoder.stat()
    encoder.write_bytes(_moonshine.ENCODER.encode()[::-1])  # as long and as old as the right one: only its bytes tell
    os.utime(encoder, ns=(times.st_atime_ns, times.st_mtime_ns))
    assert status == "ready" and _moonshine.find_model() == (status, found)
    made.clear()
    _moonshine.load.cache_clear()
    out = read(long_talk(30))
    assert (out["stt_status"], out["next_sample"], out["gaps"], out["observations"]) == ("model_invalid", 0, [], [])
    assert made == ["tokenizer.json"]  # nothing was made of the other bytes


def test_the_worker_finds_a_model_named_by_a_relative_path(tmp_path, monkeypatch):
    from atlas import mcp_living, worker_sup
    put(tmp_path, {"probe_env.py": "import json, os\nprint(json.dumps({'ok': True, **{k: os.environ.get(k) for k in "
                                   f"{_moonshine.PATH_ENVS!r}}}}}))"})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    for name in _moonshine.PATH_ENVS:
        monkeypatch.setenv(name, os.path.join("models", name))
    expected = {name: str(tmp_path / "models" / name) for name in _moonshine.PATH_ENVS}
    payload = worker_sup.WorkerSupervisor().run_job("probe_env", {}).payload
    assert {k: payload[k] for k in expected} == expected
    assert expected.items() <= mcp_living.absolute_model_paths().items()


# --- 4. long recordings -----------------------------------------------------------------------

def test_a_long_recording_is_cut_at_pauses_and_every_part_is_transcribed_once(monkeypatch):
    says = Says(monkeypatch, [f"part {n}" for n in range(9)])
    sound = long_talk(165)
    out = turns(sound)
    found = [o for turn in out for o in turn["observations"]]
    assert len(out) == 3 and [o["text_excerpt"] for o in found] == [f"part {n}" for n in range(len(found))]
    cuts = [*(start for start, _ in spans(found)), 165_000]
    assert cuts[0] == 0 and spans(found) == list(zip(cuts, cuts[1:]))  # each begins where the last one ends
    assert all(23_000 <= b - a <= 25_000 for a, b in spans(found)[:-1])
    pcm = np.abs(media_worker.parse_wav(sound).mono_slice(0, 165 * RATE))
    assert all(pcm[at * 16 - 800:at * 16 + 800].max() < 1e-3 for at in cuts[1:-1])  # in a pause, not in a word
    steady = 0.3 * np.sin(2 * np.pi * np.cumsum(300 + 200 * np.sin(np.arange(RATE * 30) / RATE * 7)) / RATE)  # never pauses
    assert media_worker.speech_window(media_worker.parse_wav(wav(steady, 2)), 0) == (25 * RATE, True)


@pytest.mark.parametrize("seam", [0, 1, 2, 3, 4])
def test_a_secret_that_runs_into_the_next_window_is_blanked_in_both(monkeypatch, seam):
    texts = [f"part {n}" for n in range(9)]
    texts[seam], texts[seam + 1] = "the new password:", f"{SECRET} and nothing else"
    Says(monkeypatch, texts)
    found = [o for turn in turns(long_talk(165)) for o in turn["observations"]]  # the seam after window 2 is between two requests
    assert len(found) == 7 and SECRET not in json.dumps(found) and found[seam + 1]["metadata"]["secret_hits"]
    assert found[seam + 1]["text_excerpt"].isspace()  # an unquoted value goes on to the end of its line
    assert "part 6" in found[6]["text_excerpt"]


@pytest.mark.parametrize("reason", ["repeat_loop", "missing_eos", "invalid_output", "empty_output"])
def test_text_beside_a_window_that_was_not_understood_is_withheld(monkeypatch, reason):
    texts = [f"part {n}" for n in range(9)]
    texts[3] = _moonshine.Abstained(reason)
    Says(monkeypatch, texts)
    out = turns(long_talk(165))
    assert [o["text_excerpt"] for turn in out for o in turn["observations"]] == ["part 0", "part 1", "part 5", "part 6"]
    assert [g[2] for turn in out for g in turn["gaps"]] == ["context_unscanned", reason, "context_unscanned"]
    Says(monkeypatch, [f"part {n}" for n in range(9)])
    alone = read(long_talk(165), start=24 * RATE)  # nothing is known of what comes before it
    assert alone["gaps"][0][2] == "context_unscanned" and [o["text_excerpt"] for o in alone["observations"]] == ["part 2", "part 3"]


def test_a_window_that_could_not_be_finished_is_left_for_the_next_request(monkeypatch):
    texts = [f"part {n}" for n in range(9)]
    texts[2] = _moonshine.Abstained("deadline")
    Says(monkeypatch, texts)
    out = read(long_talk(165))
    assert [o["text_excerpt"] for o in out["observations"]] == ["part 0"] and out["gaps"] == [] and not out["complete"]
    texts[1] = RuntimeError("no memory")
    out = read(long_talk(165))
    assert out["next_sample"] == 0 and not out["observations"] and not out["gaps"]  # its neighbour was not read: not a word


def silent_in(window, seconds=165):
    """`long_talk` in which nothing at all is heard in one window."""
    sound, at = media_worker.parse_wav(long_talk(seconds)), 0
    pcm = sound.mono_slice(0, sound.samples)
    for n in range(window + 1):
        begin, at = at, media_worker.speech_window(sound, at)[0]
    pcm[begin:at] = 0
    return wav(pcm, 2)


@pytest.mark.parametrize("between", ["empty_output", "silence"])
@pytest.mark.parametrize("label", [0, 1, 2, 3])
def test_a_secret_said_after_a_window_without_words_never_leaves_the_worker(monkeypatch, between, label):
    texts = [f"part {n}" for n in range(9)]
    texts[label], texts[label + 2] = "the new password:", f"{SECRET} and nothing else"
    if between == "empty_output":
        texts[label + 1] = _moonshine.Abstained("empty_output")
    sound = long_talk(165) if between == "empty_output" else silent_in(label + 1)
    says = Says(monkeypatch, texts)
    out = turns(sound)
    assert SECRET not in json.dumps(out) and round(says.starts[-1] / RATE / 24.5) == 6
    told = [o["text_excerpt"] for turn in out for o in turn["observations"]]
    if between == "silence":  # it hides nothing, so all but the line of the secret is still told
        assert len(told) == 6 and told[label + 1].isspace() and told[-1] == "part 6"
        assert [o for turn in out for o in turn["observations"]][label + 1]["metadata"]["secret_hits"]
    else:
        assert "the new password:" not in told and [g[2] for turn in out for g in turn["gaps"]] == [
            "context_unscanned", "empty_output", "context_unscanned"]


@pytest.mark.parametrize("between", ["empty_output", "silence"])
def test_a_secret_said_after_a_window_without_words_is_kept_nowhere(speaking, tmp_path, monkeypatch, between):
    """Window 2 has no words and is the last of the first request; what window 1 says makes window 3 a secret."""
    root, says, replies, merge = tmp_path / "calls", tmp_path / "says.json", [], daemon_module.Daemon._merge_speech
    says.write_text(json.dumps({"1": "the new password:", "3": f"{SECRET} and more", **({"2": ""} if between == "empty_output" else {})}))
    monkeypatch.setenv("TEST_SAYS", str(says))
    monkeypatch.setattr(daemon_module.Daemon, "_merge_speech", lambda self, *a: replies.append(a[1].payload) or merge(self, *a))
    put(root, {"long.wav": long_talk(165) if between == "empty_output" else silent_in(2)})
    with running(root) as daemon:
        state = read_all(daemon).media_obs.transcript_progress["long.wav"][2]
        assert state["next_sample"] == state["samples"] and len(replies) == 3
        kept = (root / ".atlas" / MediaObservationStore.FILENAME).read_text()
        assert "nothing else" in kept and "nothing else" in json.dumps(replies)
        found = ask(daemon, "atlas_map", query=f"{SECRET} password more", modality="audio")
        whole = ask(daemon, "atlas_open", ptr_id=pointer(daemon, "long.wav", "audio"))
        for shown in (kept, json.dumps(replies), json.dumps(found["media"]["found"]), json.dumps(whole)):
            assert SECRET not in shown


def test_long_silence_does_not_hide_what_was_said_before_it(monkeypatch):
    texts = {0: "the new password:", 6: f"{SECRET} and nothing else"}
    sound = np.concatenate([np.tile(TALK, 12), quiet(120), np.tile(TALK, 12)])
    Says(monkeypatch, [texts.get(n, "part") for n in range(9)])
    out = turns(wav(sound, 2))
    assert len(out) >= 2 and SECRET not in json.dumps(out) and sum(len(turn["observations"]) for turn in out) >= 2


def test_long_trailing_silence_is_scanned_linearly(monkeypatch):
    Says(monkeypatch, ["words"])
    sound = wav(np.concatenate([TALK, quiet(900)]), 2)
    scanned, window = [], media_worker.speech_window

    def counted(wav, start):
        scanned.append(start)
        return window(wav, start)

    monkeypatch.setattr(media_worker, "speech_window", counted)
    out = turns(sound)
    assert out[-1]["complete"] and sum(len(turn["observations"]) for turn in out) == 1
    assert len(scanned) <= math.ceil(902 / media_worker.STT_WINDOW_S) + 2 * len(out)
    assert scanned.count(0) == len(out)  # the speech context, plus each unreleased frontier once more
    assert all(scanned.count(start) <= 2 for start in set(scanned) if start)


def test_a_deadline_during_silence_resumes_without_going_backwards(monkeypatch):
    Says(monkeypatch, ["words"])
    sound = wav(np.concatenate([TALK, quiet(900)]), 2)
    parsed = media_worker.parse_wav(sound)
    start = media_worker.speech_window(parsed, 0)[0]
    clock = [0.0]

    def monotonic():
        clock[0] += 1
        return clock[0] - 1

    with monkeypatch.context() as patch:
        patch.setattr(media_worker, "time", types.SimpleNamespace(monotonic=monotonic))
        result = {"observations": []}
        media_worker.read_speech(parsed, {"start_sample": start, "context_sample": 0}, result, 2)
    assert start < result["next_sample"] < parsed.samples and not result["complete"]
    resumed = read(sound, result["next_sample"], result["context_sample"])
    assert resumed["next_sample"] > result["next_sample"]


# --- memory -----------------------------------------------------------------------------------

def many_channels(seconds=43, channels=8, rate=192_000):
    """One byte per sample, the most that fits in a file of this length: a voice-like sweep, then a pause, again and again."""
    t = np.arange(rate * 2) / rate
    phase = 2 * np.pi * np.cumsum(3000 + 2000 * np.sin(2 * np.pi * 2.5 * t)) / rate
    voice = 0.5 * sum(np.sin(k * phase) / k for k in (1, 2, 3)) * (t < 1.5)
    second = np.round(np.clip(voice, -1, 1) * 100 + 128).astype(np.uint8).repeat(channels).tobytes()
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setnchannels(channels), f.setsampwidth(1), f.setframerate(rate)
        f.writeframes((second * (seconds // 2 + 1))[:seconds * rate * channels])
    return out.getvalue()


def test_a_recording_with_many_channels_at_a_high_rate_needs_little_memory(workers, tmp_path, monkeypatch, record_property):
    if not (model := real_model()):
        pytest.skip("the speech model is not on this computer")
    use_model(monkeypatch, Path(model))
    path = tmp_path / "many.wav"
    path.write_bytes(many_channels())
    assert 62 * 2**20 < path.stat().st_size <= media_worker.MAX_INPUT_BYTES
    for more in ({}, {"start_sample": 0}):
        request = {"custody": {"generation": 1, "media_rev": 1, "policy_digest": "d"}, "audio_wavs": [task(path, **more)]}
        result = WorkerSupervisor().run_job("measured_media", request)
        [found] = result.payload["results"]
        assert found["status"] == "ok", found
        if not more:
            assert found["observations"][0]["metadata"]["activity_status"] == "active"
    assert found["stt_status"] == "ready" and found["complete"], found
    receipts = [json.loads(line) for line in Path(os.environ["TEST_RECEIPT"]).read_text().splitlines()]
    assert [r["onnx"] for r in receipts] == [False, True]  # the model was used, so this was not silence
    peaks = [round(r["peak"] / 2**20, 1) for r in receipts]
    record_property("peak_working_set_mib", peaks)
    print(f"\npeak working set of the worker: {peaks} MiB")
    assert max(peaks) < 400


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_channels_are_mixed_a_part_at_a_time_and_exactly(width):
    raw = np.random.default_rng(width).integers(0, 256, (media_worker.BLOCK_FRAMES * 2 + 77) * 3 * width, np.uint8).tobytes()
    sound = media_worker.Wav(memoryview(raw), 3, 48_000, width)
    parts = [int.from_bytes(raw[i:i + width], "little", signed=width > 1) for i in range(0, 5 * 3 * width, width)]
    low, scale = (128, 128) if width == 1 else (0, 2 ** (8 * width - 1))
    expected = [np.mean([(p - low) / scale for p in parts[i:i + 3]]) for i in range(0, 15, 3)]
    whole = sound.mono_slice(0, sound.samples)
    assert whole.dtype == np.float32 and whole.size == sound.samples and np.allclose(whole[:5], expected, atol=1e-6)
    for a, b in ((0, 1), (5, 5), (65_530, 65_545), (100, sound.samples)):
        assert np.array_equal(sound.mono_slice(a, b), whole[a:b])


def test_the_sound_for_the_model_is_made_in_little_memory():
    pytest.importorskip("scipy")
    raw = bytes(8 * 192_000 * 25)
    sound = media_worker.Wav(memoryview(raw), 8, 192_000, 1)
    media_worker._speech_input(sound, 0, 1000)  # what is imported is not counted
    tracemalloc.start()
    heard = media_worker._speech_input(sound, 0, sound.samples)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert heard.dtype == np.float32 and heard.size == 25 * 16_000 and peak < 64 * 2**20, peak


# --- what the model may not get away with -----------------------------------------------------

class Script:
    """The three parts of a model, of which the decoder says the given tokens one by one."""

    def __init__(self, tokens, spoil=None):
        self.left, self.steps, self.spoil = list(tokens), 0, spoil

    def run(self, _, inputs):
        if "input_values" in inputs:
            assert inputs["input_values"].dtype == np.float32 and inputs["input_values"].shape[0] == 1
            return [np.zeros((1, 4, 288), np.float32)]
        assert inputs["use_cache_branch"][0] == (self.steps > 0) and inputs["past_key_values.0.decoder.key"].shape[2] == self.steps
        self.steps += 1
        logits = np.zeros((1, 1, 32768), np.float32)
        logits[0, -1, self.left.pop(0) if self.left else self.steps + 100] = 1
        if self.spoil == self.steps:
            logits[0, -1, 5] = np.nan
        return [logits, *(np.zeros((1, 8, self.steps, 36), np.float32) for _ in range(24))]

    def id_to_token(self, token):
        return str(token) if token < 32000 else None

    def decode(self, ids):
        return " ".join(map(str, ids)) if ids != [77] else "  "


def scripted(tokens, **more):
    model = _moonshine.Transcriber.__new__(_moonshine.Transcriber)
    model.encoder = model.decoder = model.tokenizer = script = Script(tokens, **more)
    model.vocabulary = 32768
    model.outputs = ["logits", *(f"present.{n}.{s}.{p}" for n in range(6) for s in ("decoder", "encoder") for p in ("key", "value"))]
    return model, script


def test_loops_and_unfinished_or_broken_output_are_discarded():
    sound, eos = np.zeros(2 * 16_000, np.float32), _moonshine.EOS

    def reason(tokens, deadline=math.inf, **more):
        model, script = scripted(tokens, **more)
        with pytest.raises(_moonshine.Abstained) as caught:
            model.transcribe(sound, deadline)
        return caught.value.reason, script.steps

    assert scripted([10, 11, 11, 11, 12, eos])[0].transcribe(sound, math.inf) == "10 11 11 11 12"
    assert scripted([5, 6, 5, 6, 7, eos])[0].transcribe(sound, math.inf) == "5 6 5 6 7"
    assert reason([10, 11, 11, 11, 11, eos]) == ("repeat_loop", 5)
    assert reason([9, 5, 6, 5, 6, 5, 6, eos]) == ("repeat_loop", 7)
    assert reason([*range(20, 28)] * 3 + [eos]) == ("repeat_loop", 24)
    limit = _moonshine.token_limit(2.0)
    assert limit == 28 and _moonshine.token_limit(25.0) == 166 and _moonshine.token_limit(60.0) == 166
    assert len(scripted([*range(20, 20 + limit), eos])[0].tokens(sound, math.inf)) == limit
    assert reason([]) == ("missing_eos", limit + 1)
    assert reason([10, 11, 12, eos], spoil=3) == ("invalid_output", 3)
    assert reason([10, 32001, eos])[0] == reason([10, _moonshine.BOS, eos])[0] == "invalid_output"
    assert reason([eos])[0] == reason([77, eos])[0] == "empty_output"
    assert reason([10, eos], deadline=time.monotonic() - 1) == ("deadline", 0)


@pytest.mark.parametrize("deadline,steps", [(0.5, 1), (1.5, 2), (2.5, 3)])
def test_text_that_is_ready_only_after_the_deadline_is_discarded(monkeypatch, deadline, steps):
    """Every step takes a second by this clock; the third ends the text."""
    model, script = scripted([10, 11, _moonshine.EOS])
    monkeypatch.setattr(_moonshine, "time", types.SimpleNamespace(monotonic=lambda: float(script.steps)))
    with pytest.raises(_moonshine.Abstained) as caught:
        model.transcribe(np.zeros(2 * 16_000, np.float32), deadline)
    assert (caught.value.reason, script.steps) == ("deadline", steps)
    model, script = scripted([10, 11, _moonshine.EOS])
    assert model.transcribe(np.zeros(2 * 16_000, np.float32), 3.5) == "10 11"


# --- what is kept -----------------------------------------------------------------------------

def world():
    census, store = MediaCensus(GEN), MediaObservationStore(GEN)
    census.update(GEN, {"a.wav": ("1" * 64, 10), "b.png": ("2" * 64, 10)})
    return census, store


def transcript(store, census, text, at=0, spec="moonshine.v1:x", **about):
    return store.add(census, census.sources["a.wav"], modality="audio_transcript", locator=f"audio:t={at}-{at + 9}", extractor_spec=spec,
                     text_excerpt=text, metadata={"start_ms": at, "end_ms": at + 9, "stt_status": "ok", **about})


def test_a_secret_said_aloud_is_blanked_and_makes_no_verdict_about_pixels():
    census, store = world()
    record = store.get(transcript(store, census, f"the password: {SECRET}", secret_hits=1), census)
    assert SECRET not in json.dumps(record) and record["metadata"]["secret_hits"] >= 1 and not store.pixel_verdicts
    with pytest.raises(ValueError):
        store.add(census, census.sources["a.wav"], modality="audio_transcript", locator="audio", extractor_spec="x")


def test_another_model_makes_only_transcripts_obsolete(tmp_path):
    census, store = world()
    sound, image = census.sources["a.wav"], census.sources["b.png"]
    kept = store.add(census, image, modality="image_ocr", locator="image", extractor_spec="t", text_excerpt="revenue")
    transcript(store, census, "revenue rose")
    store.mark_page_extracted(census, sound, 0, "unknown")
    store.begin_transcript(census, sound, "moonshine.v1:x", rate=1000, samples=100)
    store.advance_transcript(census, sound, "moonshine.v1:x", next_sample=60, context_sample=20, gaps=[[20, 60, "repeat_loop"]])
    for backwards in (60, 10, 101):
        with pytest.raises(ValueError):
            store.advance_transcript(census, sound, "moonshine.v1:x", next_sample=backwards, context_sample=None)
    store.save(tmp_path)
    again = MediaObservationStore.load(tmp_path, GEN)
    assert again.load_status == "ok" and again.transcript_progress == store.transcript_progress
    again.retire_transcripts("moonshine.v1:x")
    assert len(again.observations) == 2 and again.transcript_state(sound)["next_sample"] == 60
    again.retire_transcripts("moonshine.v1:y")
    assert list(again.observations) == [kept] and again.page_progress == store.page_progress
    assert again.transcript_state(sound) == {"stt_spec": "moonshine.v1:y", "rate": 1000, "samples": 100, "next_sample": 0,
                                             "context_sample": None, "gaps": []}
    census.update(GEN, {"a.wav": ("3" * 64, 10), "b.png": ("2" * 64, 10)})
    store.on_corpus_delta(GEN, census)
    assert store.transcript_progress == {} and list(store.observations) == [kept]


def test_the_secrets_in_a_file_of_the_previous_release_are_not_lost(tmp_path):
    """Written here by hand, field by field, as that release did: it knew nothing of transcripts."""
    census, _ = world()
    policy = hashlib.sha256(media_obs.canonical_json({**media_obs.POLICY, "schema_ver": "media_obs.v2"})).hexdigest()
    payload = {"schema": "atlas.media_obs.v1", "generation": list(GEN), "policy_digest": policy, "observations": {}, "page_sig_hints": {},
               "page_progress": {}, "pixel_verdicts": {"b.png": [census.sources["b.png"].occurrence_id, "2" * 64, {"image": "secret"}]},
               "next_seq": 1, "shed_records": 0}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    (tmp_path / MediaObservationStore.FILENAME).write_bytes(
        f'{{"payload":{text},"sha256":"{hashlib.sha256(text.encode()).hexdigest()}"}}\n'.encode())
    store = MediaObservationStore.load(tmp_path, GEN)
    assert store.load_status == "policy_mismatch" and store.pixel_inspection(census, "b.png", "image") == "secret"


def test_what_was_done_of_recordings_survives_any_shedding_and_stays_small(tmp_path, monkeypatch):
    census, store = world()
    sound, spec = census.sources["a.wav"], "moonshine.v1:" + "f" * 16
    store.begin_transcript(census, sound, spec, rate=1000, samples=3_600_000)
    for n in range(1, 145):  # an hour in which every other window failed, each for another reason than the one before
        gaps = [[n * 25_000 - 25_000, n * 25_000, "context_unscanned" if n % 4 else "invalid_output"]] if n % 2 else []
        store.advance_transcript(census, sound, spec, next_sample=n * 25_000, context_sample=None, gaps=gaps)
    transcript(store, census, "revenue rose", at=30_000, spec=spec)
    done = store.transcript_state(sound)
    assert len(done["gaps"]) == media_obs.MAX_STT_GAPS and len(done["gaps"]) + done["gaps_omitted"] == 72
    assert len(json.dumps(store.transcript_progress)) < media_obs.STT_ENTRY_BYTES
    for _ in range(10):
        store._shed()
    after = store.transcript_state(sound)
    assert not store.observations and (after["next_sample"], after["gaps_omitted"]) == (3_600_000, done["gaps_omitted"] + 1)
    store.begin_transcript(census, sound, spec, rate=1000, samples=3_600_000)  # looked at again, it is not begun again
    assert store.transcript_state(sound) == after
    store.save(tmp_path)
    assert MediaObservationStore.load(tmp_path, GEN).transcript_progress == store.transcript_progress
    together = media_obs._with_gaps({"gaps": [[0, 5, "failed"]]}, [[5, 9, "failed"], [9, 12, "not_kept"], [20, 30, "not_kept"]])
    assert together == {"gaps": [[0, 9, "failed"], [9, 12, "not_kept"], [20, 30, "not_kept"]]}


def test_so_many_recordings_are_followed_as_fit(tmp_path):
    census, store = MediaCensus(GEN), MediaObservationStore(GEN)
    folder = "a" * 200  # long names leave room for fewer
    census.update(GEN, {f"{folder}/{n:05}.wav": (f"{n:064x}", 10) for n in range(media_obs.MAX_STT_PROGRESS + 100)})
    begun = {}
    for sid, source in census.sources.items():
        begun[sid] = [source.occurrence_id, source.raw_sha256, {"stt_spec": "moonshine.v1:x", "rate": 1000, "samples": 3_600_000,
                      "next_sample": 3_600_000, "context_sample": 3_575_000,
                      "gaps": [[3_500_000 + n, 3_500_001 + n, "context_unscanned"] for n in range(8)], "gaps_omitted": 136}]
        store.transcript_progress = begun
        if len(begun) > 3000 and store.stt_progress_capped:
            break
    assert 3000 < len(begun) < media_obs.MAX_STT_PROGRESS
    late = next(s for sid, s in census.sources.items() if sid not in begun)
    store.begin_transcript(census, late, "moonshine.v1:x", rate=1000, samples=10)
    assert store.transcript_state(late) is None and len(store.transcript_progress) == len(begun)
    store.save(tmp_path)  # even each at its largest, they fit
    assert MediaObservationStore.load(tmp_path, GEN).transcript_progress == begun

def test_byte_capped_recording_stays_overflow_after_sidecar_shedding():
    census, store = MediaCensus(GEN), MediaObservationStore(GEN)
    folder = "a" * 200
    census.update(GEN, {f"{folder}/{n:05}.wav": (f"{n:064x}", 10) for n in range(media_obs.MAX_STT_PROGRESS + 1)})
    for sid, source in census.sources.items():
        store.transcript_progress[sid] = [source.occurrence_id, source.raw_sha256, {
            "stt_spec": "moonshine.v1:x", "rate": 1000, "samples": 3_600_000, "next_sample": 3_600_000,
            "context_sample": 3_575_000,
            "gaps": [[3_500_000 + n, 3_500_001 + n, "context_unscanned"] for n in range(8)], "gaps_omitted": 136}]
        if store.stt_progress_capped:
            break
    assert len(store.transcript_progress) == 3886 < media_obs.MAX_STT_PROGRESS
    extra = next(s for sid, s in census.sources.items() if sid not in store.transcript_progress)
    store.page_progress[extra.source_id] = [*extra[1:3], [0]]
    store._shed()
    assert not store.page_progress and store.stt_overflow(extra)

    daemon = daemon_module.Daemon.__new__(daemon_module.Daemon)
    daemon.read_only, daemon.media_waits, daemon.media_tries, daemon.page_sigs, daemon.spoke = False, {}, collections.Counter(), {}, False
    assert mcp_living._transcription(daemon, store, extra) == {
        "stt_status": "failed", "blocked": True, "reason": "too_many_recordings"}
    seen = types.SimpleNamespace(media_census=census, media_obs=store, pin=types.SimpleNamespace(source_obs={}))
    assert daemon._media_task(seen) is None


def test_a_transcript_that_is_not_kept_is_named_as_a_gap():
    census, store = world()
    store.begin_transcript(census, census.sources["a.wav"], "moonshine.v1:x", rate=1000, samples=100)
    transcript(store, census, "revenue rose")
    store._shed()
    assert not store.observations and store.transcript_state(census.sources["a.wav"])["gaps"] == [[0, 9, "not_kept"]]


def test_a_search_of_one_kind_is_not_crowded_out_by_the_others():
    census, store = MediaCensus(GEN), MediaObservationStore(GEN)
    census.update(GEN, {"a.wav": ("1" * 64, 10), **{f"{n}.png": (f"{n:064x}", 10) for n in range(60)}})
    for n in range(60):
        store.add(census, census.sources[f"{n}.png"], modality="image_ocr", locator="image", extractor_spec="t", text_excerpt="revenue revenue")
    transcript(store, census, "our revenue rose a little")
    assert all(r["modality"] == "image_ocr" for r in store.search("revenue", census, k=50))
    [only] = store.search("revenue", census, k=50, admits=lambda s: s.modality == "audio")
    assert only["modality"] == "audio_transcript"


# --- the daemon -------------------------------------------------------------------------------

def test_transcribing_goes_on_over_turns_and_restarts_and_other_files_do_not_wait(speaking, tmp_path, monkeypatch):
    root, asked, start = tmp_path / "calls", [], WorkerSupervisor.try_start

    def try_start(self, module, request):
        asked.append(next((kind, t[0].get("start_sample")) for kind, t in request.items() if kind != "custody"))
        return start(self, module, request)

    monkeypatch.setattr(WorkerSupervisor, "try_start", try_start)
    put(root, {"long.wav": long_talk(165), **{f"z{n}.png": picture() for n in range(3)}, "readme.md": "# Calls\n"})
    with running(root) as daemon:
        until(lambda: daemon.bundle and (e := daemon.bundle.media_obs.transcript_progress.get("long.wav")) and e[2]["next_sample"],
              "the first windows are transcribed")
        halfway = daemon.bundle
    with running(root) as daemon:
        served = read_all(daemon)
        state = served.media_obs.transcript_progress["long.wav"][2]
        assert served.generation == halfway.generation and state["next_sample"] == state["samples"] and state["gaps"] == []
        speech = [at for kind, at in asked if kind == "audio_wavs" and at is not None]
        assert speech == sorted(speech) and len(set(speech)) == 3 and asked.count(("audio_wavs", None)) == 1
        assert sum(kind == "images" for kind, _ in asked) in (3, 4)  # the restart may have ended one that was being read
        first = next(i for i, (_, at) in enumerate(asked) if at is not None)
        assert any(kind == "images" for kind, _ in asked[first:])  # a picture was read between two parts of the recording
        found = ask(daemon, "atlas_map", query="marker49 marker48 marker47", modality="audio")["media"]["found"]
        assert len(found) == 1 and found[0]["text"].startswith("[00:4")
        about = ask(daemon, "atlas_open", ptr_id=found[0]["ptr_id"])
        assert len(about["observations"]) == 1 and about["transcript_verified"] is False
        whole, room = pointer(daemon, "long.wav", "audio"), 60
        about = ask(daemon, "atlas_open", ptr_id=whole, max_chars=room)
        assert about["truncated"] is True and "error" not in ask(daemon, "atlas_open", ptr_id=about["next_ptr_id"])
        told = [o["locator"] for o in ask(daemon, "atlas_open", ptr_id=whole)["observations"][1:]]
        assert len(told) == len(set(told)) == 7 and told == sorted(told, key=lambda t: int(t.partition("=")[2].split("-")[0]))
        assert refused(daemon, found[0]["ptr_id"], render=True) == "visual_unsupported_type"

        monkeypatch.setattr(media_worker, "stt_spec", lambda: "moonshine.v1:other")  # another model than the one that said this
        assert refused(daemon, found[0]["ptr_id"]) in ("stale_media_pointer", "media_changed")
        monkeypatch.undo()
        (root / "long.wav").unlink()
        until(lambda: "long.wav" not in daemon.bundle.media_census.sources, "the withdrawal is listed")
        assert refused(daemon, found[0]["ptr_id"]) == "stale_media_pointer"
        assert not daemon.bundle.media_obs.transcript_progress


def test_a_window_that_ends_the_worker_twice_is_left_out_and_the_rest_is_read(speaking, tmp_path, monkeypatch):
    root, sound, starts = tmp_path / "calls", long_talk(165), [0]
    while starts[-1] < 165 * RATE:
        starts.append(media_worker.speech_window(media_worker.parse_wav(sound), starts[-1])[0])
    monkeypatch.setenv("TEST_CRASH_AT", str(starts[3]))
    put(root, {"long.wav": sound})
    with running(root) as daemon:
        read_all(daemon)
        state = until(lambda: (e := daemon.bundle.media_obs.transcript_progress["long.wav"][2])["next_sample"] == e["samples"] and e,
                      "all that can be is transcribed")
        about = ask(daemon, "atlas_open", ptr_id=pointer(daemon, "long.wav", "audio"))
        assert about["observations"][0]["kind"] == "audio_activity" and about["observations"][0]["acoustic_occurrences"]
        assert about["transcription"]["stt_status"] == "partial" and about["transcription"]["gaps"] == state["gaps"]
        told = [o["locator"] for o in about["observations"][1:]]
        ms = [at // 16 for at in starts]
        assert told[:2] == [f"audio:t={ms[0]}-{ms[1]}", f"audio:t={ms[1]}-{ms[2]}"]  # those before it are not lost with it
        assert state["gaps"][0] == [ms[2], ms[2] + 25_000, "failed"] and len(told) >= 4


@pytest.mark.parametrize("locked", ["speech", "all"])
@pytest.mark.parametrize("back", ["written", "later", "restart"])
def test_a_recording_that_cannot_be_opened_for_a_while_says_so_and_loses_nothing(speaking, tmp_path, monkeypatch, locked, back):
    root, lock = tmp_path / "calls", tmp_path / "lock"
    monkeypatch.setenv("TEST_LOCK", str(lock))
    if back == "later":
        monkeypatch.setattr(daemon_module, "MEDIA_WAIT_S", 0.5)
    put(root, {"talk.wav": long_talk(40)})
    lock.write_text(locked)
    told = lambda daemon: ask(daemon, "atlas_open", ptr_id=pointer(daemon, "talk.wav", "audio"))

    def finished(daemon):
        about = until(lambda: (a := told(daemon))["transcription"]["stt_status"] == "complete" and a, "it is transcribed")
        assert [o["kind"] for o in about["observations"]] == ["audio_activity", "audio_transcript", "audio_transcript"]
        assert "gaps" not in about["transcription"] and not daemon.media_waits

    with running(root) as daemon:
        until(lambda: daemon.media_waits and max(n for n, _, _ in daemon.media_waits.values()) >= 2 and daemon.media_job is None,
              "it was tried twice")
        about = told(daemon)
        assert {**about["transcription"], "done_ms": 0, "total_ms": 0} == {
            "stt_status": "failed", "blocked": True, "reason": "unreadable", "done_ms": 0, "total_ms": 0}
        assert "reason" in about["hint"] and not any(daemon.media_tries.values())
        if back != "later":
            assert daemon._media_task(daemon.bundle) is None  # nothing is about to be done, and that is what was said
        if back != "restart":
            lock.unlink()
            if back == "written":
                os.utime(root / "talk.wav")
            finished(daemon)
    if back == "restart":
        lock.unlink()
        with running(root) as daemon:
            until(lambda: daemon.bundle and "talk.wav" in daemon.bundle.media_census.sources, "it is served")
            finished(daemon)


def test_a_recording_that_cannot_be_understood_is_not_pending_for_ever(speaking, tmp_path):
    root = tmp_path / "calls"
    put(root, {"broken.wav": b"RIFF but not really"})
    with running(root) as daemon:
        read_all(daemon)
        about = ask(daemon, "atlas_open", ptr_id=pointer(daemon, "broken.wav", "audio"))
        assert about["transcription"] == {"stt_status": "failed", "blocked": True, "reason": "no_result"}


def test_no_wait_is_longer_than_the_longest(tmp_path):
    source, waits = media_obs.MediaSource("a.wav", 1, "1" * 64, 10, "audio"), []
    daemon = daemon_module.Daemon.__new__(daemon_module.Daemon)
    daemon.media_waits = {}
    for _ in range(3000):
        before = time.monotonic()
        daemon._postpone(source, "unreadable")
        waits.append(round(daemon.media_waits[source][1] - before))
    assert waits[:5] == [0, 60, 120, 240, 480] and waits[-1] == max(waits) == 3600


def test_a_full_store_forgets_no_recording_that_was_transcribed(speaking, tmp_path, monkeypatch):
    """With hardly any room, what was said is dropped again and again. What was done is not done again."""
    root, asked, start = tmp_path / "calls", [], WorkerSupervisor.try_start

    def try_start(self, module, request):
        asked.extend((t["source_id"], t.get("start_sample")) for t in request.get("audio_wavs", ()))
        return start(self, module, request)

    monkeypatch.setattr(WorkerSupervisor, "try_start", try_start)
    shed, last = MediaObservationStore._shed, []
    monkeypatch.setattr(MediaObservationStore, "_shed", lambda self: last.append(not (self.page_sig_hints or self.observations)) or shed(self))
    names = [f"call{n}.wav" for n in range(3)]
    put(root, {name: long_talk(30 + n) for n, name in enumerate(names)})
    monkeypatch.setattr(traces, "MAX_SIDECAR_BYTES", 1400)  # the cursors fit, but not also which files were looked at
    with running(root) as daemon:
        served = until(lambda: (b := daemon.bundle) and len(p := b.media_obs.transcript_progress) == 3 and all(
            e[2]["next_sample"] == e[2]["samples"] for e in p.values()) and b, "all are transcribed")
        for _ in range(5):  # and there it ends
            assert daemon._media_task(served) is None
            time.sleep(0.2)
        assert True in last, "nothing but progress was left to shed"
        assert sorted(asked, key=str) == sorted([*((name, None) for name in names), *((name, 0) for name in names)], key=str)
        about = ask(daemon, "atlas_open", ptr_id=pointer(daemon, "call0.wav", "audio"))["transcription"]
        assert about["stt_status"] == "partial" and about["gaps"][0][2] == "not_kept"


def test_a_recording_for_which_there_is_no_room_is_named_and_begun_once_there_is(speaking, tmp_path, monkeypatch):
    monkeypatch.setattr(media_obs, "MAX_STT_PROGRESS", 1)
    root = tmp_path / "calls"
    put(root, {"a.wav": long_talk(10), "b.wav": long_talk(12)})
    status = lambda daemon, sid: ask(daemon, "atlas_open", ptr_id=pointer(daemon, sid, "audio"))["transcription"]
    with running(root) as daemon:
        read_all(daemon)
        assert status(daemon, "a.wav")["stt_status"] == "complete"
        assert status(daemon, "b.wav") == {"stt_status": "failed", "blocked": True, "reason": "too_many_recordings"}
        served = read_all(daemon)
        shed = daemon_module._own_copy(served.media_obs)
        while shed.page_progress:
            shed._shed()
        assert mcp_living._transcription(daemon, shed, served.media_census.sources["b.wav"])["reason"] == "too_many_recordings"
        assert daemon._media_task(served._replace(media_obs=shed)) is None
        (root / "a.wav").unlink()
        until(lambda: ask(daemon, "atlas_open", ptr_id=pointer(daemon, "b.wav", "audio")).get("transcription", {}).get("stt_status") == "complete",
              "the other one is transcribed")


def test_a_recording_that_never_passed_the_gate_is_not_called_silent(speaking, tmp_path):
    root = tmp_path / "calls"
    put(root, {"hum.wav": wav(0.3 * np.sin(2 * np.pi * 440 * np.arange(RATE * 5) / RATE)), "readme.md": "# Calls\n"})
    with running(root) as daemon:
        read_all(daemon)
        about = ask(daemon, "atlas_open", ptr_id=pointer(daemon, "hum.wav", "audio"))
        assert about["transcription"] == {"stt_status": "complete", "done_ms": 5000, "total_ms": 5000}
        assert [o["kind"] for o in about["observations"]] == ["audio_activity"] and about["transcript_verified"] is False
        assert about["hint"].startswith("No speech passed the acoustic gate") and "inspect the original recording" in about["hint"]


def test_a_model_that_is_added_later_is_used_without_reading_anything_else_again(speaking, tmp_path, monkeypatch):
    root, status = tmp_path / "calls", ["model_missing", None]
    monkeypatch.setattr(_moonshine, "find_model", lambda: tuple(status))
    put(root, {"talk.wav": long_talk(10), "chart.png": picture(), "readme.md": "# Calls\n"})
    with running(root) as daemon:
        before = read_all(daemon)
        assert not any(r["modality"] == "audio_transcript" for r in before.media_obs.observations.values())
        status[:] = "ready", Path(".")
        after = until(lambda: any(r["modality"] == "audio_transcript" for r in daemon.bundle.media_obs.observations.values()) and daemon.bundle,
                      "the recording is transcribed")
        assert after.generation == before.generation and after.pin is before.pin
        assert before.media_obs.observations.items() <= after.media_obs.observations.items()


def test_bad_places_to_begin_are_refused(tmp_path):
    (tmp_path / "a.wav").write_bytes(wav(RISE))
    for more in ({"start_sample": -1}, {"start_sample": True}, {"start_sample": 5, "context_sample": 5}, {"context_sample": 0},
                 {"start_sample": 0, "windows": 4}):
        request = {"custody": {"generation": 1, "media_rev": 1, "policy_digest": "d"}, "audio_wavs": [task(tmp_path / "a.wav", **more)]}
        assert media_worker.answer(json.dumps(request).encode())["status"] == "invalid_request"
