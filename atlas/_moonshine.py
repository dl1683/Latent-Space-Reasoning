"""Speech to text on a CPU with one pinned Moonshine Tiny model (FP32 encoder, UINT8 decoder) that is already on this computer.

Nothing here opens a network connection. The model is looked for in the folder named by ATLAS_STT_MODEL_DIR; only if that is
not set, in `~/.cache/latent-atlas/moonshine-tiny-hybrid` and then in the Hugging Face cache. A file counts only if its
SHA-256 is the pinned one, and only on this computer: a network path is never opened, nor a link that leads out of the
model's folder. ATLAS_STT=off switches transcription off.
What the model says is a guess, never evidence: a hypothesis that loops, breaks off or cannot be read is discarded whole.
Importing this loads only the standard library.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import time
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Sequence

if TYPE_CHECKING:
    import numpy as np

REPO, REVISION = "onnx-community/moonshine-tiny-ONNX", "a6da1241cd305dcd64eab1edbd615f2bb9aabb95"
ENCODER, DECODER = "onnx/encoder_model.onnx", "onnx/decoder_model_merged_uint8.onnx"
FILES = {
    ENCODER: "cbbf580f703b2af2137e0f6d14cd87f31cc67bd858bfd8715403a9489982d1a5",
    DECODER: "9f5902e883a714419af2a9bec7bb8a651fc66cb4939aa5ff04ab0c1068d59e9e",
    "tokenizer.json": "7b913404bdd039af4756783218af4440bc07fb7d6d8258d677e34f95b3ec416f",
    "config.json": "558e1e02069137c796ace1e50c48d8fe451f04a295929138e6bea885517f0edb",
}
SWITCH_ENV, MODEL_DIR_ENV = "ATLAS_STT", "ATLAS_STT_MODEL_DIR"
PATH_ENVS = (MODEL_DIR_ENV, "HF_HOME", "HF_HUB_CACHE")  # they name folders, and must be absolute in another process

RATE, BOS, EOS, LAYERS, KV_HEADS, HEAD_DIM = 16_000, 1, 2, 6, 8, 36
MAX_TOKENS, TOKENS_PER_S, SPARE_TOKENS = 166, 6, 16
SAME_TOKENS, NGRAMS, NGRAM_REPEATS = 4, range(2, 9), 3  # this much repetition is a loop, not speech
INTRA_THREADS, INTER_THREADS = 2, 1
MAX_FILE_BYTES = 64 * 1024 * 1024  # each of `FILES` is smaller


class Abstained(ValueError):
    """No usable hypothesis. `reason` is the status of the window."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class NotPinned(ValueError):
    """A file of the model does not hold the pinned bytes."""


@functools.cache
def _versions() -> tuple[str | None, ...]:
    found: list[str | None] = []
    for name in ("onnxruntime", "tokenizers", "scipy", "numpy"):
        try:
            found.append(metadata.version(name))
        except metadata.PackageNotFoundError:
            found.append(None)
    return tuple(found)


def stt_spec(*framing: Any) -> str:
    """Identifies everything a transcript depends on: the pinned model, the decoding rules, the library versions and how the
    caller cuts the sound (`framing`). It does not say whether the model is on this computer."""
    rules = [REVISION, FILES, RATE, BOS, EOS, LAYERS, KV_HEADS, HEAD_DIM, MAX_TOKENS, TOKENS_PER_S, SPARE_TOKENS, SAME_TOKENS,
             [*NGRAMS], NGRAM_REPEATS, INTRA_THREADS, INTER_THREADS, _versions(), framing]
    return "moonshine.v1:" + hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()[:16]


# --- the model on this computer ---
def is_network_path(path: str) -> bool:
    """Whether `path` is written as one on another computer, or as a device (`\\\\server\\share`, `//server/share`, `\\\\?\\`).
    Looking at such a file, even only to resolve its path, may already reach that computer. This looks at the text alone."""
    return re.match(r"[\\/](?:[\\/]|\?\?[\\/])", path) is not None


def _is_remote_drive(path_str: str) -> bool:
    """Whether a Windows drive-letter path is on a mapped network drive, without touching that drive."""
    if os.name != "nt" or not re.match(r"^[A-Za-z]:", path_str):
        return False
    import ctypes

    try:
        return ctypes.windll.kernel32.GetDriveTypeW(f"{path_str[:2]}\\") == 4  # DRIVE_REMOTE
    except (OSError, AttributeError):
        return True  # a drive whose type cannot be established is not opened


def _safe_local_path(path: str | Path) -> Path | None:
    """The absolute lexical target of at most eight links, or None if any raw component leads to another computer.

    Components are inspected from left to right. A local link is substituted before a following `..` is applied.
    """
    raw = os.fspath(path)
    if _is_remote_drive(raw) or is_network_path(raw):
        return None
    current = Path(raw)
    if not current.is_absolute():
        current = Path.cwd() / current
    if _is_remote_drive(str(current)) or is_network_path(str(current)):
        return None
    for _ in range(9):
        parts = current.parts
        at = Path(parts[0])
        for i, part in enumerate(parts[1:], 1):
            if part == "..":
                at = at.parent
                continue
            at /= part
            linked = os.path.islink(at)
            reparse = False
            if os.name == "nt" and not linked:
                try:
                    reparse = bool(getattr(os.lstat(at), "st_file_attributes", 0) & 0x400)
                except FileNotFoundError:
                    pass  # a later existence check reports a missing model
                except OSError:
                    return None
            if linked or reparse:
                try:
                    target = os.readlink(at)
                except OSError:
                    return None  # an unreadable junction or unsupported reparse point is never traversed
                target = re.sub(r"^\\\\\?\\(?=[A-Za-z]:)", "", target)  # Windows spells a place on this computer so
                if _is_remote_drive(target) or is_network_path(target):
                    return None
                current = Path(os.path.join(at.parent, target, *parts[i + 1:]))
                if _is_remote_drive(str(current)):
                    return None
                break
        else:
            return at
    raise PermissionError("too many links")


def _local_path(path: str | Path) -> Path:
    """The safe local target, with unsafe paths refused by `PermissionError`."""
    if (local := _safe_local_path(path)) is None:
        raise PermissionError("the path is on another computer")
    return local


def _folders() -> Iterator[Path]:
    yield Path.home() / ".cache" / "latent-atlas" / "moonshine-tiny-hybrid"
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface").expanduser()
    hub = Path(os.environ.get("HF_HUB_CACHE") or home / "hub").expanduser()
    yield hub / f"models--{REPO.replace('/', '--')}" / "snapshots" / REVISION


def _place(folder: Path, name: str) -> Path:
    """Where a file of the model really is. `OSError` if that is on another computer or outside of `folder`. In its own cache
    Hugging Face keeps links to the `blobs` beside the snapshot, so there it must be inside the folder of that repository."""
    if is_network_path(str(folder)):
        raise PermissionError("the model is on another computer")
    hub = not os.environ.get(MODEL_DIR_ENV) and folder.parts[-3:] == (f"models--{REPO.replace('/', '--')}", "snapshots", REVISION)
    root = folder.parents[1] if hub else folder
    home, real = _safe_local_path(root), _safe_local_path(folder / name)
    if home is None or real is None:
        raise PermissionError("the model is on another computer")
    if home != real and home not in real.parents:
        raise PermissionError("a link leads out of the folder of the model")
    home, real = home.resolve(strict=True), real.resolve(strict=True)
    if is_network_path(str(real)) or home not in real.parents:
        raise PermissionError("a link leads out of the folder of the model")
    return real


def _read(folder: Path, name: str) -> bytes:
    """A file of the model, read once: the bytes that were digested are the very ones that are used."""
    with open(_place(folder, name), "rb") as fh:
        data = fh.read(MAX_FILE_BYTES + 1)
    if hashlib.sha256(data).hexdigest() != FILES[name]:
        raise NotPinned(name)
    return data


@functools.lru_cache(16)
def _matches(path: str, _size: int, _mtime_ns: int, sha256: str) -> bool:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest() == sha256


def _check(folder: Path) -> str:
    """`ready`, `model_missing` or `model_invalid`. A file is digested again only once its size or time changes, so this says
    whether it is worth trying: what is used is checked by `_read`."""
    try:
        places = {name: _place(folder, name) for name in FILES}
        return "ready" if all(_matches(str(at), (st := at.stat()).st_size, st.st_mtime_ns, FILES[name])
                              for name, at in places.items()) else "model_invalid"
    except FileNotFoundError:
        return "model_missing"
    except (OSError, RuntimeError):  # before Python 3.13 a link to itself is a RuntimeError
        return "model_invalid"


def find_model() -> tuple[str, Path | None]:
    """`("ready", folder)`, or why there is none: `disabled`, `model_missing` or `model_invalid`. A folder that was named
    explicitly is the only one looked at, and is `model_invalid` whatever is wrong with it."""
    if os.environ.get(SWITCH_ENV, "").strip().lower() == "off":
        return "disabled", None
    if chosen := os.environ.get(MODEL_DIR_ENV):
        folder = Path(os.path.expanduser(chosen))
        return ("ready", folder) if _check(folder) == "ready" else ("model_invalid", None)
    worst = "model_missing"
    for folder in _folders():
        if (status := _check(folder)) == "ready":
            return status, folder
        worst = status if status == "model_invalid" else worst
    return worst, None


# --- decoding ---
def token_limit(seconds: float) -> int:
    return min(MAX_TOKENS, int(TOKENS_PER_S * seconds) + SPARE_TOKENS)


def is_loop(ids: Sequence[int]) -> bool:
    """Whether `ids` ends in `SAME_TOKENS` equal tokens, or in the same few tokens `NGRAM_REPEATS` times over."""
    if len(ids) >= SAME_TOKENS and len(set(ids[-SAME_TOKENS:])) == 1:
        return True
    tail = list(ids[-NGRAM_REPEATS * NGRAMS[-1]:])
    return any(len(tail) >= NGRAM_REPEATS * n and tail[-NGRAM_REPEATS * n:] == tail[-n:] * NGRAM_REPEATS for n in NGRAMS)


class Transcriber:
    def __init__(self, folder: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        about = json.loads(_read(folder, "config.json"))
        heads = about["decoder_num_attention_heads"]
        if (about["decoder_start_token_id"], about["eos_token_id"], about["decoder_num_hidden_layers"],
                about["decoder_num_key_value_heads"], about["hidden_size"] // heads) != (BOS, EOS, LAYERS, KV_HEADS, HEAD_DIM):
            raise ValueError("the model config is not the expected one")
        self.vocabulary, self.tokenizer = about["vocab_size"], Tokenizer.from_str(
            _read(folder, "tokenizer.json").decode("utf-8"))
        options = ort.SessionOptions()
        options.enable_cpu_mem_arena = options.enable_mem_pattern = False
        options.intra_op_num_threads, options.inter_op_num_threads = INTRA_THREADS, INTER_THREADS
        # From memory, so that no path is opened again. One at a time: the bytes of the first are gone before the second is read.
        self.encoder, self.decoder = (ort.InferenceSession(_read(folder, name), sess_options=options,
                                                           providers=["CPUExecutionProvider"]) for name in (ENCODER, DECODER))
        for session in (self.encoder, self.decoder):
            if hasattr(session, "_model_bytes"):
                try:
                    session._model_bytes = None  # kept only for other providers, which never happens; 49 MiB
                except AttributeError:
                    pass
        self.outputs = [o.name for o in self.decoder.get_outputs()]

    def tokens(self, sound: np.ndarray, deadline: float) -> list[int]:
        """The most likely tokens, one at a time, for one window of mono sound at `RATE`. `Abstained` unless the model itself
        ends the text, within the limit and before the deadline."""
        import numpy as np

        if time.monotonic() >= deadline:
            raise Abstained("deadline")
        [heard] = self.encoder.run(None, {"input_values": sound[None, :]})
        past = {f"past_key_values.{layer}.{side}.{part}": np.zeros((1, KV_HEADS, 0, HEAD_DIM), np.float32)
                for layer in range(LAYERS) for side in ("decoder", "encoder") for part in ("key", "value")}
        ids: list[int] = []
        for _ in range(token_limit(sound.size / RATE) + 1):  # the last step may only end the text
            if time.monotonic() >= deadline:
                raise Abstained("deadline")
            made = dict(zip(self.outputs, self.decoder.run(None, {
                "input_ids": np.array([[ids[-1] if ids else BOS]], np.int64), "encoder_hidden_states": heard,
                "use_cache_branch": np.array([bool(ids)]), **past})))
            if time.monotonic() >= deadline:  # also if this step ended the text
                raise Abstained("deadline")
            scores = made["logits"][0, -1]
            if not np.isfinite(scores).all():
                raise Abstained("invalid_output")
            if (token := int(scores.argmax())) == EOS:
                return ids
            if token == BOS or token >= self.vocabulary or self.tokenizer.id_to_token(token) is None:
                raise Abstained("invalid_output")
            # What the decoder keeps of the sound is made in the first step only.
            past = {name: made[name.replace("past_key_values", "present")] if not ids or ".decoder." in name else kept
                    for name, kept in past.items()}
            ids.append(token)
            if is_loop(ids):
                raise Abstained("repeat_loop")
        raise Abstained("missing_eos")

    def transcribe(self, sound: np.ndarray, deadline: float) -> str:
        """The text of one window, never empty. `Abstained` when there is none to rely on."""
        if text := self.tokenizer.decode(self.tokens(sound, deadline)).strip():
            return text
        raise Abstained("empty_output")


@functools.lru_cache(1)
def load(folder: Path) -> Transcriber:
    return Transcriber(folder)
