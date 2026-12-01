"""Interpreter backends for the Atlas Interpretation Layer (Phase A, zero SGD).

Supported backends:
- `deterministic`: zero-LLM structured control rendered directly from RegionEvidenceBundle.
- `hydrogen`: Antigravity Hydrogen (`gemini-4-hydrogen-medium`) through `agy` (stream-json verified).
- `neon`: Antigravity Neon (`gemini-4-neon-low` default; configurable) through `agy` (stream-json verified).
- `qwen3_1.7b`: Local HuggingFace `Qwen/Qwen3-1.7B` in 4-bit NF4 via bitsandbytes (~1.35 GiB weights; <= 6 GB eval VRAM, <= 4 GB deployed).
- `qwen3_4b`: Local HuggingFace `Qwen/Qwen3-4B` in 4-bit NF4 via bitsandbytes (~2.55 GiB weights; <= 6 GB eval VRAM, <= 4 GB deployed).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import errno
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping

from ..safety import check_ram_guard, checked_path
from .prompts import build_interpret_flat_prompt, build_interpret_messages
from .records import RegionEvidenceBundle, collect_visible_pointers
from .render import audit_map, clean_model_output, count_words, deterministic_interpret

HYDROGEN_MODEL = "gemini-4-hydrogen-medium"
NEON_MODEL = "gemini-4-neon-low"
MAX_ARGV_UTF16_BYTES = 54_000
DEFAULT_AGY_TIMEOUT_S = 120
DEFAULT_MAX_INPUT_TOKENS = 10240
ALLOWED_STREAM_STEPS = frozenset({"user_input", "agent_response", "thinking", "thought"})

HUB_ROOT = Path.home() / ".cache" / "huggingface" / "hub"
SUTRA_ROOT = Path("C:/Users/devan/Projects/AI Moonshots/moonshot-sutra")

LOCAL_QWEN_SPECS: dict[str, dict[str, Any]] = {
    "qwen3_1.7b": {
        "backend": "qwen3_1.7b",
        "repo": "Qwen/Qwen3-1.7B",
        "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "quantization": "nf4",
        "declared_vram_gb": 4.5,
        "declared_ram_gb": 10,
    },
    "qwen3_4b": {
        "backend": "qwen3_4b",
        "repo": "Qwen/Qwen3-4B",
        "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "quantization": "nf4",
        "declared_vram_gb": 5.5,
        "declared_ram_gb": 12,
    },
}


@dataclass(frozen=True)
class InterpretationResult:
    backend: str
    model: str
    map_text: str
    word_count: int
    latency_ms: float
    usage: dict[str, Any]
    transport: str
    audit: dict[str, Any]
    fallback_used: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def local_qwen_snapshot(backend: str) -> Path:
    if backend not in LOCAL_QWEN_SPECS:
        raise ValueError(f"Unknown local backend {backend!r}; expected one of {sorted(LOCAL_QWEN_SPECS)}")
    spec = LOCAL_QWEN_SPECS[backend]
    repo_dir = "models--" + spec["repo"].replace("/", "--")
    return checked_path(HUB_ROOT / repo_dir / "snapshots" / spec["revision"], must_exist=True)


def _is_argv_length_oserror(exc: OSError) -> bool:
    return getattr(exc, "winerror", None) == 206 or exc.errno == errno.E2BIG


def run_agy_call(
    prompt: str,
    *,
    cli_cwd: Path,
    model: str,
    timeout_s: int,
    transport: str = "stream_json",
    agy_bin: str | None = None,
) -> tuple[str, dict[str, Any], str]:
    """Strict shared `agy` invocation helper with verified single-turn and zero-tool enforcement.

    Defaults to `stream_json` over stdin so Windows argv limits are avoided and every
    `step_update` event is audited for zero tool execution.
    """
    if transport not in {"stream_json", "argv", "auto"}:
        raise ValueError(f"Unsupported agy transport: {transport!r}")
    exe = agy_bin or shutil.which("agy") or "agy"
    print_timeout = max(20, int(timeout_s) - 5)

    def _exec_stream() -> tuple[str, dict[str, Any], str]:
        cmd = [
            exe,
            "--dangerously-skip-permissions",
            "--model",
            model,
            "--disable-slash-commands",
            "--print-timeout",
            f"{print_timeout}s",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
        ]
        ndjson_in = (
            json.dumps({"event": "user", "message": {"content": prompt}}, ensure_ascii=False) + "\n"
        ).encode("utf-8")
        proc = subprocess.run(
            cmd,
            cwd=cli_cwd,
            input=ndjson_in,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        raw_stdout = proc.stdout.decode("utf-8", errors="strict")
        results: list[dict[str, Any]] = []
        tool_steps = 0
        for raw_line in raw_stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            ev = json.loads(line)
            if not isinstance(ev, dict):
                raise ValueError(f"Non-object stream-json event: {type(ev).__name__}")
            ev_type = ev.get("event")
            if ev_type == "step_update":
                step_upd = ev.get("step_update")
                if not isinstance(step_upd, dict):
                    raise ValueError("Malformed step_update event")
                st = str(step_upd.get("step_type") or "").casefold()
                if st and st not in ALLOWED_STREAM_STEPS:
                    tool_steps += 1
            elif ev_type == "result":
                res_obj = ev.get("result")
                if not isinstance(res_obj, dict):
                    raise ValueError("Malformed stream-json result payload")
                results.append(res_obj)
        if len(results) != 1:
            raise ValueError(f"Expected exactly 1 stream-json result event, got {len(results)} (rc={proc.returncode})")
        env = results[0]
        turns = env.get("num_turns")
        resp = env.get("response")
        if (
            proc.returncode != 0
            or env.get("status") != "SUCCESS"
            or type(turns) is not int
            or turns != 1
            or tool_steps > 0
            or not isinstance(resp, str)
        ):
            raise ValueError(
                f"agy stream-json invalid: rc={proc.returncode} status={env.get('status')} "
                f"turns={turns!r} tool_steps={tool_steps}"
            )
        usage = env.get("usage")
        return resp, (dict(usage) if isinstance(usage, dict) else {}), "stream_json"

    def _exec_argv() -> tuple[str, dict[str, Any], str]:
        cmd = [
            exe,
            "--dangerously-skip-permissions",
            "--model",
            model,
            "--disable-slash-commands",
            "--print-timeout",
            f"{print_timeout}s",
            "--output-format",
            "json",
            "-p",
            prompt,
        ]
        if len(subprocess.list2cmdline(cmd).encode("utf-16-le")) > MAX_ARGV_UTF16_BYTES:
            raise OSError(errno.E2BIG, "Prompt exceeds safe Windows argv ceiling")
        proc = subprocess.run(
            cmd,
            cwd=cli_cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        env = json.loads(proc.stdout.decode("utf-8", errors="strict"))
        if not isinstance(env, dict):
            raise ValueError(f"Expected JSON object envelope from agy, got {type(env).__name__}")
        turns = env.get("num_turns")
        resp = env.get("response")
        if (
            proc.returncode != 0
            or env.get("status") != "SUCCESS"
            or type(turns) is not int
            or turns != 1
            or not isinstance(resp, str)
        ):
            raise ValueError(
                f"agy argv invalid: rc={proc.returncode} status={env.get('status')} turns={turns!r}"
            )
        usage = env.get("usage")
        return resp, (dict(usage) if isinstance(usage, dict) else {}), "argv"

    if transport == "stream_json":
        return _exec_stream()
    if transport == "argv":
        return _exec_argv()
    try:
        return _exec_argv()
    except OSError as exc:
        if _is_argv_length_oserror(exc):
            return _exec_stream()
        raise


def _verify_active_gpu_queue_and_guard() -> None:
    """Fail closed on CUDA unless launched under gpu_queue main worker with an active gpu_guard lease."""
    outcome_path = os.environ.get("ASTRA_QUEUE_OUTCOME", "").strip()
    if not outcome_path or not outcome_path.endswith(".main"):
        raise RuntimeError(
            "CUDA execution requires astra/tools/gpu_queue.py main worker (ASTRA_QUEUE_OUTCOME=*.main)"
        )
    if str(SUTRA_ROOT) not in sys.path:
        sys.path.insert(0, str(SUTRA_ROOT))
    from astra.tools.gpu_guard import ledger

    my_pid = os.getpid()
    live = ledger()
    if not any(int(r.get("pid", -1)) == my_pid for r in live):
        raise RuntimeError(f"CUDA execution refused: no active gpu_guard reservation found for pid={my_pid}")


class DeterministicInterpreter:
    """Zero-LLM structured control rendered strictly from latent region records."""

    backend = "deterministic"
    model = "deterministic_v1"

    def interpret(self, bundle: RegionEvidenceBundle) -> InterpretationResult:
        t0 = time.monotonic()
        text = deterministic_interpret(bundle)
        dt_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return InterpretationResult(
            backend=self.backend,
            model=self.model,
            map_text=text,
            word_count=count_words(text),
            latency_ms=dt_ms,
            usage={"input_tokens": 0, "output_tokens": 0},
            transport="deterministic",
            audit=audit_map(text, bundle),
            fallback_used=False,
            error=None,
        )


class AgyInterpreter:
    """Strong Phase-A cloud interpreter through `agy` (Hydrogen or Neon)."""

    def __init__(
        self,
        *,
        backend: str = "hydrogen",
        model: str | None = None,
        timeout_s: int = DEFAULT_AGY_TIMEOUT_S,
        max_retries: int = 2,
        transport: str = "stream_json",
        fallback_on_error: bool = False,
    ) -> None:
        if transport not in {"stream_json", "argv", "auto"}:
            raise ValueError(f"Invalid transport {transport!r}")
        self.backend = backend
        if model is None:
            model = NEON_MODEL if backend == "neon" else HYDROGEN_MODEL
        self.model = model
        self.timeout_s = int(timeout_s)
        self.max_retries = max(1, int(max_retries))
        self.transport = transport
        self.fallback_on_error = bool(fallback_on_error)
        self.agy_bin = shutil.which("agy") or "agy"

    def interpret(self, bundle: RegionEvidenceBundle) -> InterpretationResult:
        started = time.monotonic()
        prompt = build_interpret_flat_prompt(bundle)
        last_err: Exception | None = None
        used_transport = self.transport
        with tempfile.TemporaryDirectory(prefix="atlas_interp_", ignore_cleanup_errors=True) as empty_dir:
            cli_cwd = Path(empty_dir)
            for attempt in range(1, self.max_retries + 1):
                try:
                    raw_resp, usage, used_transport = run_agy_call(
                        prompt,
                        cli_cwd=cli_cwd,
                        model=self.model,
                        timeout_s=self.timeout_s,
                        transport=self.transport,
                        agy_bin=self.agy_bin,
                    )
                    cleaned = clean_model_output(raw_resp)
                    if count_words(cleaned) < 20:
                        raise ValueError(f"Interpreter returned too-short output ({count_words(cleaned)} words)")
                    dt_ms = round((time.monotonic() - started) * 1000.0, 2)
                    usage_out = dict(usage)
                    usage_out["attempts"] = attempt
                    return InterpretationResult(
                        backend=self.backend,
                        model=self.model,
                        map_text=cleaned,
                        word_count=count_words(cleaned),
                        latency_ms=dt_ms,
                        usage=usage_out,
                        transport=used_transport,
                        audit=audit_map(cleaned, bundle),
                        fallback_used=False,
                        error=None,
                    )
                except (ValueError, KeyError, TypeError, UnicodeError, OSError, subprocess.SubprocessError) as exc:
                    last_err = exc
                    if attempt < self.max_retries:
                        time.sleep(1.5 * attempt)

        if not self.fallback_on_error:
            raise RuntimeError(f"AgyInterpreter({self.model}) failed after {self.max_retries} attempts: {last_err}") from last_err
        fb_text = deterministic_interpret(bundle)
        dt_ms = round((time.monotonic() - started) * 1000.0, 2)
        return InterpretationResult(
            backend=self.backend,
            model=self.model,
            map_text=fb_text,
            word_count=count_words(fb_text),
            latency_ms=dt_ms,
            usage={"attempts": self.max_retries},
            transport=used_transport,
            audit=audit_map(fb_text, bundle),
            fallback_used=True,
            error=f"{type(last_err).__name__}: {last_err}",
        )


def _collect_eos_token_ids(model: Any, tok: Any) -> set[int]:
    ids: set[int] = set()
    for candidate in (getattr(getattr(model, "generation_config", None), "eos_token_id", None), getattr(tok, "eos_token_id", None)):
        if isinstance(candidate, int):
            ids.add(candidate)
        elif isinstance(candidate, (list, tuple, set)):
            for x in candidate:
                if isinstance(x, int):
                    ids.add(x)
    return ids


def generate_chunked_greedy(
    model: Any,
    input_ids: Any,
    *,
    max_new_tokens: int,
    eos_token_ids: set[int],
    repetition_penalty: float = 1.05,
    prefill_chunk_size: int = 512,
) -> list[int]:
    """Exact lossless chunked prefill + greedy KV-cached decoding with logits_to_keep=1.

    Avoids materializing full-sequence O(N^2) math-SDPA attention matrices or [1, N, V]
    prompt logits, keeping peak eval VRAM well below the 6 GB gpu_guard cap even at 6.5k tokens.
    """
    import torch
    from transformers import DynamicCache, RepetitionPenaltyLogitsProcessor

    dev = input_ids.device
    seq_len = int(input_ids.shape[1])
    pkv = DynamicCache(config=model.config)
    last_logits = None
    with torch.inference_mode():
        step = max(1, int(prefill_chunk_size))
        for start in range(0, seq_len, step):
            end = min(seq_len, start + step)
            attn_mask = torch.ones((1, end), dtype=torch.long, device=dev)
            out = model(
                input_ids=input_ids[:, start:end],
                attention_mask=attn_mask,
                past_key_values=pkv,
                use_cache=True,
                logits_to_keep=1,
            )
            last_logits = out.logits[:, -1, :]
            pkv = out.past_key_values
            del out, attn_mask

        rep_proc = RepetitionPenaltyLogitsProcessor(penalty=float(repetition_penalty)) if repetition_penalty != 1.0 else None
        cur_ids = input_ids
        gen: list[int] = []
        for _ in range(int(max_new_tokens)):
            scores = rep_proc(cur_ids, last_logits.clone()) if rep_proc is not None else last_logits
            nxt = int(torch.argmax(scores, dim=-1).item())
            gen.append(nxt)
            if nxt in eos_token_ids:
                break
            nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            cur_ids = torch.cat([cur_ids, nxt_t], dim=1)
            attn_mask = torch.ones((1, int(cur_ids.shape[1])), dtype=torch.long, device=dev)
            out = model(
                input_ids=nxt_t,
                attention_mask=attn_mask,
                past_key_values=pkv,
                use_cache=True,
                logits_to_keep=1,
            )
            last_logits = out.logits[:, -1, :]
            pkv = out.past_key_values
            del out, attn_mask, nxt_t
        del pkv, last_logits, cur_ids
    return gen


class LocalQwenInterpreter:
    """Fast local GPU interpreter using pinned offline Qwen3-1.7B (NF4) or Qwen3-4B (NF4).

    Enforces gpu_queue main-worker + active gpu_guard on CUDA, explicit device resolution,
    atomic load/placement, exact lossless chunked prefill, and strict untrimmed prompt limits.
    """

    def __init__(
        self,
        backend: str = "qwen3_1.7b",
        *,
        max_new_tokens: int = 420,
        max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
        prefill_chunk_size: int = 512,
        device: str = "cuda:0",
        require_queue_guard: bool = True,
    ) -> None:
        if backend not in LOCAL_QWEN_SPECS:
            raise ValueError(f"Unknown local backend {backend!r}; expected {sorted(LOCAL_QWEN_SPECS)}")
        self.spec = dict(LOCAL_QWEN_SPECS[backend])
        self.backend = backend
        self.model_id = f"{self.spec['repo']}@{self.spec['revision'][:8]} ({self.spec['quantization']})"
        self.max_new_tokens = int(max_new_tokens)
        self.max_input_tokens = int(max_input_tokens)
        self.prefill_chunk_size = int(prefill_chunk_size)
        self.device_str = device
        self.require_queue_guard = bool(require_queue_guard)
        self._device: Any = None
        self._tok: Any = None
        self._model: Any = None
        self.load_ms: float = 0.0

    def _resolve_device(self) -> Any:
        import torch

        dev = torch.device(self.device_str)
        if dev.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested for LocalQwenInterpreter, but CUDA is unavailable")
            if self.require_queue_guard:
                _verify_active_gpu_queue_and_guard()
            idx = 0 if dev.index is None else int(dev.index)
            if idx < 0 or idx >= torch.cuda.device_count():
                raise ValueError(f"Invalid CUDA device index: {idx}")
            return torch.device(f"cuda:{idx}")
        return dev

    def load(self) -> None:
        if self._model is not None and self._tok is not None:
            return
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        check_ram_guard(declared_additional_gb=float(self.spec["declared_ram_gb"]), admission=True)

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        torch.set_num_threads(4)
        dev = self._resolve_device()
        snap = local_qwen_snapshot(self.backend)
        quant = self.spec["quantization"]
        if dev.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"CUDA device {dev} does not support bfloat16 required by {self.backend}")

        t0 = time.monotonic()
        tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
        model: Any = None
        try:
            if quant == "nf4":
                if dev.type != "cuda":
                    raise RuntimeError("NF4 quantization requires a CUDA device")
                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    str(snap),
                    local_files_only=True,
                    quantization_config=bnb_cfg,
                    device_map={"": dev.index},
                    low_cpu_mem_usage=True,
                )
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    str(snap),
                    local_files_only=True,
                    dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
                    low_cpu_mem_usage=True,
                )
                model.to(dev)
            model.eval()
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
        except Exception:
            if model is not None:
                del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            raise

        self._device = dev
        self._tok = tok
        self._model = model
        self.load_ms = round((time.monotonic() - t0) * 1000.0, 2)

    def warmup(self) -> float:
        """Run one short dummy generation so CUDA kernel init does not skew Task 1 latency."""
        import torch

        self.load()
        if self._device.type == "cuda" and self.require_queue_guard:
            _verify_active_gpu_queue_and_guard()
        t0 = time.monotonic()
        prompt = self._tok.apply_chat_template(
            [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Reply OK."}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self._tok(prompt, return_tensors="pt", truncation=False)
        input_ids = inputs["input_ids"].to(self._device)
        eos_ids = _collect_eos_token_ids(self._model, self._tok)
        _ = generate_chunked_greedy(
            self._model,
            input_ids,
            max_new_tokens=8,
            eos_token_ids=eos_ids,
            repetition_penalty=1.0,
            prefill_chunk_size=self.prefill_chunk_size,
        )
        del inputs, input_ids
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
            torch.cuda.empty_cache()
        return round((time.monotonic() - t0) * 1000.0, 2)

    def interpret(self, bundle: RegionEvidenceBundle) -> InterpretationResult:
        import torch

        self.load()
        check_ram_guard()
        if self._device.type == "cuda" and self.require_queue_guard:
            _verify_active_gpu_queue_and_guard()

        messages = build_interpret_messages(bundle)
        prompt_text = self._tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        t0 = time.monotonic()
        inputs = self._tok(prompt_text, return_tensors="pt", truncation=False)
        input_tokens = int(inputs["input_ids"].shape[-1])
        if input_tokens > self.max_input_tokens:
            raise ValueError(
                f"Prompt token length {input_tokens} exceeds max_input_tokens={self.max_input_tokens}; "
                "refusing silent right-truncation of JSON records"
            )
        input_ids = inputs["input_ids"].to(self._device)
        eos_ids = _collect_eos_token_ids(self._model, self._tok)
        try:
            gen_list = generate_chunked_greedy(
                self._model,
                input_ids,
                max_new_tokens=self.max_new_tokens,
                eos_token_ids=eos_ids,
                repetition_penalty=1.05,
                prefill_chunk_size=self.prefill_chunk_size,
            )
            if self._device.type == "cuda":
                torch.cuda.synchronize(self._device)
        finally:
            del inputs, input_ids
            if self._device.type == "cuda":
                torch.cuda.empty_cache()
        dt_ms = round((time.monotonic() - t0) * 1000.0, 2)
        output_tokens = len(gen_list)
        raw_text = self._tok.decode(gen_list, skip_special_tokens=True)
        cleaned = clean_model_output(raw_text)
        tok_per_s = round(output_tokens / max(dt_ms / 1000.0, 1e-4), 1)
        return InterpretationResult(
            backend=self.backend,
            model=self.model_id,
            map_text=cleaned,
            word_count=count_words(cleaned),
            latency_ms=dt_ms,
            usage={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "tokens_per_second": tok_per_s,
            },
            transport=f"local_hf_{self.spec['quantization']}",
            audit=audit_map(cleaned, bundle),
            fallback_used=False,
            error=None,
        )

    def close(self) -> None:
        dev = self._device
        if self._model is not None:
            del self._model
            self._model = None
        if self._tok is not None:
            del self._tok
            self._tok = None
        self._device = None
        gc.collect()
        try:
            import torch

            if dev is not None and dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def __enter__(self) -> "LocalQwenInterpreter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def interpret_bundle(
    bundle: RegionEvidenceBundle,
    *,
    backend: str = "hydrogen",
    model: str | None = None,
    fallback_on_error: bool = False,
) -> InterpretationResult:
    """Interpret one RegionEvidenceBundle using the requested Phase-A backend."""
    if backend == "deterministic":
        return DeterministicInterpreter().interpret(bundle)
    if backend in {"hydrogen", "neon"}:
        return AgyInterpreter(backend=backend, model=model, fallback_on_error=fallback_on_error).interpret(bundle)
    if backend in LOCAL_QWEN_SPECS:
        with LocalQwenInterpreter(backend=backend, require_queue_guard=True) as interp:
            return interp.interpret(bundle)
    raise ValueError(f"Unknown backend {backend!r}")


def make_summarizer(
    *,
    backend: str = "hydrogen",
    model: str | None = None,
    task: str = "",
    fallback_on_error: bool = True,
) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    """Return a drop-in callable compatible with `Atlas.map_many(..., summarizer=...)`."""
    if backend == "deterministic":
        engine: Any = DeterministicInterpreter()
    elif backend in {"hydrogen", "neon"}:
        engine = AgyInterpreter(backend=backend, model=model, fallback_on_error=fallback_on_error)
    else:
        raise ValueError(f"make_summarizer supports 'deterministic', 'hydrogen', or 'neon' (got {backend!r})")

    def _summarizer(compact_multi: Mapping[str, Any]) -> dict[str, Any]:
        # Strictly allowlist-construct a RegionEvidenceBundle from Atlas.map_many's compact facts.
        regions_in = list(compact_multi.get("consensus_regions") or ())
        coarse_in = list(compact_multi.get("coarse_overview") or ())
        abs_in = dict(compact_multi.get("absence_summary") or {})
        raw_regions: list[dict[str, Any]] = []
        for r in regions_in[:5]:
            members = [
                {
                    "doc_id": str(rep.get("pointer", "")).split("@")[0],
                    "title": str(rep.get("title", "")),
                    "type": str(rep.get("type", "")),
                    "date": str(rep.get("date", "")),
                    "status": str(rep.get("status", "")),
                    "ref_no": "",
                    "superseded_by": [],
                    "unit_score": float(rep.get("unit_score", 0.0)),
                    "pointer": str(rep.get("pointer", "")),
                }
                for rep in (r.get("representatives") or ())[:4]
            ]
            raw_regions.append(
                {
                    "region_id": str(r.get("region_id", "")),
                    "parent_region_id": str(r.get("parent_region_id", "")),
                    "phrasing_hits": int(r.get("phrasing_hits", 1)),
                    "score": float(r.get("score", 0.0)),
                    "counts": {},
                    "descriptors": {},
                    "coarse_issuers": {},
                    "types": dict(r.get("types") or {}),
                    "date_range": dict(r.get("date_range") or {}),
                    "statuses": dict(r.get("statuses") or {}),
                    "members": members,
                    "authority_witnesses": list(r.get("authority_witnesses") or ())[:3],
                    "status_contrasts": [],
                    "centroid_neighbours": [],
                }
            )
        bundle = RegionEvidenceBundle.from_dict(
            {
                "corpus_id": str(compact_multi.get("corpus_id", "")),
                "version_pin": "",
                "generation": 0,
                "encoder": "",
                "bank": "default",
                "scan_mode": "auto",
                "task": task or (list(compact_multi.get("queries") or [""])[0]),
                "phrasings": [str(q) for q in (compact_multi.get("queries") or ())],
                "coarse_organization": coarse_in,
                "regions": raw_regions,
                "gaps_and_authority": {
                    "coverage_tier": str(abs_in.get("best_coverage_tier", "moderate")),
                    "best_unit_cos": float(abs_in.get("best_unit_cos", 0.0)),
                    "gap_confidence": str(abs_in.get("gap_confidence", "low")),
                    "epistemic_status": str(abs_in.get("epistemic_status", "OPEN_UNCALIBRATED")),
                    "withdrawn_nearby": list(abs_in.get("withdrawn_nearby") or ()),
                    "authority_witnesses": list(abs_in.get("authority_witnesses") or ()),
                    "authority_notes": list(abs_in.get("authority_notes") or ()),
                    "not_found_in_top_regions": list(abs_in.get("not_found_in_top_regions") or ()),
                    "outside_top_regions": [],
                },
                "corpus_terms": [],
                "map_cost": {},
                "bytes_read_from_text": 0,
            }
        )
        res = engine.interpret(bundle)
        return {
            "summary": res.map_text,
            "llm_model": res.model,
            "audit": res.audit,
        }

    return _summarizer
