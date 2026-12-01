"""Run a single OpenCode judge against an isolated, CPU-only local backend."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen

import psutil

from judge import STORE, write

OLLAMA_MODEL = "gemma3:4b"
JUDGE_MODEL = f"e2e-local/{OLLAMA_MODEL}"
OPENCODE_EXE = STORE / "owner-opencode-cli/opencode.exe"
OPENCODE_LOCK = STORE / "owner-opencode-cli/package-lock.json"
MODEL_ROOT = Path.home() / ".ollama/models"
MODEL_MANIFEST = MODEL_ROOT / "manifests/registry.ollama.ai/library/gemma3/4b"
HOST_GB = 6
JUDGE_CONTEXT = 12288


def configure(directory, address):
    write(directory / "opencode.json", {
        "model": JUDGE_MODEL, "snapshot": False, "autoupdate": False,
        "permission": {"*": "deny"}, "enabled_providers": ["e2e-local"],
        "provider": {"e2e-local": {
            "name": "Isolated local judge", "npm": "@ai-sdk/openai-compatible",
            "options": {"baseURL": f"http://{address}/v1", "apiKey": "local-only"},
            "models": {OLLAMA_MODEL: {"name": "Gemma 3 4B local", "tool_call": False,
                                "limit": {"context": JUDGE_CONTEXT, "output": 512}}},
        }},
    })


def cli_env(directory):
    profile = directory / "profile"
    return dict(os.environ, OPENCODE_CONFIG=str(directory / "opencode.json"),
                XDG_CONFIG_HOME=str(profile / "config"), XDG_DATA_HOME=str(profile / "data"),
                XDG_STATE_HOME=str(profile / "state"), XDG_CACHE_HOME=str(profile / "cache"))


def cpu_residency(address):
    with urlopen(f"http://{address}/api/ps", timeout=5) as response:
        models = json.load(response)["models"]
    if len(models) != 1 or models[0]["name"] != OLLAMA_MODEL or models[0]["size_vram"] != 0:
        raise RuntimeError("The isolated OpenCode backend did not confirm CPU-only Gemma 3 4B")
    return {key: models[0][key] for key in ("name", "digest", "size", "size_vram")}


@contextmanager
def judge_server(directory):
    """Bind an owned loopback server and leave the user's Ollama service alone."""
    exe = shutil.which("ollama")
    if not exe or not MODEL_MANIFEST.is_file():
        raise RuntimeError("The cached Ollama Gemma 3 4B judge is unavailable")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{sock.getsockname()[1]}"
    env = dict(os.environ, OLLAMA_HOST=address, OLLAMA_MODELS=str(MODEL_ROOT),
               OLLAMA_NO_CLOUD="1", OLLAMA_NOPRUNE="1", OLLAMA_NUM_PARALLEL="1",
               OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_CONTEXT_LENGTH=str(JUDGE_CONTEXT), OLLAMA_KEEP_ALIVE="30m",
               CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1",
               GGML_VK_VISIBLE_DEVICES="-1", OLLAMA_IGPU_ENABLE="0", OMP_NUM_THREADS="4")
    with (directory / "judge-server.log").open("xb") as log:
        server = subprocess.Popen([exe, "serve"], env=env, cwd=directory, stdout=log,
                                  stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        owner = psutil.Process(server.pid)
        try:
            owner.cpu_affinity(owner.cpu_affinity()[:4])
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError("The owned Ollama backend exited during startup")
                try:
                    with urlopen(f"http://{address}/api/tags", timeout=5) as response:
                        response.read()
                    break
                except (URLError, TimeoutError):
                    time.sleep(.5)
            else:
                raise TimeoutError("The owned Ollama backend did not become ready")
            yield address
        finally:
            # Only this invocation's owned process tree is stopped.
            children = owner.children(recursive=True) if owner.is_running() else []
            server.terminate()
            for child in children:
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    pass
            server.wait(timeout=10)
