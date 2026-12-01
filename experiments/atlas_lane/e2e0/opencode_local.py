"""Run a single OpenCode judge against an isolated, CPU-only local backend."""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen

import psutil

from judge import write

JUDGE_MODEL = "e2e-local/phi4"
OLLAMA_MODEL = "phi4:latest"
MODEL_ROOT = Path.home() / ".ollama/models"
MODEL_MANIFEST = MODEL_ROOT / "manifests/registry.ollama.ai/library/phi4/latest"
HOST_GB = 14


def configure(directory, address):
    write(directory / "opencode.json", {
        "model": JUDGE_MODEL, "snapshots": False,
        "permissions": [{"action": "*", "resource": "*", "effect": "deny"}],
        "providers": {"e2e-local": {
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {"baseURL": f"http://{address}/v1"},
            "models": {"phi4": {"modelID": OLLAMA_MODEL,
                                "capabilities": {"tools": False, "input": ["text"], "output": ["text"]},
                                "limit": {"context": 16384, "output": 512}}},
        }},
    })


@contextmanager
def judge_server(directory):
    """Bind an owned loopback server and leave the user's Ollama service alone."""
    exe = shutil.which("ollama")
    if not exe or not MODEL_MANIFEST.is_file():
        raise RuntimeError("The cached Ollama Phi-4 judge is unavailable")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{sock.getsockname()[1]}"
    env = dict(os.environ, OLLAMA_HOST=address, OLLAMA_MODELS=str(MODEL_ROOT),
               OLLAMA_NO_CLOUD="1", OLLAMA_NOPRUNE="1", OLLAMA_NUM_PARALLEL="1",
               OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_CONTEXT_LENGTH="16384", OLLAMA_KEEP_ALIVE="30m",
               CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1",
               GGML_VK_VISIBLE_DEVICES="-1", OLLAMA_IGPU_ENABLE="0", OMP_NUM_THREADS="4")
    with (directory / "judge-server.log").open("xb") as log:
        server = subprocess.Popen([exe, "serve"], env=env, cwd=directory, stdout=log,
                                  stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        owner = psutil.Process(server.pid)
        try:
            owner.cpu_affinity(owner.cpu_affinity()[:4])
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError("The owned Ollama backend exited during startup")
                try:
                    with urlopen(f"http://{address}/api/tags", timeout=2) as response:
                        response.read()
                    break
                except URLError:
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
