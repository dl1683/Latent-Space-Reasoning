"""Pinned, inference-only GLiNER2.5 CPU runtime. Downloads are explicit."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import urllib.request

MODEL_REPO = "fastino/gliner2.5-small-v1"
MODEL_REVISION = "b5d42bf7dc7d01c40304ae4ed43c2f13c325a75b"
GLINER_REVISION = "5be80525b648a2fb20246958421b885ae9e49fbb"
MODEL_PIN = f"{MODEL_REPO}@{MODEL_REVISION};gliner2@{GLINER_REVISION}"
SOURCE_COUNT = 98
SOURCE_SHA256 = "ee1086aa092e6c090de506a37fff80dc5b91bf50665d90eb64bede70418f6589"
FILE_HASHES = {
    "config.json": "1b4e63ac964dc4204165bd1420735cd4c2e4bce97394d0b69fa3f7ea192a8e97",
    "encoder_config/config.json": "db837d0dc587f5858687ef860c1f400de10f3c3e44f88daef8cbda80d74e4c9c",
    "tokenizer.json": "cbc8ae6037812709c9c26f2a160f8dc48b0440bcb79c8141804259ae2d6adac3",
    "tokenizer_config.json": "0bf3ea0873234bd9bfdd3853c440395009ac6365a925b91654daed5396d655e1",
    "model.safetensors": "4ee982787ace270d4bf15dbcb28ced38e0aa201372347114ceedd6336055de2b",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare_model(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    def download(name):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and digest(path) == FILE_HASHES[name]:
            return name, path.stat().st_size
        temporary = path.with_suffix(path.suffix + ".download")
        url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{name}"
        with urllib.request.urlopen(url, timeout=60) as source, temporary.open("wb") as target:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                target.write(block)
        if digest(temporary) != FILE_HASHES[name]:
            temporary.unlink()
            raise ValueError(f"Unqualified model artifact: {name}")
        temporary.replace(path)
        return name, path.stat().st_size

    with ThreadPoolExecutor(max_workers=4) as pool:
        sizes = dict(pool.map(download, FILE_HASHES))
    return {"model_pin": MODEL_PIN, "bytes": sum(sizes.values()), "license": "Apache-2.0"}


def load_model(root, threads=2):
    """Validate source and local weights before loading; never download implicitly."""
    root = Path(root)
    for name, expected in FILE_HASHES.items():
        if digest(root / name) != expected:
            raise ValueError(f"Model artifact mismatch: {name}")
    if importlib.metadata.version("transformers") != "4.57.0":
        raise ValueError("This adapter is qualified with Transformers 4.57.0")
    spec = importlib.util.find_spec("gliner2")
    if spec is None:
        raise ImportError("Install the source-pinned GLiNER2 package or set PYTHONPATH")
    package = Path(spec.origin).parent
    inventory = {
        path.relative_to(package).as_posix(): hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
        for path in sorted(package.rglob("*.py"))
    }
    actual = hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if len(inventory) != SOURCE_COUNT or actual != SOURCE_SHA256:
        raise ValueError("GLiNER2 source differs from the pinned checkpoint interface")
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be a positive integer")
    import torch
    from gliner2 import AutoExtractor

    torch.set_num_threads(threads)
    model = AutoExtractor.from_pretrained(
        str(root), map_location="cpu", local_files_only=True,
    ).float().eval()
    model._resident_model_pin = MODEL_PIN
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-to", required=True, type=Path)
    print(json.dumps(prepare_model(parser.parse_args().download_to)))
