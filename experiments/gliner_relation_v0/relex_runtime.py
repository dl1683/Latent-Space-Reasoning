"""Pinned GLiNER-Relex inference-only CPU fallback, independent of GLiNER2."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import urllib.request

MODEL_REPO = "knowledgator/gliner-relex-base-v1.0"
MODEL_REVISION = "e6a880049a19c5cc222a7a479c32e84b0d8cdd9a"
GLINER_REVISION = "beb41b3839267952d0f063c04dd6236e9fd93a38"
MODEL_PIN = f"{MODEL_REPO}@{MODEL_REVISION};gliner@{GLINER_REVISION}"
FILE_HASHES = {
    "added_tokens.json": "14fedd7e9f345ea45fd9b74245468121d5ccac83e523cad1680529d00bb0e8e8",
    "gliner_config.json": "213c70e4edcc05efb4ae86134b33b3172959e9adcfc2f760bc007a921bd2f920",
    "model.safetensors": "7186a83eb61b067bfc9fdfbe542a07c69cd39a446be0cfec170bd83f8a5b12b5",
    "special_tokens_map.json": "b2f1b2f15f29a6b6d9d6ea4eca1675d2c231a71477f151d48f79cc83a625ba21",
    "spm.model": "c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd",
    "tokenizer.json": "d9f64f3126faa24e3ef6bdc47e7120eef528a49cd8b447bdd6865bcf2043cd65",
    "tokenizer_config.json": "ee20eaa4db6f56045339841383f83e98cb79f1672a93bb76a9735243ca65d0fa",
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
        if path.exists() and digest(path) == FILE_HASHES[name]:
            return path.stat().st_size
        temporary = path.with_suffix(path.suffix + ".download")
        with urllib.request.urlopen(f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{name}", timeout=60) as source, temporary.open("wb") as target:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                target.write(block)
        if digest(temporary) != FILE_HASHES[name]:
            temporary.unlink()
            raise ValueError(f"Unqualified checkpoint artifact: {name}")
        temporary.replace(path)
        return path.stat().st_size

    with ThreadPoolExecutor(max_workers=4) as pool:
        sizes = list(pool.map(download, FILE_HASHES))
    return {"model_pin": MODEL_PIN, "bytes": sum(sizes), "license": "Apache-2.0"}


def load_model(root, threads=2):
    root = Path(root)
    for name, sha in FILE_HASHES.items():
        if digest(root / name) != sha:
            raise ValueError(f"Model artifact mismatch: {name}")
    if importlib.metadata.version("gliner") != "0.2.30" or importlib.metadata.version("transformers") != "4.57.0":
        raise ValueError("Use source-pinned GLiNER 0.2.30 with Transformers 4.57.0")
    package = Path(importlib.util.find_spec("gliner").origin).parent
    inventory = {p.relative_to(package).as_posix(): hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
                 for p in sorted(package.rglob("*.py"))}
    sha = hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if len(inventory) != 64 or sha != "c2413b58501963329202bd717b7d0f3cf434d019531af92e56cf76f896a4f80b":
        raise ValueError("GLiNER source differs from the pinned interface")
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be a positive integer")
    import torch
    from gliner import GLiNER

    torch.set_num_threads(threads)
    model = GLiNER.from_pretrained(str(root), map_location="cpu", local_files_only=True, dtype=torch.float32).eval()
    model._resident_model_pin = MODEL_PIN
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-to", required=True, type=Path)
    print(json.dumps(prepare_model(parser.parse_args().download_to)))
