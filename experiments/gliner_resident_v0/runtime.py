"""Pinned CPU runtime for the resident GLiNER component. No implicit downloads."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import urllib.request

MODEL_REPO = "knowledgator/gliner-bi-edge-v2.0"
MODEL_REVISION = "3a401e4902d93df04971c795fb1f42f37801aced"
WEIGHT_SHA256 = "185e0841b73fc671e2da60ce6f9be857abba9771d6424a1267b7908988be48b9"
GLINER_REVISION = "beb41b3839267952d0f063c04dd6236e9fd93a38"
LABEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"
LABEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_PIN = f"{MODEL_REPO}@{MODEL_REVISION};gliner@{GLINER_REVISION};labels@{LABEL_REVISION}"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare_model(root):
    """Explicitly download the qualified weights and pinned tokenizer files."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    jobs = [(MODEL_REPO, MODEL_REVISION, name, "model") for name in (
        "gliner_config.json", "pytorch_model.bin", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json")]
    jobs += [(LABEL_REPO, LABEL_REVISION, name, "labels") for name in (
        "config.json", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "vocab.txt")]

    def download(job):
        repo, revision, name, subdir = job
        relative = f"{subdir}/{name}"
        path = root / relative
        path.parent.mkdir(exist_ok=True)
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        temporary = path.with_suffix(path.suffix + ".download")
        with urllib.request.urlopen(url, timeout=60) as source, temporary.open("wb") as target:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                target.write(block)
        if name == "pytorch_model.bin" and digest(temporary) != WEIGHT_SHA256:
            temporary.unlink()
            raise ValueError("Checkpoint hash differs from the qualified GLiNER weights")
        temporary.replace(path)
        return relative, {"sha256": digest(path), "bytes": path.stat().st_size, "url": url}

    with ThreadPoolExecutor(max_workers=4) as pool:
        files = dict(pool.map(download, jobs))
    receipt = {"model_pin": MODEL_PIN, "license": "Apache-2.0", "files": files}
    (root / "MODEL.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def load_model(root, threads=2):
    """Verify local artifacts, then load CPU fp32. Query execution is offline."""
    root = Path(root)
    receipt = json.loads((root / "MODEL.json").read_text())
    lock = json.loads(Path(__file__).with_name("model.lock.json").read_text())
    if receipt["model_pin"] != MODEL_PIN:
        raise ValueError("Unexpected model pin")
    if receipt.get("files") != lock["files"]:
        raise ValueError("Incomplete or altered model/tokenizer inventory")
    if importlib.metadata.version("gliner") != "0.2.30":
        raise ValueError("Install the source-pinned GLiNER version from requirements.txt")
    if importlib.metadata.version("transformers") != "4.57.0":
        raise ValueError("This adapter is qualified with Transformers 4.57.0")
    package = Path(importlib.util.find_spec("gliner").origin).parent
    source_hashes = {
        p.relative_to(package).as_posix(): hashlib.sha256(p.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        for p in sorted(package.rglob("*.py"))
    }
    source_hash = hashlib.sha256(json.dumps(source_hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if len(source_hashes) != lock["gliner_python_file_count"] or source_hash != lock["gliner_python_source_sha256"]:
        raise ValueError("Installed GLiNER code differs from the qualified source revision")
    for relative, record in receipt["files"].items():
        path = root / relative
        if not path.resolve().is_relative_to(root.resolve()) or digest(path) != record["sha256"]:
            raise ValueError(f"Model artifact mismatch: {relative}")
    if digest(root / "model/pytorch_model.bin") != WEIGHT_SHA256:
        raise ValueError("Unqualified GLiNER weights")
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be a positive integer")
    import torch
    from gliner import GLiNER
    from transformers import AutoTokenizer

    torch.set_num_threads(threads)
    model = GLiNER.from_pretrained(
        str(root / "model"), map_location="cpu", local_files_only=True,
        dtype=torch.float32,
        labels_tokenizer=AutoTokenizer.from_pretrained(str(root / "labels"), local_files_only=True),
    ).eval()
    model._resident_model_pin = MODEL_PIN
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-to", required=True, type=Path)
    args = parser.parse_args()
    receipt = prepare_model(args.download_to)
    print(json.dumps({"model_pin": receipt["model_pin"],
                      "downloaded_bytes": sum(x["bytes"] for x in receipt["files"].values())}))
