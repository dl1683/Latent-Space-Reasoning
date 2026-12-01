"""Ingest-time line lens: encode EVERY line of the shared ICICI units once (query blind, GPU).

Output (C:/Users/devan/lsr_atlas_data/authority/lines/): lines.npy (N x 384 fp16, normalized bge-small
CLS), line_index.npy (N x 3 int32: unit, start, end — exact char pointers into the unit text),
meta.json. Zero SGD; no labels touched. Run through gpu_queue (batch tag aof).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), "C:/Users/devan/Projects/AI Moonshots/moonshot-sutra"]
from icici_data import OUT, load_units  # noqa: E402
from register import ENCODER, lines_of  # noqa: E402


def main():
    import torch
    from sentence_transformers import SentenceTransformer
    from astra.tools.thermal_guard import thermal_pace
    t0 = time.time()
    text, doc, part, V, H = load_units()
    idx = np.array([(u, s, e) for u, t in enumerate(text) for s, e in lines_of(t)], np.int32)
    out = OUT / "lines"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "line_index.npy", idx)
    L = np.lib.format.open_memmap(out / "lines.npy", mode="w+", dtype=np.float16, shape=(len(idx), 384))
    m = SentenceTransformer(ENCODER, device="cuda")
    m.half()
    step = 200_000
    for a in range(0, len(idx), step):
        batch = [text[u][s:e] for u, s, e in idx[a:a + step]]
        L[a:a + len(batch)] = m.encode(batch, batch_size=1024, normalize_embeddings=True,
                                       convert_to_numpy=True, show_progress_bar=False).astype(np.float16)
        print(f"{a + len(batch)}/{len(idx)} {time.time() - t0:.0f}s", flush=True)
        thermal_pace(target_c=82)
    L.flush()
    json.dump(dict(encoder=ENCODER, lines=int(len(idx)), dim=384, dtype="float16", fp16_model=True,
                   max_seq_length=m.max_seq_length, seconds=round(time.time() - t0, 1),
                   peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                   producer="components/authority/encode_lines.py"),
              open(out / "meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
