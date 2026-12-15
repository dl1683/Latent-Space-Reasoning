"""CPU-only checks with the installed 8B processor. No model or download."""
from io import BytesIO
from pathlib import Path

import pytest
import torch

from atlas.benchmarks.native_facet_pilot import REVISION
from atlas.benchmarks.native_multimodal import prepare, tensor_digest


def test_native_records_reverse_as_units_and_preserve_position_grid():
    path = (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-VL-Embedding-8B"
            / "snapshots" / REVISION)
    if not (path / "preprocessor_config.json").exists():
        pytest.skip("requires pinned 8B processor")
    transformers = pytest.importorskip("transformers")
    image = pytest.importorskip("PIL.Image")
    processor = transformers.AutoProcessor.from_pretrained(path, local_files_only=True)
    config = transformers.Qwen3VLConfig.from_pretrained(path, local_files_only=True)

    def patch(color):
        raw = BytesIO()
        image.new("RGB", (63, 37), color).save(raw, format="PNG")
        return raw.getvalue()

    records = [("North", patch("red")), ("A public text record.", None), ("South", patch("blue"))]
    a, b = [prepare(processor, config, order, max_tokens=4096) for order in (records, records[::-1])]
    assert a["image_grid_thw"].tolist() == [[1, 16, 16]] * 2
    assert tensor_digest(a["pixel_values"]) != tensor_digest(b["pixel_values"])
    assert torch.equal(a["pixel_values"].reshape(2, 256, -1).flip(0), b["pixel_values"].reshape(2, 256, -1))
    for i in range(3):
        ids = a["input_ids"][0, a["owners"] == i]
        assert ids[-1] == 151643
        assert torch.equal(ids, b["input_ids"][0, b["owners"] == 2-i])
    for i in (0, 2):
        off = list(a["offsets"][i])
        assert len(off) == 64 and a["mm_token_type_ids"][0, off].all()
        pos = a["position_ids"][:, 0, off]
        assert (pos.amax(1) - pos.amin(1)).tolist() == [0, 7, 7]
    with pytest.raises(ValueError, match="token cap"):
        prepare(processor, config, records, max_tokens=a["input_ids"].numel()-1)
    with pytest.raises(ValueError, match="plain"):
        prepare(processor, config, [("<|image_pad|>", None), *records], max_tokens=4096)
    with pytest.raises(ValueError, match="both"):
        prepare(processor, config, records[1:2], max_tokens=4096)
