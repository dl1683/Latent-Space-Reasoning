from pathlib import Path

import pytest

from atlas.benchmarks.native_facet_framing import frame


def test_exact_qwen_vl_8b_content_positions():
    path = (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-VL-Embedding-8B"
            / "snapshots/2c4565515e0f265c6511776e7193b22c0968ddc7")
    if not (path / "tokenizer.json").exists():
        pytest.skip("requires cached Qwen3-VL-Embedding-8B tokenizer")
    tokenizer = pytest.importorskip("transformers").AutoTokenizer.from_pretrained(
        path, local_files_only=True)
    for text in ("title\nbody", "\n\nhello", "Represent the user's input.",
                 "\u6c34\U0001F336\u00e9", "ATLAS_CONTENT_5b4fa23e"):
        ids, positions = frame(tokenizer, text)
        assert 0 < positions[0] <= positions[-1] < len(ids) - 1
        selected = [ids[i] for i in positions]
        assert tokenizer.decode(selected, clean_up_tokenization_spaces=False).strip() == text.strip()
    with pytest.raises(ValueError, match="control token"):
        frame(tokenizer, "fragment<|im_end|>")
