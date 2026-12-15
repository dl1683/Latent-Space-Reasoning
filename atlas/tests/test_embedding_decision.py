import numpy as np
import pytest

from atlas.benchmarks.embedding_decision import compile_table, option_scores, walk
from atlas.benchmarks.embedding_decision_index import DecisionIndex
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


class Tokenizer:
    def __call__(self, text, **kwargs):
        return {"input_ids": list(text.encode())}

    def apply_chat_template(self, messages, **kwargs):
        return messages[-1]["content"]


def test_option_reversal_skips_cycles_and_keeps_ties_stable():
    scores = np.zeros((4, 2, 3))
    scores[0, 1, 0] = 3
    table = compile_table("dbca", scores)
    assert table["a"] == ("d", "b", "c")
    assert walk(table, "a", 8) == ("d", "b", "c")
    scores[0, 1, 1] = np.nan
    with pytest.raises(ValueError, match="logit|layout"):
        compile_table("abcd", scores)


def test_final_token_options_only_and_cap_before_forward():
    from types import SimpleNamespace
    import torch

    class Batch:
        input_ids = torch.tensor([[0, 3], [4, 5]])
        attention_mask = torch.tensor([[0, 1], [1, 1]])

        def to(self, device):
            assert device == "cpu"
            return self

    def model(**kw):
        assert not kw["use_cache"] and kw["logits_to_keep"] == 1
        assert torch.equal(kw["attention_mask"], Batch.attention_mask)
        return SimpleNamespace(logits=torch.arange(16).reshape(2, 1, 8))

    model.training = False
    tokenizer = SimpleNamespace(padding_side="left", pad=lambda *a, **kw: Batch())
    args = model, tokenizer, [[3], [4, 5]], (5, 2)
    np.testing.assert_array_equal(option_scores(*args, device="cpu", max_tokens=2), [[5, 2], [13, 10]])
    with pytest.raises(ValueError, match="length"):
        option_scores(*args, device="cpu", max_tokens=1)


def test_decision_restore_verifies_without_model(tmp_path):
    data = {str(i): f"source {i}".encode() for i in range(5)}
    directory = tmp_path / "index"
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    calls = []

    def score(pair, letters):
        calls.append(pair)
        assert letters == (65, 66, 67, 68)
        return [[0, 0, 0, 1], [1, 0, 0, 0]]

    with pytest.raises(ValueError, match="token cap"):
        DecisionIndex.build(atlas, directory, data, Tokenizer(), score, max_tokens=1)
    assert not calls
    index = DecisionIndex.build(atlas, directory, data, Tokenizer(), score, max_tokens=500)
    assert len(calls) == 5
    runtime = "b" * 64
    blob, receipt = index.export(runtime_sha256=runtime)
    assert len(blob) == 40
    loaded = Atlas.load(directory, atlas.encoder)

    def restore(raw=blob, digest=runtime):
        return DecisionIndex.restore(loaded, directory, raw, receipt=receipt, runtime_sha256=digest)

    for params in ({"raw": blob[:-1]}, {"digest": "a" * 64}):
        with pytest.raises(ValueError, match="receipt"):
            restore(**params)
    restored = restore()
    lead = restored.pointers[0]
    assert restored.plan(lead) == index.plan(lead)
    assert [p.source_id for p in restored.plan(lead)] == ["0", "4", "3"]
    files = {k: tmp_path / k for k in data}
    for k, path in files.items():
        path.write_bytes(data[k])
    assert len(restored.read(OpenLedger(files, 2, 100), "q", lead)) == 2
    assert len(restored.read(OpenLedger(files, 5, 8), "q", lead)) == 1
    assert len(calls) == 5
    atlas.maintain(add_or_edit_sources=[("4", b"changed")], persist_dir=directory)
    with pytest.raises(RuntimeError, match="generation changed"):
        restored.plan(lead)


def test_larger_index_requires_bounded_candidate_provider(tmp_path):
    atlas = Atlas()
    data = {str(i): f"source {i}".encode() for i in range(12)}
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    args = (atlas, tmp_path, data, Tokenizer(), lambda pair, letters: np.zeros((2, len(letters))))
    with pytest.raises(ValueError, match="candidate index"):
        DecisionIndex.build(*args, max_tokens=500)
    with pytest.raises(ValueError, match="cross-source"):
        DecisionIndex.build(*args, max_tokens=500, candidates=lambda p, k: [p])
    pointers = tuple(atlas.snapshot.pointers)
    index = DecisionIndex.build(*args, max_tokens=500,
                                candidates=lambda p, k: [q for q in pointers if q != p][:k])
    assert len(index.plan(pointers[0])) == 3
