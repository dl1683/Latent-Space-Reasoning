"""Encoder identity: an index only accepts the encoder that built it, and ONNX runs exactly the hashed bytes."""
import hashlib

import numpy as np
import pytest

from atlas.embed import (
    HashingEncoder,
    OnnxCpuEncoder,
    _encoder_fingerprint,
    _l2_normalize,
    qr_projection,
)
from atlas.engine import Atlas

VOCAB = {w: i for i, w in enumerate(("[PAD]", "[UNK]", "alpha", "beta", "gamma", "delta"))}


def onnx_export(root, seed, name):
    """A real one-node ONNX graph (embedding lookup) with a real word-level tokenizer."""
    onnx = pytest.importorskip("onnx")
    tokenizers = pytest.importorskip("tokenizers")
    from onnx import TensorProto, helper, numpy_helper

    emb = np.random.default_rng(seed).standard_normal((len(VOCAB), 8)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("Gather", ["emb", "input_ids"], ["last_hidden_state"], axis=0)], "tiny",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "s"])],
        [helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, ["b", "s", 8])],
        initializer=[numpy_helper.from_array(emb, "emb")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(root / name))
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=VOCAB, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok.save(str(root / "tokenizer.json"))
    return root / name, root / "tokenizer.json", emb


def onnx_encoder(model, tok, **kw):
    return OnnxCpuEncoder(model, tok, **{"dim": 4, "native_dim": 8, "batch_size": 2, "doc_prefix": "",
                                         "query_prefix": "", **kw})


def test_fingerprint_binds_the_recipe():
    ref = _encoder_fingerprint(HashingEncoder(dim=64))
    assert isinstance(ref, str) and ref == _encoder_fingerprint(HashingEncoder(dim=64))
    assert ref not in (_encoder_fingerprint(HashingEncoder(dim=64, seed=7)), _encoder_fingerprint(HashingEncoder(dim=32)))


def test_index_rejects_a_different_encoder(tmp_path):
    atlas = Atlas(encoder=HashingEncoder(dim=32, seed=1))
    atlas.maintain(add_or_edit_sources=[("a.txt", b"alpha beta"), ("b.txt", b"delta")],
                   rotate_epoch=True)
    atlas.save(tmp_path)
    loaded = Atlas.load(tmp_path, HashingEncoder(dim=32, seed=1))
    assert loaded.orient("alpha beta", k=1, empty_seed_floor=0.0).pointers[0].source_id == "a.txt"
    for other in (HashingEncoder(dim=32, seed=3), HashingEncoder(dim=64, seed=1)):
        with pytest.raises(ValueError, match="encoder_id|dim"):
            Atlas.load(tmp_path, other)


def test_onnx_batches_keep_input_order_and_artifact_swaps_fail_closed(tmp_path):
    model, tok, emb = onnx_export(tmp_path, 3, "tiny.onnx")
    texts = ["alpha", "beta gamma delta alpha", "gamma beta", "delta"]  # mixed lengths are batched by length
    enc = onnx_encoder(model, tok)
    expected = _l2_normalize(emb[[VOCAB[t.split()[0]] for t in texts]] @ qr_projection(8, 4))
    np.testing.assert_allclose(enc.encode(texts), expected, atol=1e-5)
    assert enc._onnx_sha256 == hashlib.sha256(model.read_bytes()).hexdigest()

    bound, original = onnx_encoder(model, tok), model.read_bytes()
    bound_id = bound.model_id
    model.write_bytes(onnx_export(tmp_path, 11, "other.onnx")[0].read_bytes())
    with pytest.raises(ValueError, match="changed on disk"):
        bound.encode(["alpha"])
    assert bound.model_id == bound_id != onnx_encoder(model, tok).model_id
    model.write_bytes(original)
    assert onnx_encoder(model, tok).model_id == bound_id
