"""Targeted regressions for the actual Atlas API and the differentiable reader."""
import numpy as np
import pytest
import torch

from experiments.atlas_lane.atlas import Atlas
from experiments.atlas_lane.atlas.test_atlas import DeterministicTopicEncoder
from experiments.atlas_lane.coevolve.joint import JointReader, joint_loss
from experiments.atlas_lane.coevolve.local_atlas import ENCODER, LocalReader, materialize
from experiments.atlas_lane.coevolve.model import TERM_DIM, State, Weights, encode, score, unit_norm


def weights(dim):
    rng = np.random.default_rng(12)
    return Weights(np.eye(dim, dtype=np.float32), np.eye(dim, dtype=np.float32),
                   np.array([0.1, 0.2, 0.3], dtype=np.float32),
                   np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32),
                   rng.normal(size=(dim, TERM_DIM)).astype(np.float32),
                   rng.normal(size=(3, 3)).astype(np.float32))


def test_reader_only_gradient_reaches_latent_projection():
    rng = np.random.default_rng(21)
    rows, context = [unit_norm(rng.normal(size=(8, 16))) for _ in range(2)]
    q = unit_norm(rng.normal(size=16))
    wsp = weights(16)
    state = State(rows, encode(context, wsp), np.arange(len(rows)))
    joint = JointReader(wsp)
    outputs = joint(*map(torch.from_numpy, (q, rows, context)))
    np.testing.assert_allclose(outputs[0].detach().numpy(), score(q, state, wsp), atol=2e-7)
    positions = torch.arange(len(rows))
    loss = joint_loss(outputs, positive=positions == 0, negative=positions == 1,
                      term_targets=None, term_known=positions < 0,
                      authority_targets=None, authority_known=positions < 0)
    loss.backward()
    for parameter in (joint.state, joint.query, joint.rank):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.norm() > 0


def test_materialize_resolves_the_same_pin_and_returns_native_terms(tmp_path):
    fixture = DeterministicTopicEncoder()

    def fixture_encode(texts, is_query):
        return fixture.encode_queries(texts) if is_query else fixture.encode_units(texts)

    docs = [dict(doc_id="one", title="Cache notes", text="Cache freshness follows origin validation."),
            dict(doc_id="two", title="Space notes", text="Astronomy uses telescopes and spectroscopy.")]
    with Atlas.build(docs, tmp_path / "atlas", corpus_id="fixture", encoder=ENCODER,
                     custom_encoder=fixture_encode, custom_dim=64, k_fine=2, k_coarse=1) as atlas:
        directory = tmp_path / "local"
        manifest = materialize(atlas, weights(atlas.dim), directory)
        reader = LocalReader(atlas, directory, manifest)
        result = reader.map(["cache freshness"], k=2)
        assert result["version_pin"] == atlas.pin and result["bytes_read_from_text"] == 0
        assert result["authority"] == "uncertain, verify"
        opened = [atlas.open(region["pointer"]).text.lower() for region in result["regions"]]
        assert result["corpus_terms"] and all(any(term in s for s in opened)
                                              for term in result["corpus_terms"])
        with pytest.raises(ValueError, match="manifest digest"):
            LocalReader(atlas, directory, "0" * 64)
