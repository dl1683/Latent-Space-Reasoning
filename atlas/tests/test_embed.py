"""CPU tests for local-encoder metadata resolution, versioned profiles, and lifecycle.

Hermetic: fake snapshot directories hold only the Sentence-Transformers JSON metadata; the
reload test patches the HF loaders with tiny fakes. No weights, downloads, or GPU.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import contextlib
import gc
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from atlas.embed import (
    HARRIER_DEFAULT_QUERY_PREFIX,
    HARRIER_NATIVE_DIM,
    HashingEncoder,
    LocalTransformerEncoder,
    _detect_pooling_from_config,
    _encoder_fingerprint,
    make_harrier_encoder,
    resolve_encoder_prompts,
)
from atlas import cli, mcp_orient
from atlas import embed as embed_mod
from atlas.embed import ONNX_MAX_THREADS, OnnxCpuEncoder, default_onnx_threads, make_bge_onnx_encoder
from atlas.engine import Atlas

HARRIER_PROMPTS = {
    "web_search_query": HARRIER_DEFAULT_QUERY_PREFIX,
    "sts_query": "Instruct: Retrieve semantically similar text\nQuery: ",
}
LASTTOKEN_BOOLS = {
    "word_embedding_dimension": 1024,
    "pooling_mode_cls_token": False,
    "pooling_mode_mean_tokens": False,
    "pooling_mode_max_tokens": False,
    "pooling_mode_mean_sqrt_len_tokens": False,
    "pooling_mode_weightedmean_tokens": False,
    "pooling_mode_lasttoken": True,
    "include_prompt": True,
}


class _TmpCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        gc.collect()
        self.tmp.cleanup()

    def snap(self, name: str = "plain-model", *, pooling=None, st_config=None, raw_pooling: str | None = None) -> Path:
        path = self.root / name
        path.mkdir(parents=True, exist_ok=True)
        if pooling is not None or raw_pooling is not None:
            (path / "1_Pooling").mkdir(exist_ok=True)
            text = raw_pooling if raw_pooling is not None else json.dumps(pooling)
            (path / "1_Pooling" / "config.json").write_text(text, encoding="utf-8")
        if st_config is not None:
            text = st_config if isinstance(st_config, str) else json.dumps(st_config)
            (path / "config_sentence_transformers.json").write_text(text, encoding="utf-8")
        return path

    def harrier_snap(self, *, pooling=LASTTOKEN_BOOLS, prompts=HARRIER_PROMPTS, rev: str = "f9b9dc8d367d443f") -> Path:
        st = None if prompts is None else {"prompts": prompts, "similarity_fn_name": "cosine"}
        return self.snap(
            f"models--microsoft--harrier-oss-v1-0.6b/snapshots/{rev}", pooling=pooling, st_config=st
        )


# --------------------------------------------------------------------------- pooling detection


class DetectPoolingTests(_TmpCase):
    def test_legacy_bool_flags(self) -> None:
        cases = {
            "pooling_mode_lasttoken": "last_token",
            "pooling_mode_cls_token": "cls",
            "pooling_mode_mean_tokens": "mean",
        }
        for key, want in cases.items():
            cfg = {k: False for k in LASTTOKEN_BOOLS if k.startswith("pooling_mode_")}
            cfg[key] = True
            self.assertEqual(_detect_pooling_from_config(self.snap(key, pooling=cfg)), want)

    def test_string_pooling_mode(self) -> None:
        for mode, want in (("lasttoken", "last_token"), ("last_token", "last_token"), ("cls", "cls"), ("mean", "mean")):
            path = self.snap(f"s-{mode}", pooling={"pooling_mode": mode, "pooling_mode_cls_token": True})
            self.assertEqual(_detect_pooling_from_config(path), want)  # string wins over legacy bools

    def test_unsupported_string_mode_raises(self) -> None:
        for mode in ("max", "weightedmean", "mean_sqrt_len_tokens", "LastToken"):
            with self.assertRaisesRegex(ValueError, "Unsupported pooling_mode"):
                _detect_pooling_from_config(self.snap(f"u-{mode}", pooling={"pooling_mode": mode}))

    def test_multiple_bool_modes_raise(self) -> None:
        cfg = {"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": True}
        with self.assertRaisesRegex(ValueError, "Multiple pooling modes"):
            _detect_pooling_from_config(self.snap(pooling=cfg))

    def test_single_unsupported_bool_mode_raises(self) -> None:
        for key in ("pooling_mode_max_tokens", "pooling_mode_mean_sqrt_len_tokens", "pooling_mode_weightedmean_tokens"):
            with self.assertRaisesRegex(ValueError, "Unsupported pooling mode"):
                _detect_pooling_from_config(self.snap(key, pooling={key: True}))

    def test_non_bool_truthy_values_are_ignored(self) -> None:
        self.assertIsNone(_detect_pooling_from_config(self.snap("a", pooling={"pooling_mode_lasttoken": 1})))
        self.assertIsNone(_detect_pooling_from_config(self.snap("b", pooling={"pooling_mode_cls_token": "true"})))
        mixed = {"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": 1}
        self.assertEqual(_detect_pooling_from_config(self.snap("c", pooling=mixed)), "cls")
        self.assertIsNone(_detect_pooling_from_config(self.snap("d", pooling={k: False for k in mixed})))

    def test_missing_or_malformed_returns_none(self) -> None:
        self.assertIsNone(_detect_pooling_from_config(self.snap("missing")))
        self.assertIsNone(_detect_pooling_from_config(self.snap("bad", raw_pooling="{not json")))
        self.assertIsNone(_detect_pooling_from_config(self.snap("list", raw_pooling="[1, 2]")))
        with self.assertRaises(ValueError):
            _detect_pooling_from_config(self.snap("nonstr", pooling={"pooling_mode": 3}))

    def test_auto_pooling_prefers_config_over_path_heuristic(self) -> None:
        # Path says "bge" (heuristic -> cls) but metadata declares mean pooling.
        path = self.snap("bge-like-model", pooling={"pooling_mode_mean_tokens": True})
        self.assertEqual(LocalTransformerEncoder(path, pooling="auto")._pooling, "mean")
        self.assertEqual(LocalTransformerEncoder(path, pooling="cls")._pooling, "cls")  # explicit override
        # No metadata: heuristic fallback unchanged.
        self.assertEqual(LocalTransformerEncoder(self.snap("bge-nometa"), pooling="auto")._pooling, "cls")
        self.assertEqual(LocalTransformerEncoder(self.snap("qwen-nometa"), pooling="auto")._pooling, "last_token")
        self.assertEqual(LocalTransformerEncoder(self.snap("other-nometa"), pooling="auto")._pooling, "mean")
        bad = self.snap("multi", pooling={"pooling_mode_cls_token": True, "pooling_mode_max_tokens": True})
        with self.assertRaises(ValueError):
            LocalTransformerEncoder(bad, pooling="auto")


# --------------------------------------------------------------------------- prompt resolution


class ResolvePromptsTests(_TmpCase):
    def test_harrier_style(self) -> None:
        path = self.snap(st_config={"prompts": HARRIER_PROMPTS})
        self.assertEqual(resolve_encoder_prompts(path), (HARRIER_DEFAULT_QUERY_PREFIX, ""))

    def test_embeddinggemma_style(self) -> None:
        prompts = {"query": "task: search result | query: ", "document": "title: none | text: ", "Retrieval-query": "x"}
        path = self.snap(st_config={"prompts": prompts})
        self.assertEqual(resolve_encoder_prompts(path), ("task: search result | query: ", "title: none | text: "))

    def test_key_order_and_fallback_keys(self) -> None:
        prompts = {"Retrieval-query": "rq: ", "Retrieval-document": "rd: ", "Document": "D: "}
        self.assertEqual(resolve_encoder_prompts(self.snap(st_config={"prompts": prompts})), ("rq: ", "rd: "))
        # A non-string earlier key is skipped, not taken.
        prompts = {"web_search_query": None, "query": "q: ", "document": 5, "Document": "D: "}
        self.assertEqual(resolve_encoder_prompts(self.snap("b", st_config={"prompts": prompts})), ("q: ", "D: "))

    def test_whitespace_and_explicit_empty_preserved(self) -> None:
        prompts = {"web_search_query": "  Query:\t\n ", "query": "never", "document": "", "Document": "never"}
        path = self.snap(st_config={"prompts": prompts})
        self.assertEqual(resolve_encoder_prompts(path), ("  Query:\t\n ", ""))

    def test_non_mapping_and_missing_fall_back(self) -> None:
        self.assertEqual(resolve_encoder_prompts(self.snap("none")), ("", ""))
        self.assertEqual(resolve_encoder_prompts(self.snap("list", st_config={"prompts": ["query: "]})), ("", ""))
        self.assertEqual(resolve_encoder_prompts(self.snap("noprompts", st_config={"x": 1})), ("", ""))
        self.assertEqual(resolve_encoder_prompts(self.snap("bad", st_config="{oops")), ("", ""))

    def test_auto_prefixes_on_encoder(self) -> None:
        path = self.snap(st_config={"prompts": {"query": "Q: ", "document": "D: "}})
        enc = LocalTransformerEncoder(path, doc_prefix="auto", query_prefix="auto")
        self.assertEqual((enc._query_prefix, enc._doc_prefix), ("Q: ", "D: "))
        enc = LocalTransformerEncoder(path, query_prefix="auto")
        self.assertEqual((enc._query_prefix, enc._doc_prefix), ("Q: ", "search_document: "))
        enc = LocalTransformerEncoder(path)  # defaults unchanged
        self.assertEqual((enc._query_prefix, enc._doc_prefix), ("search_query: ", "search_document: "))


# --------------------------------------------------------------------------- profiles + Harrier


class _ProfileHashEncoder(HashingEncoder):
    """HashingEncoder posing as a versioned-profile encoder with a chosen id/dim."""

    def __init__(self, dim: int, model_id: str) -> None:
        super().__init__(dim=dim, seed=11)
        self._mid = model_id

    @property
    def model_id(self) -> str:
        return self._mid

    @property
    def profile(self) -> str:
        return "test-v1"


class ProfileAndHarrierTests(_TmpCase):
    def test_legacy_model_id_unchanged(self) -> None:
        path = self.snap("models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")
        enc = LocalTransformerEncoder(path, dim=256, doc_prefix="", trust_remote_code=False, matryoshka=False)
        self.assertIsNone(enc.profile)
        self.assertEqual(enc.model_id, "hf:BAAI--bge-small-en-v1.5@5c38ec7c405e:d=256:pool=cls")

    def test_versioned_profile_fingerprints_every_knob(self) -> None:
        path = self.snap("models--org--m/snapshots/abcdef0123456789")
        base = dict(dim=64, doc_prefix="", query_prefix="Q: ", max_length=512, matryoshka=False, pooling="last_token")
        ref = LocalTransformerEncoder(path, profile="harrier-v1", **base)
        self.assertEqual(ref.profile, "harrier-v1")
        self.assertRegex(ref.model_id, r"^hf:org--m@abcdef012345:d=64:pool=last_token:harrier-v1:[0-9a-f]{12}$")
        self.assertEqual(ref.model_id, LocalTransformerEncoder(path, profile="harrier-v1", **base).model_id)
        variants = [
            {"query_prefix": "Q:  "},
            {"doc_prefix": "D: "},
            {"max_length": 256},
            {"matryoshka": True},
            {"pooling": "mean"},
            {"dim": 32},
        ]
        ids = {ref.model_id}
        for v in variants:
            ids.add(LocalTransformerEncoder(path, profile="harrier-v1", **{**base, **v}).model_id)
        ids.add(LocalTransformerEncoder(path, profile="harrier-v2", **base).model_id)
        self.assertEqual(len(ids), len(variants) + 2)

    def test_make_harrier_encoder_pins_native_profile(self) -> None:
        enc = make_harrier_encoder(self.harrier_snap(), device="cpu")
        self.assertEqual((enc.dim, enc._pooling, enc.profile), (HARRIER_NATIVE_DIM, "last_token", "harrier-v1"))
        self.assertEqual((enc._query_prefix, enc._doc_prefix), (HARRIER_DEFAULT_QUERY_PREFIX, ""))
        self.assertFalse(enc._trust_remote_code)
        self.assertFalse(enc._matryoshka)
        self.assertIn("microsoft--harrier-oss-v1-0.6b@", enc.model_id)
        self.assertIn(":d=1024:pool=last_token:harrier-v1:", enc.model_id)

    def test_make_harrier_encoder_rejects_non_native_dim(self) -> None:
        path = self.harrier_snap()
        for dim in (256, 512, 2048, True):
            with self.assertRaisesRegex(ValueError, "native dim=1024"):
                make_harrier_encoder(path, dim=dim)

    def test_make_harrier_encoder_fails_closed_on_metadata(self) -> None:
        cls_bools = {**LASTTOKEN_BOOLS, "pooling_mode_lasttoken": False, "pooling_mode_cls_token": True}
        bad = {
            "no_pooling": dict(pooling=None),
            "cls_pooling": dict(pooling=cls_bools),
            "undeclared_pooling": dict(pooling={"word_embedding_dimension": 1024}),
            "no_st_config": dict(prompts=None),
            "empty_query": dict(prompts={"web_search_query": "", "query": "never"}),
            "no_query": dict(prompts={"sts_query": "x"}),
            "doc_prompt": dict(prompts={**HARRIER_PROMPTS, "document": "passage: "}),
        }
        for i, (name, kw) in enumerate(bad.items()):
            with self.subTest(name), self.assertRaises(ValueError):
                make_harrier_encoder(self.harrier_snap(rev=f"rev{i:04d}", **kw))
        multi = {**LASTTOKEN_BOOLS, "pooling_mode_mean_tokens": True}
        with self.assertRaisesRegex(ValueError, "Multiple pooling modes"):
            make_harrier_encoder(self.harrier_snap(rev="multi", pooling=multi))

    def test_atlas_load_fails_closed_for_profile_encoders(self) -> None:
        good_id = "hf:org--m@abc:d=32:pool=last_token:test-v1:0123456789ab"
        enc = _ProfileHashEncoder(32, good_id)
        adir = self.root / "atl"
        atlas = Atlas(encoder=enc)
        atlas.maintain(add_or_edit_sources=[("a.txt", b"alpha beta gamma"), ("b.txt", b"delta epsilon")], rotate_epoch=True)
        atlas.save(adir)
        loaded = Atlas.load(adir, enc)  # positive control: exact id + dim loads
        self.assertEqual(loaded.snapshot.encoder_id, good_id)
        with self.assertRaisesRegex(ValueError, "encoder_id"):
            Atlas.load(adir, _ProfileHashEncoder(32, good_id.replace("0123456789ab", "ffffffffffff")))
        with self.assertRaisesRegex(ValueError, "dim"):
            Atlas.load(adir, _ProfileHashEncoder(64, good_id))
        # A profile-less encoder cannot attach to a versioned-profile snapshot (both sides fail closed).
        with self.assertRaisesRegex(ValueError, "encoder_id"):
            Atlas.load(adir, HashingEncoder(dim=64, seed=3))
        # Legacy (profile-less) snapshots now share the one centralized rule: exact id + dim.
        leg_dir = self.root / "atl_legacy"
        leg = Atlas(encoder=HashingEncoder(dim=32, seed=1))
        leg.maintain(add_or_edit_sources=[("a.txt", b"alpha beta")], rotate_epoch=True)
        leg.save(leg_dir)
        Atlas.load(leg_dir, HashingEncoder(dim=32, seed=1))
        with self.assertRaisesRegex(ValueError, "encoder_id"):
            Atlas.load(leg_dir, HashingEncoder(dim=64, seed=3))

    def _profile_atlas(self, name: str, enc: HashingEncoder) -> Path:
        adir = self.root / name
        atlas = Atlas(encoder=enc)
        atlas.maintain(add_or_edit_sources=[("a.txt", b"alpha beta gamma"), ("b.txt", b"delta epsilon")], rotate_epoch=True)
        atlas.save(adir)
        return adir

    def test_refresh_fails_closed_on_dim_mismatch(self) -> None:
        good_id = "hf:org--m@abc:d=32:pool=last_token:test-v1:0123456789ab"
        enc = _ProfileHashEncoder(32, good_id)
        reader = Atlas.load(self._profile_atlas("a32", enc), enc)
        wide = self._profile_atlas("a64", _ProfileHashEncoder(64, good_id))  # same id, other width
        head = reader.head()
        with self.assertRaisesRegex(ValueError, "dim=64 != attached encoder dim=32"):
            reader.refresh(wide)
        self.assertIs(reader.head(), head)

    def test_refresh_fails_closed_on_blank_encoder_id_for_profile(self) -> None:
        def blank(adir: Path) -> None:
            mpath = adir / "manifest.json"
            meta = json.loads(mpath.read_text(encoding="utf-8"))
            meta["encoder_id"] = ""
            mpath.write_text(json.dumps(meta), encoding="utf-8")

        enc = _ProfileHashEncoder(32, "hf:org--m@abc:d=32:pool=last_token:test-v1:0123456789ab")
        adir = self._profile_atlas("prof", enc)
        reader = Atlas.load(adir, enc)
        blank(adir)
        head = reader.head()
        with self.assertRaisesRegex(ValueError, "encoder_id"):
            reader.refresh(adir)
        self.assertIs(reader.head(), head)
        # Legacy (profile-less) readers still tolerate a blank on-disk encoder_id (read-only); the
        # rewritten manifest bytes are a new committed generation, so it is adopted, not refused.
        legacy = HashingEncoder(dim=32, seed=11)
        ldir = self._profile_atlas("legacy", legacy)
        lreader = Atlas.load(ldir, legacy)
        blank(ldir)
        self.assertTrue(lreader.refresh(ldir))
        self.assertEqual(lreader.snapshot.encoder_id, "")

    def test_profile_rejects_checkpoint_hidden_size_mismatch(self) -> None:
        path = self.snap("prof-model")

        def encode(enc: LocalTransformerEncoder) -> np.ndarray:
            with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=_FakeTok()), mock.patch(
                "transformers.AutoModel.from_pretrained", return_value=_FakeModel()
            ):
                return enc.encode_queries(["hello"])

        kw = dict(device="cpu", pooling="mean", matryoshka=False)
        enc = LocalTransformerEncoder(path, dim=4, profile="test-v1", **kw)  # fake checkpoint is 8-d
        for _ in range(2):  # stays fail-closed: no half-loaded model survives the first refusal
            with self.assertRaisesRegex(ValueError, "requires native hidden_size=4.*hidden_size=8"):
                encode(enc)
            self.assertIsNone(enc._model)
        self.assertEqual(encode(LocalTransformerEncoder(path, dim=8, profile="test-v1", **kw)).shape, (1, 8))
        legacy = LocalTransformerEncoder(path, dim=4, **kw)  # profile=None keeps the QR projection fallback
        self.assertEqual(encode(legacy).shape, (1, 4))
        self.assertEqual(legacy._proj.shape, (8, 4))


class HarrierEntrypointTests(_TmpCase):
    def test_cli_new_index_builds_harrier_at_native_dim(self) -> None:
        self.assertEqual(cli._ENCODERS["harrier"], "harrier")
        sentinel = object()
        with mock.patch.object(cli, "_make_encoder", return_value=sentinel) as make:
            self.assertIs(cli._encoder(self.root, "harrier"), sentinel)
        make.assert_called_once_with("harrier", dim=HARRIER_NATIVE_DIM, device="cpu")

    def test_cli_existing_index_uses_manifest_inference(self) -> None:
        (self.root / "manifest.json").write_text(json.dumps({"dim": HARRIER_NATIVE_DIM, "encoder_id": "h"}), encoding="utf-8")
        with mock.patch.object(cli, "_infer_encoder_from_manifest", return_value=SimpleNamespace(model_id="h")) as inf:
            cli._encoder(self.root, "harrier")
        # The already-parsed manifest is passed through: the restore never re-reads manifest.json.
        inf.assert_called_once_with(self.root, "harrier", device="cpu",
                                    meta={"dim": HARRIER_NATIVE_DIM, "encoder_id": "h"})

    def test_mcp_orient_accepts_harrier_choice(self) -> None:
        def parse_error(encoder: str) -> str:
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                mcp_orient.main(["--index", str(self.root), "--encoder", encoder, "--default-k", "0"])
            return err.getvalue()

        self.assertIn("--default-k must be", parse_error("harrier"))  # parsed past --encoder
        self.assertIn("invalid choice", parse_error("not-an-encoder"))


# --------------------------------------------------------------------------- close / reload


class _FakeBatch(dict):
    def to(self, _device):
        return self


class _FakeTok:
    padding_side = "right"
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, batch, **_kw):
        n, length = len(batch), 3
        return _FakeBatch(
            input_ids=torch.ones((n, length), dtype=torch.long),
            attention_mask=torch.ones((n, length), dtype=torch.long),
        )


class _FakeModel:
    config = SimpleNamespace(hidden_size=8)

    def to(self, _device):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask, **_kw):
        n, length = input_ids.shape
        hs = torch.arange(n * length * 8, dtype=torch.float32).reshape(n, length, 8) + 1.0
        return SimpleNamespace(last_hidden_state=hs)


class CloseReloadTests(_TmpCase):
    def test_close_is_idempotent_and_reload_is_lazy(self) -> None:
        enc = LocalTransformerEncoder(self.snap("plain"), dim=4, device="cpu", pooling="mean", matryoshka=True)
        enc.close()  # before load
        enc.close()
        tok_calls, model_calls = [], []

        def fake_tok(*a, **kw):
            tok_calls.append(a)
            return _FakeTok()

        def fake_model(*a, **kw):
            model_calls.append(a)
            return _FakeModel()

        with mock.patch("transformers.AutoTokenizer.from_pretrained", side_effect=fake_tok), mock.patch(
            "transformers.AutoModel.from_pretrained", side_effect=fake_model
        ):
            first = enc.encode_queries(["hello", "world"])
            self.assertEqual((len(tok_calls), len(model_calls)), (1, 1))
            self.assertEqual(first.shape, (2, 4))
            np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1.0, rtol=1e-5)
            enc.encode_queries(["again"])
            self.assertEqual((len(tok_calls), len(model_calls)), (1, 1))  # cached
            enc.close()
            enc.close()
            self.assertIsNone(enc._model)
            self.assertIsNone(enc._tok)
            self.assertIsNone(enc._proj)
            again = enc.encode_queries(["hello", "world"])
            self.assertEqual((len(tok_calls), len(model_calls)), (2, 2))  # lazy reload
            np.testing.assert_allclose(again, first, rtol=1e-6)
        enc.close()


class AuditRegressionTests(_TmpCase):
    def test_list_valued_pooling_mode_rejected_even_with_lasttoken_bool(self) -> None:
        s = self.snap(
            "bad_list_mode",
            pooling={"pooling_mode": ["mean", "lasttoken"], "pooling_mode_lasttoken": True},
        )
        with self.assertRaises(ValueError):
            _detect_pooling_from_config(s)
        s_null = self.snap(
            "bad_null_mode",
            pooling={"pooling_mode": None, "pooling_mode_lasttoken": True},
        )
        with self.assertRaises(ValueError):
            _detect_pooling_from_config(s_null)

    def test_atlas_load_rejects_legacy_encoder_on_versioned_snapshot(self) -> None:
        from atlas.embed import is_versioned_encoder_id

        snap_dir = self.snap(
            "harrier_like",
            pooling={"pooling_mode_lasttoken": True},
            st_config={"prompts": {"web_search_query": HARRIER_DEFAULT_QUERY_PREFIX}},
        )
        harrier = make_harrier_encoder(snap_dir, device="cpu")
        self.assertTrue(is_versioned_encoder_id(harrier.model_id))
        idx = self.root / "ver_idx"
        a = Atlas(encoder=HashingEncoder(dim=HARRIER_NATIVE_DIM))
        a.maintain(add_or_edit_sources=[("doc.txt", b"alpha beta gamma\n")], rotate_epoch=True)
        a.snapshot.encoder_id = harrier.model_id
        a.save(idx)
        with self.assertRaises(ValueError):
            Atlas.load(idx, HashingEncoder(dim=HARRIER_NATIVE_DIM))

    def test_cli_make_encoder_harrier_pins_cpu_when_device_none(self) -> None:
        from atlas.__main__ import _make_encoder

        snap_dir = self.snap(
            "harrier_cpu",
            pooling={"pooling_mode_lasttoken": True},
            st_config={"prompts": {"web_search_query": HARRIER_DEFAULT_QUERY_PREFIX}},
        )
        with mock.patch("atlas.__main__.discover_default_harrier_snapshot", return_value=snap_dir):
            enc = _make_encoder("harrier", dim=HARRIER_NATIVE_DIM, device=None)
        self.assertEqual(enc._device_arg, "cpu")

    def test_versioned_model_id_distinguishes_custom_checkpoint_contents(self) -> None:
        s1 = self.root / "a" / "custom"
        s2 = self.root / "b" / "custom"
        for s, cfg in ((s1, '{"hidden_size":1024,"v":1}'), (s2, '{"hidden_size":1024,"v":2}')):
            (s / "1_Pooling").mkdir(parents=True, exist_ok=True)
            (s / "1_Pooling" / "config.json").write_text('{"pooling_mode_lasttoken":true}', encoding="utf-8")
            (s / "config_sentence_transformers.json").write_text(
                json.dumps({"prompts": {"web_search_query": HARRIER_DEFAULT_QUERY_PREFIX}}), encoding="utf-8"
            )
            (s / "config.json").write_text(cfg, encoding="utf-8")
            (s / "model.safetensors").write_bytes(b"AAAA" if s is s1 else b"BBBB")
        e1 = make_harrier_encoder(s1, device="cpu")
        e2 = make_harrier_encoder(s2, device="cpu")
        self.assertNotEqual(e1.model_id, e2.model_id)
        # Same metadata and shard size, different weight bytes -> distinct model_id
        s3 = self.root / "c" / "custom"
        (s3 / "1_Pooling").mkdir(parents=True, exist_ok=True)
        (s3 / "1_Pooling" / "config.json").write_text('{"pooling_mode_lasttoken":true}', encoding="utf-8")
        (s3 / "config_sentence_transformers.json").write_text(
            json.dumps({"prompts": {"web_search_query": HARRIER_DEFAULT_QUERY_PREFIX}}), encoding="utf-8"
        )
        (s3 / "config.json").write_text('{"hidden_size":1024,"v":1}', encoding="utf-8")
        (s3 / "model.safetensors").write_bytes(b"CCCC")
        self.assertNotEqual(e1.model_id, make_harrier_encoder(s3, device="cpu").model_id)

    def test_cli_maintain_salient_harrier_fails_before_saving(self) -> None:
        from atlas import cli

        snap_dir = self.snap(
            "harrier_sal",
            pooling={"pooling_mode_lasttoken": True},
            st_config={"prompts": {"web_search_query": HARRIER_DEFAULT_QUERY_PREFIX}},
        )
        corpus = self.root / "corpus"
        corpus.mkdir()
        (corpus / "a.txt").write_text("hello world\n", encoding="utf-8")
        idx = self.root / "idx_sal"
        with mock.patch("atlas.__main__.discover_default_harrier_snapshot", return_value=snap_dir):
            with self.assertRaises(SystemExit):
                cli.main(["maintain", str(corpus), "--index", str(idx), "--encoder", "harrier", "--salient"])
        self.assertFalse((idx / "manifest.json").exists())


REPO_ROOT = Path(__file__).resolve().parents[2]
LAB_ONNX = REPO_ROOT / "data_local" / "_tracka_lab" / "bge_small_fp32.onnx"

# Runs in a fresh interpreter: torch/transformers are blocked on sys.meta_path BEFORE any import.
_TORCH_FREE_SCRIPT = r"""
import importlib.abc, json, sys

class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "transformers"):
            raise ImportError(f"blocked heavy import: {name}")
        return None

sys.meta_path.insert(0, _Block())
import numpy as np
import atlas, atlas.cli, atlas.mcp_orient
heavy_after_import = sorted(m for m in ("torch", "transformers", "onnxruntime") if m in sys.modules)
from atlas.embed import OnnxCpuEncoder, default_onnx_threads, qr_projection, _l2_normalize

onnx_path, tok_path, emb_path = sys.argv[1:4]
emb = np.load(emb_path)
vocab = json.loads(sys.argv[4])
texts = json.loads(sys.argv[5])
enc = OnnxCpuEncoder(onnx_path, tok_path, dim=4, native_dim=8, batch_size=2, threads=16)
batch = enc.encode(texts)
singles = np.stack([enc.encode([t])[0] for t in texts])
expected = _l2_normalize(emb[[vocab[t.split()[0]] for t in texts]] @ qr_projection(8, 4))
so = enc.session_options
print(json.dumps({
    "heavy_after_import": heavy_after_import,
    "heavy_after_encode": sorted(m for m in ("torch", "transformers") if m in sys.modules),
    "order_err": float(np.abs(batch - expected).max()),
    "single_err": float(np.abs(batch - singles).max()),
    "shape": list(batch.shape),
    "providers": enc._sess.get_providers(),
    "intra": so.intra_op_num_threads,
    "inter": so.inter_op_num_threads,
    "spin_intra": so.get_session_config_entry("session.intra_op.allow_spinning"),
    "spin_inter": so.get_session_config_entry("session.inter_op.allow_spinning"),
    "model_id": enc.model_id,
    "cap": default_onnx_threads(),
}))
"""


class OnnxCpuEncoderTests(_TmpCase):
    """Independent review P1: the ONNX CPU backend is torch-free, order-exact, CPU-only and thread-capped."""

    WORDS = ("[PAD]", "[UNK]", "alpha", "beta", "gamma", "delta", "epsilon", "zeta")

    def _tiny_model(self, *, seed: int = 3, name: str = "tiny.onnx") -> tuple[Path, Path, Path, dict[str, int]]:
        import importlib.util

        missing = [m for m in ("onnx", "onnxruntime", "tokenizers") if importlib.util.find_spec(m) is None]
        if missing:
            self.skipTest(f"optional ONNX test dependencies absent: {missing}")
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        from tokenizers import Tokenizer, models, pre_tokenizers

        vocab = {w: i for i, w in enumerate(self.WORDS)}
        emb = np.random.default_rng(seed).standard_normal((len(vocab), 8)).astype(np.float32)
        graph = helper.make_graph(
            [helper.make_node("Gather", ["emb", "input_ids"], ["last_hidden_state"], axis=0)], "tiny",
            [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "s"])],
            [helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, ["b", "s", 8])],
            initializer=[numpy_helper.from_array(emb, "emb")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8
        onnx_path, tok_path = self.root / name, self.root / "tokenizer.json"
        emb_path = self.root / f"{Path(name).stem}_emb.npy"
        onnx.save(model, str(onnx_path))
        tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.save(str(tok_path))
        np.save(emb_path, emb)
        return onnx_path, tok_path, emb_path, vocab

    def test_torch_free_multilength_batch_order_and_cpu_session(self) -> None:
        onnx_path, tok_path, emb_path, vocab = self._tiny_model()
        texts = ["alpha", "beta gamma delta epsilon zeta", "gamma beta", "delta", "epsilon alpha beta gamma", "zeta beta"]
        proc = subprocess.run(
            [sys.executable, "-B", "-c", _TORCH_FREE_SCRIPT, str(onnx_path), str(tok_path), str(emb_path),
             json.dumps(vocab), json.dumps(texts)],
            capture_output=True, text=True, encoding="utf-8", cwd=REPO_ROOT, timeout=120,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "CUDA_VISIBLE_DEVICES": ""},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(out["heavy_after_import"], [])  # import atlas / atlas.cli / atlas.mcp_orient stay light
        self.assertEqual(out["heavy_after_encode"], [])
        self.assertEqual(out["shape"], [len(texts), 4])
        self.assertLess(out["order_err"], 1e-5)  # length-sorted batches scattered back to input order
        self.assertLess(out["single_err"], 1e-5)
        self.assertEqual(out["providers"], ["CPUExecutionProvider"])
        # threads=16 requested: clamped to min(ONNX_MAX_THREADS, process-available CPUs).
        self.assertTrue(1 <= out["cap"] <= 8, out["cap"])
        self.assertEqual((out["intra"], out["inter"]), (out["cap"], 1))
        self.assertEqual((out["spin_intra"], out["spin_inter"]), ("0", "0"))
        self.assertTrue(out["model_id"].startswith("onnx:tiny:d=4:pool=cls:"))

    def test_bge_onnx_cosine_parity_with_local_transformer(self) -> None:
        from atlas.__main__ import _make_encoder
        from atlas.embed import discover_default_bge_snapshot, make_bge_onnx_encoder, validate_encoder_for_snapshot

        if not LAB_ONNX.is_file():
            self.skipTest(f"{LAB_ONNX} absent")
        self.assertIsNotNone(discover_default_bge_snapshot(), "BGE HF snapshot needed for the parity reference")
        ref = _make_encoder("bge", dim=256, device="cpu")
        onnx_enc = make_bge_onnx_encoder(LAB_ONNX, dim=256)
        texts = [
            "refund",
            "The payment gateway retries a failed refund three times before escalating.",
            "Quarterly ledger reconciliation " * 30,
            "vault rotation policy",
            "overflow ledger token " * 300,  # > 512 tokens: both backends must truncate identically
        ]
        try:
            for name, a, b in (
                ("docs", onnx_enc.encode_units(texts, max_subspans=1)[0], ref.encode_units(texts, max_subspans=1)[0]),
                ("queries", onnx_enc.encode_queries(texts), ref.encode_queries(texts)),
            ):
                cos = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
                self.assertGreaterEqual(float(cos.min()), 0.9999, f"{name}: {cos}")
        finally:
            onnx_enc.close()
            ref.close()
        # Numerically close is not identity: the ONNX encoder never serves a PyTorch `hf:` snapshot.
        for for_write in (False, True):
            with self.assertRaises(ValueError):
                validate_encoder_for_snapshot(ref.model_id, 256, onnx_enc, for_write=for_write)

    # ---- Independent review of Commit 3a: in-process batching, session, custody and TOCTOU ----

    def _encoder(self, onnx_path: Path, tok_path: Path, **kw):
        from atlas.embed import OnnxCpuEncoder

        kw = {"dim": 4, "native_dim": 8, "batch_size": 2, "threads": 16, "doc_prefix": "", "query_prefix": "", **kw}
        return OnnxCpuEncoder(onnx_path, tok_path, **kw)

    @staticmethod
    def _expected(emb: np.ndarray, vocab: dict[str, int], texts) -> np.ndarray:
        from atlas.embed import _l2_normalize, qr_projection

        return _l2_normalize(emb[[vocab[t.split()[0]] for t in texts]] @ qr_projection(8, 4))

    def _record_runs(self, enc) -> list[list[list[int]]]:
        """Per `_encode_raw` call: the non-pad token length of every row of every `sess.run` batch."""
        enc._ensure_loaded()
        calls: list[list[list[int]]] = []
        real_sess, real_raw, pad = enc._sess, enc._encode_raw, enc._pad_id

        class _Spy:
            def run(self, names, feed):
                ids = feed["input_ids"]
                calls[-1].append([int(n) for n in (ids != pad).sum(axis=1)])
                self.widths.append(int(ids.shape[1]))
                return real_sess.run(names, feed)

        spy = _Spy()
        spy.widths = []

        def marked(texts, prefix):
            calls.append([])
            return real_raw(texts, prefix)

        enc._sess, enc._encode_raw = spy, marked
        self._spy = spy
        return calls

    def _assert_longest_first(self, call: list[list[int]], true_lens: list[int]) -> None:
        flat = [n for batch in call for n in batch]
        self.assertEqual(flat, sorted(true_lens, reverse=True))  # unsorted input => sorting is required
        self.assertNotEqual(true_lens, flat)  # the fixture really is out of order

    def test_in_process_length_sorted_batches_restore_exact_order(self) -> None:
        onnx_path, tok_path, emb_path, vocab = self._tiny_model()
        emb = np.load(emb_path)
        enc = self._encoder(onnx_path, tok_path)
        texts = ["alpha", "beta gamma delta epsilon zeta", "gamma beta", "delta", "epsilon alpha beta gamma", "zeta beta"]
        true_lens = [len(t.split()) for t in texts]
        calls = self._record_runs(enc)
        for name, fn in (("encode", enc.encode), ("encode_queries", enc.encode_queries)):
            with self.subTest(path=name):
                calls.clear()
                out = fn(texts)
                (call,) = calls
                self._assert_longest_first(call, true_lens)
                for batch in call:
                    self.assertLessEqual(len(batch), 2)
                np.testing.assert_allclose(out, self._expected(emb, vocab, texts), atol=1e-5)
        # Each batch is padded only to its own longest row.
        self.assertTrue(all(w <= 5 for w in self._spy.widths))

        # encode_units: routing AND sub-span calls are each length-sorted and scattered back exactly.
        from atlas.chunk import subspan_texts

        long_a = " ".join(["alpha beta"] * 20)  # >= 160 chars: split into sub-spans
        long_b = " ".join(["gamma delta epsilon zeta"] * 12)
        unit_texts = ["delta", long_a, "beta gamma", long_b, "zeta"]
        calls.clear()
        routing, multivecs = enc.encode_units(unit_texts, max_subspans=4)
        routing_call, sub_call = calls
        self._assert_longest_first(routing_call, [len(t.split()) for t in unit_texts])
        np.testing.assert_allclose(routing, self._expected(emb, vocab, unit_texts), atol=1e-5)
        flat_subs = subspan_texts(long_a, max_subspans=4) + subspan_texts(long_b, max_subspans=4)
        self.assertGreater(len(flat_subs), 2)
        self.assertEqual(sorted((n for b in sub_call for n in b), reverse=True),
                         [n for b in sub_call for n in b])
        self.assertEqual(sorted(n for b in sub_call for n in b), sorted(len(t.split()) for t in flat_subs))
        k_a = len(subspan_texts(long_a, max_subspans=4))
        np.testing.assert_allclose(multivecs[1], self._expected(emb, vocab, flat_subs[:k_a]), atol=1e-5)
        np.testing.assert_allclose(multivecs[3], self._expected(emb, vocab, flat_subs[k_a:]), atol=1e-5)
        for i in (0, 2, 4):  # short units reuse their routing row
            np.testing.assert_allclose(multivecs[i], routing[i : i + 1], atol=0)

    def test_session_options_are_sequential_and_thread_capped(self) -> None:
        onnx_path, tok_path, _, _ = self._tiny_model()
        import onnxruntime as ort

        enc = self._encoder(onnx_path, tok_path)
        enc.encode(["alpha beta"])
        so = enc.session_options
        cap = default_onnx_threads()
        self.assertEqual(so.execution_mode, ort.ExecutionMode.ORT_SEQUENTIAL)
        self.assertEqual(so.intra_op_num_threads, cap)  # threads=16 requested
        self.assertTrue(1 <= so.intra_op_num_threads <= cap <= ONNX_MAX_THREADS)
        self.assertEqual(so.inter_op_num_threads, 1)
        self.assertEqual((so.get_session_config_entry("session.intra_op.allow_spinning"),
                          so.get_session_config_entry("session.inter_op.allow_spinning")), ("0", "0"))
        self.assertEqual(enc._sess.get_providers(), ["CPUExecutionProvider"])
        self.assertEqual(self._encoder(onnx_path, tok_path, threads=None)._threads, cap)  # None = the cap

    def test_thread_count_is_numerically_inert_and_never_in_model_id(self) -> None:
        onnx_path, tok_path, emb_path, vocab = self._tiny_model()
        cap = default_onnx_threads()
        texts = ["alpha", "beta gamma delta epsilon zeta", "gamma beta", "delta"]
        outs, ids = {}, set()
        for threads in sorted({1, min(4, cap), cap}):
            enc = self._encoder(onnx_path, tok_path, threads=threads)
            try:
                outs[threads] = enc.encode(texts)
                self.assertEqual(enc.session_options.intra_op_num_threads, threads)
                self.assertTrue(enc.supports_singleton_reuse())
                ids.add(enc.model_id)
            finally:
                enc.close()
        self.assertEqual(len(ids), 1)  # runtime-only: thread count never enters model_id
        for threads, out in outs.items():
            np.testing.assert_allclose(out, outs[1], atol=1e-5, err_msg=f"threads={threads}")


    def test_session_runs_exactly_the_hashed_bytes(self) -> None:
        import hashlib
        import onnxruntime as ort

        onnx_path, tok_path, _, _ = self._tiny_model()
        enc = self._encoder(onnx_path, tok_path)
        bound = enc.model_id
        with mock.patch.object(ort, "InferenceSession", wraps=ort.InferenceSession) as sess_ctor:
            enc.encode(["alpha"])
        (model_arg,) = sess_ctor.call_args.args
        self.assertIsInstance(model_arg, bytes)  # never a path that could be re-opened after hashing
        self.assertEqual(hashlib.sha256(model_arg).hexdigest(), hashlib.sha256(onnx_path.read_bytes()).hexdigest())
        self.assertEqual(enc._onnx_sha256, hashlib.sha256(model_arg).hexdigest())
        self.assertEqual(enc.model_id, bound)

    def test_toctou_artifact_swap_after_id_bound_fails_closed(self) -> None:
        onnx_path, tok_path, _, _ = self._tiny_model()
        pristine = {p: p.read_bytes() for p in (onnx_path, tok_path)}
        other_onnx, _, _, _ = self._tiny_model(seed=11, name="other.onnx")
        for target, swapped in ((onnx_path, other_onnx.read_bytes()), (tok_path, pristine[tok_path] + b"\n")):
            with self.subTest(target=target.name):
                for p, b in pristine.items():
                    p.write_bytes(b)
                enc = self._encoder(onnx_path, tok_path)
                bound = enc.model_id  # id bound to the pristine digests
                target.write_bytes(swapped)
                with self.assertRaisesRegex(ValueError, "changed on disk after encoder id was bound"):
                    enc.encode(["alpha"])
                self.assertEqual(enc.model_id, bound)
                self.assertIsNone(enc._sess)
        # Load-first pins too: the id stays the one of the bytes actually executed, and a reload
        # after close() over a changed file fails closed.
        for p, b in pristine.items():
            p.write_bytes(b)
        ref_id = self._encoder(onnx_path, tok_path).model_id
        enc = self._encoder(onnx_path, tok_path)
        enc.encode(["alpha"])
        onnx_path.write_bytes(other_onnx.read_bytes())
        self.assertEqual(enc.model_id, ref_id)
        self.assertNotEqual(self._encoder(onnx_path, tok_path).model_id, ref_id)
        enc.close()
        with self.assertRaisesRegex(ValueError, "changed on disk"):
            enc.encode(["alpha"])

    def test_onnx_model_fails_closed_on_hf_and_swapped_export_manifests(self) -> None:
        from atlas.__main__ import _infer_encoder_from_manifest, _onnx_encoder
        from atlas.embed import make_bge_onnx_encoder, validate_encoder_for_snapshot

        fp32, _, _, _ = self._tiny_model(name="bge_fp32.onnx")
        int8, _, _, _ = self._tiny_model(seed=11, name="bge_int8.onnx")  # stand-in for a re-quantized export
        fp32_id = make_bge_onnx_encoder(fp32, dim=4).model_id
        int8_id = make_bge_onnx_encoder(int8, dim=4).model_id
        self.assertNotEqual(fp32_id, int8_id)
        self.assertEqual(_onnx_encoder(fp32, 4, fp32_id).model_id, fp32_id)  # exact own id: served
        hf_ids = ("hf:BAAI--bge-small-en-v1.5:d=4:pool=cls", "hf:BAAI--bge-small-en-v1.5:d=256:pool=cls", "")
        for bad in (*hf_ids, int8_id):
            with self.subTest(manifest_id=bad), self.assertRaises(SystemExit):
                _onnx_encoder(fp32, 4, bad)
            with self.subTest(manifest_id=bad, via="manifest"), self.assertRaises(SystemExit):
                _infer_encoder_from_manifest(self.root, None, meta={"dim": 4, "encoder_id": bad}, onnx_model=fp32)
        idx = self.root / "idx"
        idx.mkdir()
        for bad in (hf_ids[0], int8_id):
            (idx / "manifest.json").write_text(json.dumps({"dim": 4, "encoder_id": bad}), encoding="utf-8")
            with self.subTest(cli_manifest=bad), self.assertRaises(SystemExit):
                cli._encoder(idx, "auto", fp32)
        enc = make_bge_onnx_encoder(fp32, dim=4)
        self.assertFalse(hasattr(enc, "legacy_compatible_ids"))
        for sid in (hf_ids[0], int8_id):
            for for_write in (False, True):
                with self.assertRaises(ValueError):
                    validate_encoder_for_snapshot(sid, 4, enc, for_write=for_write)

    def test_real_fp32_and_int8_exports_never_alias(self) -> None:
        from atlas.__main__ import _onnx_encoder
        from atlas.embed import discover_default_bge_snapshot, make_bge_onnx_encoder

        int8 = LAB_ONNX.with_name("bge_small_int8.onnx")
        if not (LAB_ONNX.is_file() and int8.is_file()) or discover_default_bge_snapshot() is None:
            self.skipTest("lab FP32/INT8 BGE exports or the BGE tokenizer absent")
        fp32_id = make_bge_onnx_encoder(LAB_ONNX, dim=256).model_id
        self.assertNotEqual(fp32_id, make_bge_onnx_encoder(int8, dim=256).model_id)
        with self.assertRaises(SystemExit):
            _onnx_encoder(int8, 256, fp32_id)


class AvailableCpuCountTests(_TmpCase):
    """The ONNX thread cap reads the real process limits: Windows affinity, POSIX affinity, cgroup quotas."""

    @staticmethod
    def _kernel32(proc_mask: int, ok: int = 1):
        def get_mask(handle, proc_ref, sys_ref):
            proc_ref._obj.value, sys_ref._obj.value = proc_mask, 0xFFFF
            return ok

        return SimpleNamespace(GetCurrentProcess=lambda: -1, GetProcessAffinityMask=get_mask)

    @contextlib.contextmanager
    def _host(self, *, windows: bool = False, linux: bool = False, n: int = 16):
        """A 16-CPU host whose OS-specific probes are switched explicitly (no real limits leak in)."""
        with contextlib.ExitStack() as st:
            st.enter_context(mock.patch.object(embed_mod, "_IS_WINDOWS", windows))
            st.enter_context(mock.patch.object(embed_mod, "_IS_LINUX", linux))
            st.enter_context(mock.patch.object(os, "process_cpu_count", create=True, return_value=n))
            st.enter_context(mock.patch.object(os, "cpu_count", return_value=n))
            st.enter_context(mock.patch.object(os, "sched_getaffinity", create=True, return_value=set(range(n))))
            yield

    def test_windows_affinity_mask_caps_threads(self) -> None:
        self.assertEqual(embed_mod._windows_affinity_count(self._kernel32(0b101)), 2)
        self.assertIsNone(embed_mod._windows_affinity_count(self._kernel32(0)))  # multi-group: unknown
        self.assertIsNone(embed_mod._windows_affinity_count(self._kernel32(0b101, ok=0)))  # call failed
        if os.name == "nt":  # the real pointer-sized call agrees with the OS
            self.assertTrue(1 <= embed_mod._windows_affinity_count() <= (os.cpu_count() or 1))
        with self._host(windows=True), mock.patch.object(embed_mod, "_load_kernel32",
                                                          return_value=self._kernel32(0b101)):
            self.assertEqual(embed_mod._available_cpu_count(), 2)
            self.assertEqual(default_onnx_threads(), 2)
            onnx_path, tok_path = self.root / "m.onnx", self.root / "tokenizer.json"
            onnx_path.write_bytes(b"x")
            tok_path.write_bytes(b"{}")
            for threads in (None, 16, 2):
                enc = OnnxCpuEncoder(onnx_path, tok_path, dim=4, native_dim=8, threads=threads)
                self.assertEqual(enc._threads, 2, threads)
            self.assertEqual(OnnxCpuEncoder(onnx_path, tok_path, dim=4, native_dim=8, threads=1)._threads, 1)
            self.assertEqual(make_bge_onnx_encoder(onnx_path, tokenizer_path=tok_path, threads=16)._threads, 2)
        with self._host():
            self.assertEqual(default_onnx_threads(), ONNX_MAX_THREADS)  # 16 CPUs, ceiling 8

    def test_posix_sched_getaffinity_caps_threads(self) -> None:
        with self._host(), mock.patch.object(os, "sched_getaffinity", create=True, return_value={0, 2}):
            self.assertEqual(embed_mod._sched_affinity_count(), 2)
            self.assertEqual(embed_mod._available_cpu_count(), 2)
        with self._host(), mock.patch.object(os, "sched_getaffinity", create=True, side_effect=OSError):
            self.assertIsNone(embed_mod._sched_affinity_count())
            self.assertEqual(embed_mod._available_cpu_count(), 16)

    def test_process_cpu_count_oserror_falls_back_to_cpu_count(self) -> None:
        onnx_path, tok_path = self.root / "m.onnx", self.root / "tokenizer.json"
        onnx_path.write_bytes(b"x")
        tok_path.write_bytes(b"{}")
        # process_cpu_count() -> sched_getaffinity(0) raising must never abort encoder construction.
        with self._host(), mock.patch.object(os, "process_cpu_count", create=True, side_effect=OSError), \
                mock.patch.object(os, "sched_getaffinity", create=True, side_effect=OSError), \
                mock.patch.object(os, "cpu_count", return_value=6):
            self.assertEqual(embed_mod._available_cpu_count(), 6)
            self.assertEqual(default_onnx_threads(), 6)
            self.assertEqual(OnnxCpuEncoder(onnx_path, tok_path, dim=4, native_dim=8)._threads, 6)
            with mock.patch.object(os, "cpu_count", return_value=None):
                self.assertEqual(embed_mod._available_cpu_count(), 1)  # nothing known: never below 1

    def _cgroup(self, proc: str, files: dict[str, str], name: str = "host",
                mounts: list[tuple[str, str, str]] | None = None) -> tuple[Path, Path, Path]:
        """A synthetic `/proc/self/cgroup` + `/sys/fs/cgroup` tree under the temp dir, plus a
        `/proc/self/mountinfo` listing `mounts` as `(fstype, mount root, super options)` all mounted at
        the tree root (`mounts=None`: no mountinfo file, the conventional-layout fallback)."""
        root = self.root / name / "sys_fs_cgroup"
        for rel, text in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8")
        (self.root / name / "proc_cgroup").write_text(proc, encoding="utf-8")
        mountinfo = self.root / name / "mountinfo"
        if mounts is not None:
            point = root.as_posix().replace(" ", "\\040")
            mountinfo.write_text("".join(
                f"{30 + i} 1 0:{30 + i} {mroot} {point} rw,nosuid shared:{i} - {fs} {fs} rw,{opts}\n"
                for i, (fs, mroot, opts) in enumerate(mounts)
            ), encoding="utf-8")
        return self.root / name / "proc_cgroup", root, mountinfo

    def test_linux_cgroup_v2_quota_walks_the_process_path(self) -> None:
        q = embed_mod._cgroup_cpu_quota
        proc, root, mi = self._cgroup("0::/kubepods/pod1/ctr\n", {
            "cpu.max": "max 100000\n", "kubepods/cpu.max": "max 100000\n",
            "kubepods/pod1/cpu.max": "250000 100000\n", "kubepods/pod1/ctr/cpu.max": "max 100000\n",
        })
        self.assertEqual(q(proc, root, mi), 2)  # the ancestor quota binds, never only the root file
        (root / "kubepods/pod1/ctr/cpu.max").write_text("150000 100000\n", encoding="utf-8")
        self.assertEqual(q(proc, root, mi), 1)  # floor(1.5) -> 1
        (root / "kubepods/pod1/ctr/cpu.max").write_text("50000 100000\n", encoding="utf-8")
        self.assertEqual(q(proc, root, mi), 1)  # sub-CPU quotas floor at 1
        for name in ("kubepods/pod1/ctr/cpu.max", "kubepods/pod1/cpu.max"):
            (root / name).write_text("max 100000\n", encoding="utf-8")
        self.assertIsNone(q(proc, root, mi))  # unbounded everywhere
        (root / "kubepods/cpu.max").write_text("garbage\n", encoding="utf-8")
        self.assertIsNone(q(proc, root, mi))  # parse errors ignored
        self.assertIsNone(q(self.root / "missing", root, mi))
        (root / "kubepods/cpu.max").write_text("max 100000\n", encoding="utf-8")
        (root / "kubepods/pod1/cpu.max").write_text("250000 100000\n", encoding="utf-8")
        with self._host(linux=True), mock.patch.object(embed_mod, "_PROC_SELF_CGROUP", proc), \
                mock.patch.object(embed_mod, "_CGROUP_ROOT", root), \
                mock.patch.object(embed_mod, "_PROC_SELF_MOUNTINFO", mi):
            self.assertEqual(embed_mod._available_cpu_count(), 2)
            self.assertEqual(default_onnx_threads(), 2)

    def test_linux_cgroup_v1_quota_walks_the_process_path(self) -> None:
        q = embed_mod._cgroup_cpu_quota
        proc, root, mi = self._cgroup("12:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n", {
            "cpu,cpuacct/cpu.cfs_quota_us": "-1\n", "cpu,cpuacct/cpu.cfs_period_us": "100000\n",
            "cpu,cpuacct/docker/cpu.cfs_quota_us": "-1\n", "cpu,cpuacct/docker/cpu.cfs_period_us": "100000\n",
            "cpu,cpuacct/docker/abc/cpu.cfs_quota_us": "250000\n",
            "cpu,cpuacct/docker/abc/cpu.cfs_period_us": "100000\n",
        })
        self.assertEqual(q(proc, root, mi), 2)
        (root / "cpu,cpuacct/docker/abc/cpu.cfs_quota_us").write_text("150000\n", encoding="utf-8")
        self.assertEqual(q(proc, root, mi), 1)
        (root / "cpu,cpuacct/docker/abc/cpu.cfs_quota_us").write_text("-1\n", encoding="utf-8")
        self.assertIsNone(q(proc, root, mi))  # -1 = unbounded
        # Namespaced container view: the cgroup path is absent under the mount, the mount root binds.
        proc2, root2, mi2 = self._cgroup("3:cpu:/docker/xyz\n", {"cpu/cpu.cfs_quota_us": "300000\n",
                                                                 "cpu/cpu.cfs_period_us": "100000\n"}, name="ns")
        self.assertEqual(q(proc2, root2, mi2), 3)

    def test_linux_cgroup_subtree_mounts_resolve_through_mountinfo(self) -> None:
        q = embed_mod._cgroup_cpu_quota
        # v2: the pod subtree is mounted at the cgroup root; the quota sits on the nested container.
        proc, root, mi = self._cgroup("0::/kubepods/pod1/ctr\n", {
            "cpu.max": "max 100000\n", "ctr/cpu.max": "300000 100000\n",
        }, name="v2sub", mounts=[("cgroup2", "/kubepods/pod1", "nsdelegate")])
        self.assertEqual(q(proc, root, mi), 3)  # mapped relative to the mount root: <mount>/ctr/cpu.max
        self.assertIsNone(q(proc, root, self.root / "v2sub" / "absent"))  # fallback layout misses the subtree
        # Only listed cgroup mounts count: a cgroup2 mount elsewhere never reads this tree.
        mi.write_text(f"30 1 0:30 / {(self.root / 'nowhere').as_posix()} rw - cgroup2 cgroup2 rw\n"
                      f"31 1 0:31 / {root.as_posix()} rw - tmpfs tmpfs rw\n", encoding="utf-8")
        self.assertIsNone(q(proc, root, mi))
        # v1: the cpu,cpuacct hierarchy is mounted from the /docker subtree straight at the tree root.
        proc, root, mi = self._cgroup("12:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n", {
            "cpu.cfs_quota_us": "-1\n", "cpu.cfs_period_us": "100000\n",
            "abc/cpu.cfs_quota_us": "250000\n", "abc/cpu.cfs_period_us": "100000\n",
        }, name="v1sub", mounts=[("cgroup", "/docker", "cpu,cpuacct"), ("cgroup", "/", "memory")])
        self.assertEqual(q(proc, root, mi), 2)
        self.assertIsNone(q(proc, root, self.root / "v1sub" / "absent"))
        with self._host(linux=True), mock.patch.object(embed_mod, "_PROC_SELF_CGROUP", proc), \
                mock.patch.object(embed_mod, "_CGROUP_ROOT", self.root / "elsewhere"), \
                mock.patch.object(embed_mod, "_PROC_SELF_MOUNTINFO", mi):
            self.assertEqual(embed_mod._available_cpu_count(), 2)  # the default path reads mountinfo too

    def test_linux_cgroup_unrelated_prefix_mount_never_leaks_its_quota(self) -> None:
        q = embed_mod._cgroup_cpu_quota
        for fs, proc_line, opts, qfile, fmt in (
            ("cgroup2", "0::/pod10/ctr\n", "nsdelegate", ("cpu.max",), lambda n: (f"{n * 100000} 100000\n",)),
            ("cgroup", "4:cpu,cpuacct:/pod10/ctr\n", "cpu,cpuacct", ("cpu.cfs_quota_us", "cpu.cfs_period_us"),
             lambda n: (f"{n * 100000}\n", "100000\n")),
        ):
            for other_root, ctr in (("/pod10", "ctr"), ("/", "pod10/ctr")):
                with self.subTest(fs=fs, other_root=other_root):
                    case = self.root / f"collide_{fs}_{other_root.strip('/') or 'root'}"
                    pod1, other = case / "pod1_mnt", case / "other_mnt"
                    for d, rel, n in ((pod1, "", 1), (other, ctr, 4)):  # /pod1: 1 CPU; /pod10/ctr: 4 CPUs
                        (d / rel).mkdir(parents=True, exist_ok=True)
                        for name, text in zip(qfile, fmt(n)):
                            (d / rel / name).write_text(text, encoding="utf-8")
                    proc = case / "proc_cgroup"
                    proc.write_text(proc_line, encoding="utf-8")
                    mi = case / "mountinfo"
                    p1, p2 = (d.as_posix().replace(" ", "\\040") for d in (pod1, other))
                    pod1_line = f"30 1 0:30 /pod1 {p1} rw - {fs} {fs} rw,{opts}\n"
                    other_line = f"31 1 0:31 {other_root} {p2} rw - {fs} {fs} rw,{opts}\n"
                    mi.write_text(pod1_line + other_line, encoding="utf-8")
                    self.assertEqual(q(proc, case / "elsewhere", mi), 4)  # never /pod1's 1-CPU quota
                    mi.write_text(pod1_line, encoding="utf-8")
                    self.assertIsNone(q(proc, case / "elsewhere", mi))  # only the unrelated mount: no quota

    def test_linux_cgroup_non_utf8_bytes_never_discard_the_mount_table(self) -> None:
        q = embed_mod._cgroup_cpu_quota
        proc, root, mi = self._cgroup("0::/ctr\n", {"ctr/cpu.max": "200000 100000\n"}, name="badbytes",
                                      mounts=[("cgroup2", "/", "nsdelegate")])
        good = mi.read_bytes()
        # An unrelated mount whose mount point holds a raw 0xff byte, before and after the cgroup2 entry.
        bad = b"40 1 8:1 / /mnt/disk\xff rw,relatime shared:9 - ext4 /dev/sda1 rw\n"
        mi.write_bytes(bad + good + bad)
        self.assertEqual(q(proc, self.root / "elsewhere", mi), 2)  # mountinfo still resolves, no fallback
        # A non-UTF-8 byte in an unrelated /proc/self/cgroup line never discards the cpu hierarchy either.
        proc.write_bytes(b"12:memory:/odd\xffname\n0::/ctr\n")
        self.assertEqual(q(proc, self.root / "elsewhere", mi), 2)

    def test_linux_cgroup_path_keeps_trailing_whitespace(self) -> None:
        # An in-memory filesystem: Windows cannot hold a directory name ending in a space.
        files = {
            "/proc/self/cgroup": "0::/kubepods/ctr \r\n",
            "/proc/self/mountinfo": "30 1 0:30 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
            "/sys/fs/cgroup/kubepods/ctr /cpu.max": "200000 100000\n",
            "/sys/fs/cgroup/kubepods/ctr/cpu.max": "500000 100000\n",
        }

        def read_text(path: Path, encoding: str | None = None, errors: str | None = None) -> str:
            try:
                return files[path.as_posix()]
            except KeyError:
                raise FileNotFoundError(path) from None

        with mock.patch.object(Path, "read_text", autospec=True, side_effect=read_text):
            self.assertEqual(embed_mod._cgroup_cpu_quota(Path("/proc/self/cgroup"), Path("/sys/fs/cgroup"),
                                                         Path("/proc/self/mountinfo")), 2)
            files["/sys/fs/cgroup/kubepods/ctr /cpu.max"] = "max 100000\n"
            self.assertIsNone(embed_mod._cgroup_cpu_quota(Path("/proc/self/cgroup"), Path("/sys/fs/cgroup"),
                                                          Path("/proc/self/mountinfo")))  # never "ctr"'s quota


class OnnxOutputShapeTests(_TmpCase):
    """A6: an ONNX output whose shape does not match the batch fails closed (never broadcasts)."""

    def _enc(self, make_out):
        from atlas.embed import OnnxCpuEncoder

        (self.root / "m.onnx").write_bytes(b"onnx")
        (self.root / "tokenizer.json").write_text("{}", encoding="utf-8")
        enc = OnnxCpuEncoder(self.root / "m.onnx", self.root / "tokenizer.json", dim=8, native_dim=8)
        row = SimpleNamespace(ids=[2, 3], attention_mask=[1, 1], type_ids=[0, 0])
        enc._tok = SimpleNamespace(encode_batch=lambda xs: [row for _ in xs])
        enc._sess = SimpleNamespace(run=lambda names, feed: [make_out(int(feed["input_ids"].shape[0]))])
        enc._inputs, enc._out_name = frozenset({"input_ids", "attention_mask"}), "out"
        return enc

    def test_mismatched_output_shapes_raise_instead_of_broadcasting(self) -> None:
        ones = lambda *shape: np.ones(shape, dtype=np.float32)  # noqa: E731
        bad = {
            "one_row_for_three": lambda b: ones(1, 8),
            "one_row_3d": lambda b: ones(1, 2, 8),
            "extra_row": lambda b: ones(b + 1, 8),
            "wrong_width": lambda b: ones(b, 4),
            "empty_sequence_3d": lambda b: ones(b, 0, 8),
            "rank_1": lambda b: ones(8),
            "rank_4": lambda b: ones(b, 2, 1, 8),
        }
        for name, make_out in bad.items():
            with self.subTest(output=name), self.assertRaisesRegex(ValueError, "ONNX output"):
                self._enc(make_out).encode(["a", "b", "c"])
        for name, make_out in (("pooled", lambda b: ones(b, 8)), ("last_hidden_state", lambda b: ones(b, 2, 8))):
            with self.subTest(output=name):
                self.assertEqual(self._enc(make_out).encode(["a", "b", "c"]).shape, (3, 8))


class CliCpuPinTests(_TmpCase):
    """Every CLI encoder resolution (build / maintain / orient) pins device="cpu"."""

    class _Stop(Exception):
        pass

    def _calls(self, target: str, argv: list[str]) -> list:
        from atlas import __main__ as atlas_main

        with mock.patch.object(atlas_main, target, side_effect=self._Stop) as m, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(self._Stop):
                atlas_main.main(argv)
        return m.call_args_list

    def test_build_maintain_orient_default_to_cpu(self) -> None:
        corpus = self.root / "corpus"
        corpus.mkdir()
        (corpus / "a.txt").write_text("alpha ledger", encoding="utf-8")
        idx = self.root / "idx"
        for argv in (["build", str(corpus), "--out", str(self.root / "b1"), "--encoder", "bge"],
                     ["build", str(corpus), "--out", str(self.root / "b2"), "--encoder", "auto"]):
            with self.subTest(argv=argv):
                (call,) = self._calls("_make_encoder", argv)
                self.assertEqual(call.kwargs.get("device"), "cpu")
        atlas = Atlas(encoder=HashingEncoder(dim=32, seed=1))
        atlas.maintain(add_or_edit_sources=[("a.txt", b"alpha ledger")], rotate_epoch=True)
        atlas.save(idx)
        for argv in (["build", str(corpus), "--out", str(idx), "--encoder", "auto"],
                     ["maintain", str(idx), "--withdraw", "a.txt"],
                     ["orient", str(idx), "alpha"]):
            with self.subTest(argv=argv):
                (call,) = self._calls("_infer_encoder_from_manifest", argv)
                self.assertEqual(call.kwargs.get("device"), "cpu")
        # ... and the manifest resolution forwards that pin to the transformer factory.
        from atlas import __main__ as atlas_main

        with mock.patch.object(atlas_main, "_make_encoder", side_effect=self._Stop) as make:
            with self.assertRaises(self._Stop):
                atlas_main._infer_encoder_from_manifest(
                    idx, "bge", device="cpu", meta={"dim": 256, "encoder_id": "hf:BAAI--bge-small:d=256:pool=cls"},
                )
        self.assertEqual(make.call_args.kwargs.get("device"), "cpu")


class BgeNativeDimDefaultTests(_TmpCase):
    """Commit 3b: new BGE builds (PyTorch and ONNX) default to the native 384-d; existing indexes inherit."""

    _Stop = CliCpuPinTests._Stop
    _calls = CliCpuPinTests._calls
    WORDS = OnnxCpuEncoderTests.WORDS
    _tiny_model = OnnxCpuEncoderTests._tiny_model

    def test_onnx_factory_defaults_to_native_384_and_validates_dim(self) -> None:
        from atlas.embed import BGE_NATIVE_DIM, make_bge_onnx_encoder, validate_bge_dim

        onnx_path, tok_path, _emb, _vocab = self._tiny_model()
        enc = make_bge_onnx_encoder(onnx_path, tokenizer_path=tok_path)
        self.assertEqual((enc.dim, BGE_NATIVE_DIM), (384, 384))
        self.assertIsNone(enc._proj)  # native width: no projection
        self.assertEqual(make_bge_onnx_encoder(onnx_path, tokenizer_path=tok_path, dim=1).dim, 1)
        for bad in (0, 385, -1, True, 2.5, "384"):
            with self.subTest(dim=bad):
                with self.assertRaises(ValueError):
                    make_bge_onnx_encoder(onnx_path, tokenizer_path=tok_path, dim=bad)
                with self.assertRaises(ValueError):
                    validate_bge_dim(bad)

    def test_torch_bge_rejects_out_of_range_dim(self) -> None:
        from atlas.__main__ import _make_encoder

        for bad in (0, 385):
            with self.assertRaises(SystemExit):
                _make_encoder("bge", dim=bad, device="cpu")

    def test_build_resolves_dim_after_the_encoder(self) -> None:
        from atlas.__main__ import default_build_dim

        self.assertEqual([default_build_dim(n) for n in ("bge", "onnx", "hash", "nomic", "qwen", "harrier")],
                         [384, 384, 256, 256, 256, 256])
        corpus = self.root / "corpus"
        corpus.mkdir()
        (corpus / "a.txt").write_text("alpha ledger", encoding="utf-8")
        new = lambda name: str(self.root / name)  # noqa: E731
        for argv, want in (
            (["build", str(corpus), "--out", new("n1"), "--encoder", "bge"], 384),
            (["build", str(corpus), "--out", new("n2"), "--encoder", "bge", "--dim", "128"], 128),
            (["build", str(corpus), "--out", new("n3"), "--encoder", "nomic"], 256),
            (["build", str(corpus), "--out", new("n4")], 256),  # default hash encoder
        ):
            with self.subTest(argv=argv):
                (call,) = self._calls("_make_encoder", argv)
                self.assertEqual(call.kwargs.get("dim"), want)
        (call,) = self._calls("make_bge_onnx_encoder",
                              ["build", str(corpus), "--out", new("n5"), "--onnx-model", str(self.root / "m.onnx")])
        self.assertEqual(call.kwargs.get("dim"), 384)
        # An existing 256-d index inherits its manifest dim on an in-place rebuild; a conflicting --dim fails closed.
        idx = self.root / "idx"
        atlas = Atlas(encoder=HashingEncoder(dim=256, seed=1))
        atlas.maintain(add_or_edit_sources=[("a.txt", b"alpha ledger")], rotate_epoch=True)
        atlas.save(idx)
        (call,) = self._calls("_make_encoder", ["build", str(corpus), "--out", str(idx), "--encoder", "bge"])
        self.assertEqual(call.kwargs.get("dim"), 256)
        (call,) = self._calls("make_bge_onnx_encoder",
                              ["build", str(corpus), "--out", str(idx), "--onnx-model", str(self.root / "m.onnx")])
        self.assertEqual(call.kwargs.get("dim"), 256)
        with self.assertRaisesRegex(SystemExit, "conflicts with the existing index"):
            self._calls("_make_encoder",
                        ["build", str(corpus), "--out", str(idx), "--encoder", "bge", "--dim", "384"])

    def test_lab_onnx_native_384_int8_build_and_orient(self) -> None:
        from atlas.embed import make_bge_onnx_encoder
        from atlas.snapshot import AtlasSnapshot

        if not LAB_ONNX.is_file():
            self.skipTest(f"lab ONNX export absent: {LAB_ONNX}")
        enc = make_bge_onnx_encoder(LAB_ONNX)
        self.assertEqual(enc.dim, 384)
        self.assertIn(":d=384:", enc.model_id)
        docs = [("refund.md", b"Refunds are issued to the original card within five business days."),
                ("quota.md", b"API quota resets at midnight UTC and is enforced per project."),
                ("vault.md", b"Secrets are stored in the vault and rotated every thirty days.")]
        atlas = Atlas(AtlasSnapshot.build_from_sources(docs, enc, dense_storage="int8"), enc)
        state = atlas.head().payload
        self.assertEqual((state.dense_storage, state.z_q8.shape), ("int8", (3, 384)))
        res = atlas.orient("when do refunds reach my card", k=1)
        self.assertEqual([p.source_id for p in res.pointers], ["refund.md"])

    def test_dogfood_cli_new_index_defaults(self) -> None:
        for target, kwargs in (("_make_encoder", {}), ("_onnx_encoder", {"onnx_model": self.root / "m.onnx"})):
            with self.subTest(target=target), mock.patch.object(cli, target, side_effect=self._Stop) as m:
                with self.assertRaises(self._Stop):
                    cli._encoder(self.root / "fresh", "bge", **kwargs)
                args = m.call_args
                self.assertEqual(args.kwargs.get("dim", args.args[1] if len(args.args) > 1 else None), 384)
        with mock.patch.object(cli, "_make_encoder", side_effect=self._Stop) as m:
            with self.assertRaises(self._Stop):
                cli._encoder(self.root / "fresh", "hashing")
            self.assertEqual(m.call_args.kwargs.get("dim"), 256)
        with mock.patch.object(cli, "_make_encoder", side_effect=self._Stop) as m:
            with self.assertRaises(self._Stop):
                cli._encoder(self.root / "fresh", "bge", dim=64)
            self.assertEqual(m.call_args.kwargs.get("dim"), 64)
        # An existing index is restored from its manifest (dim 256 here), never the new-build default.
        idx = self.root / "idx"
        atlas = Atlas(encoder=HashingEncoder(dim=256, seed=1))
        atlas.maintain(add_or_edit_sources=[("a.txt", b"alpha ledger")], rotate_epoch=True)
        atlas.save(idx)
        self.assertEqual(cli._encoder(idx, "auto").dim, 256)


# --------------------------------------------------------------------------- encoder-reuse fingerprint
_BGE_CFG = {"model_type": "bert", "hidden_size": 384, "num_hidden_layers": 12, "num_attention_heads": 12}


class _Fake384Model(_FakeModel):
    config = SimpleNamespace(**_BGE_CFG)
    weight_dtype = torch.float32

    def parameters(self):
        return iter([torch.zeros(2, dtype=self.weight_dtype)])

    def buffers(self):
        return iter([torch.zeros(2, dtype=torch.long)])  # non-floating buffers are not precision-bearing

    def __call__(self, input_ids, attention_mask, **_kw):
        n, length = input_ids.shape
        return SimpleNamespace(last_hidden_state=torch.ones((n, length, 384), dtype=torch.float32))


class EncoderReuseFingerprintTests(_TmpCase):
    def bge_snap(self, name: str = "models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b4") -> Path:
        path = self.snap(name)
        (path / "config.json").write_text(json.dumps(_BGE_CFG), encoding="utf-8")
        (path / "tokenizer.json").write_text("{}", encoding="utf-8")
        (path / "model.safetensors").write_bytes(b"weights-v1")
        return path

    def bge(self, path: Path, **kw) -> LocalTransformerEncoder:
        base = dict(dim=384, doc_prefix="", query_prefix="q: ", trust_remote_code=False, matryoshka=False,
                    device="cpu", pooling="cls")
        return LocalTransformerEncoder(path, **{**base, **kw})

    @contextlib.contextmanager
    def fake_loaders(self):
        with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=_FakeTok()), mock.patch(
            "transformers.AutoModel.from_pretrained", side_effect=lambda *a, **k: _Fake384Model()
        ):
            yield

    def test_hashing_fingerprint_is_stable_and_binds_the_recipe(self) -> None:
        a = _encoder_fingerprint(HashingEncoder(dim=64))
        self.assertIsInstance(a, str)
        self.assertEqual(a, _encoder_fingerprint(HashingEncoder(dim=64)))
        self.assertNotEqual(a, _encoder_fingerprint(HashingEncoder(dim=64, seed=7)))
        self.assertNotEqual(a, _encoder_fingerprint(HashingEncoder(dim=32)))

        class Sub(HashingEncoder):
            pass

        self.assertIsNone(_encoder_fingerprint(Sub(dim=64)))  # exact built-in classes only

    def test_cpu_transformer_fingerprint_reads_disk_without_loading_the_model(self) -> None:
        path = self.bge_snap()
        enc = self.bge(path)
        fp = _encoder_fingerprint(enc)
        self.assertIsInstance(fp, str)
        self.assertIsNone(enc._model)  # never loads weights
        self.assertEqual(enc.model_id, self.bge(path).model_id)  # existing model ids are unchanged
        self.assertEqual(fp, _encoder_fingerprint(self.bge(path)))
        (path / "model.safetensors").write_bytes(b"weights-v2")
        self.assertEqual(_encoder_fingerprint(enc), fp)  # bound until close()
        changed = _encoder_fingerprint(self.bge(path))
        self.assertNotEqual(changed, fp)  # same legacy model id, different checkpoint bytes
        self.assertEqual(self.bge(path).model_id, enc.model_id)
        for kw in ({"max_length": 256}, {"dim": 128}):
            self.assertNotIn(_encoder_fingerprint(self.bge(path, **kw)), (None, changed), kw)

    def test_unsupported_transformer_configurations_fall_back(self) -> None:
        path = self.bge_snap()
        for kw in ({"device": None}, {"device": "cuda"}, {"pooling": "mean"}, {"doc_prefix": "passage: "},
                   {"matryoshka": True}, {"trust_remote_code": True}):
            self.assertIsNone(_encoder_fingerprint(self.bge(path, **kw)), kw)
        other = self.bge_snap("models--org--wide-embed/snapshots/abc")
        (other / "config.json").write_text(json.dumps({**_BGE_CFG, "hidden_size": 768}), encoding="utf-8")
        self.assertIsNone(_encoder_fingerprint(self.bge(other, dim=384)))  # not the supported recipe
        (path / "model.safetensors").unlink()
        self.assertIsNone(_encoder_fingerprint(self.bge(path)))  # no checkpoint weights to bind
        from atlas import embed as embed_mod

        (path / "model.safetensors").write_bytes(b"weights-v1")
        unreadable = self.bge(path)
        with mock.patch.object(embed_mod, "_checkpoint_digests", side_effect=OSError("locked")):
            self.assertIsNone(_encoder_fingerprint(unreadable))  # unreadable checkpoint: no reuse, no error
        self.assertIsNone(unreadable._reuse_digests)

    def test_no_stale_fingerprint_after_a_checkpoint_swap(self) -> None:
        path = self.bge_snap()
        enc = self.bge(path)
        with self.fake_loaders():
            fp_a = _encoder_fingerprint(enc)
            enc.encode_queries(["warm"])  # loads A: the bound digests verify on both sides of the load
            self.assertEqual(_encoder_fingerprint(enc), fp_a)
            enc.close()  # releases the weights AND the binding
            self.assertIsNone(enc._reuse_digests)
            (path / "model.safetensors").write_bytes(b"weights-B")
            (path / "tokenizer.json").write_text('{"v": 2}', encoding="utf-8")
            fp_b = _encoder_fingerprint(enc)
            self.assertNotEqual(fp_b, fp_a)  # the same instance re-fingerprints the swapped checkpoint
            enc.encode_queries(["reload"])
            self.assertEqual(_encoder_fingerprint(enc), fp_b)
            # Swap between binding and the lazy load: the load fails closed instead of mixing A keys with B vectors.
            fresh = self.bge(path)
            _encoder_fingerprint(fresh)
            (path / "model.safetensors").write_bytes(b"weights-C")
            with self.assertRaisesRegex(ValueError, "changed after the reuse fingerprint was bound"):
                fresh.encode_queries(["x"])
            # Weights loaded before any binding: the loaded recipe cannot be established, so no reuse.
            unbound = self.bge(path)
            unbound.encode_queries(["x"])
            self.assertIsNone(_encoder_fingerprint(unbound))
            unbound.close()
            self.assertIsInstance(_encoder_fingerprint(unbound), str)
            # Initialization is transactional: a failure after the weights load (here, the post-load digest
            # read) attaches nothing and drops the binding, so a retry re-fingerprints and verifies again.
            from atlas import embed as embed_mod

            real_digests = embed_mod._checkpoint_digests
            flaky = self.bge(path)
            fp_flaky = _encoder_fingerprint(flaky)
            reads = []

            def fail_post_load_read(p):
                reads.append(p)
                if len(reads) == 2:  # 1st = pre-load verification, 2nd = post-load verification
                    raise OSError("injected digest read failure")
                return real_digests(p)

            with mock.patch.object(embed_mod, "_checkpoint_digests", side_effect=fail_post_load_read):
                with self.assertRaisesRegex(OSError, "injected digest read failure"):
                    flaky.encode_queries(["x"])
            self.assertEqual(len(reads), 2)
            self.assertEqual((flaky._model, flaky._tok, flaky._proj, flaky._reuse_digests), (None, None, None, None))
            (path / "model.safetensors").write_bytes(b"weights-D")  # replacement checkpoint
            fp_d = _encoder_fingerprint(flaky)
            self.assertNotIn(fp_d, (None, fp_flaky))
            self.assertEqual(fp_d, _encoder_fingerprint(self.bge(path)))  # bound to D, the files on disk
            self.assertEqual(flaky.encode_queries(["retry"]).shape, (1, 384))
            self.assertIsNotNone(flaky._model)
            self.assertEqual(_encoder_fingerprint(flaky), fp_d)
            # A swap during the weight load itself is caught after it and publishes nothing either.
            racing = self.bge(path)
            fp_racing = _encoder_fingerprint(racing)

            def load_then_swap(*_a, **_k):
                (path / "model.safetensors").write_bytes(b"weights-E")
                return _Fake384Model()

            with mock.patch("transformers.AutoModel.from_pretrained", side_effect=load_then_swap):
                with self.assertRaisesRegex(ValueError, "changed while loading"):
                    racing.encode_queries(["x"])
            self.assertEqual((racing._model, racing._tok, racing._reuse_digests), (None, None, None))
            self.assertNotEqual(_encoder_fingerprint(racing), fp_racing)
            racing.encode_queries(["retry"])
            self.assertIsNotNone(racing._model)

    def test_left_padding_tokenizers_never_reuse(self) -> None:
        # CLS pooling reads position 0, which is the CLS token only under right padding.
        path = self.bge_snap()
        cfg = path / "tokenizer_config.json"
        cfg.write_text(json.dumps({"padding_side": "right"}), encoding="utf-8")
        self.assertIsInstance(_encoder_fingerprint(self.bge(path)), str)
        for text in (json.dumps({"padding_side": "left"}), "{not json", "[]"):
            cfg.write_text(text, encoding="utf-8")
            self.assertIsNone(_encoder_fingerprint(self.bge(path)), text)
        cfg.unlink()  # no tokenizer config: the library default (right) applies
        enc = self.bge(path)
        self.assertIsInstance(_encoder_fingerprint(enc), str)
        left = _FakeTok()
        left.padding_side = "left"
        with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=left), mock.patch(
            "transformers.AutoModel.from_pretrained", side_effect=lambda *a, **k: _Fake384Model()
        ):
            # The loaded tokenizer is verified too: a bound encoder refuses to load a left-padding one...
            with self.assertRaisesRegex(ValueError, "assumes right padding"):
                enc.encode_queries(["x"])
            self.assertEqual((enc._model, enc._tok, enc._reuse_digests), (None, None, None))
            # ...while an encoder that never issued a fingerprint loads as before, and offers no reuse.
            self.assertEqual(enc.encode_queries(["x"]).shape, (1, 384))
            self.assertIsNone(_encoder_fingerprint(enc))

    def _matmul_precision_restored(self) -> None:
        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())

    def test_ambient_cpu_bf16_autocast_disables_reuse_fail_closed(self) -> None:
        path = self.bge_snap()
        clean = _encoder_fingerprint(self.bge(path))
        self.assertIsInstance(clean, str)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertIsNone(_encoder_fingerprint(self.bge(path)))  # no reuse key under ambient autocast
        enc = self.bge(path)
        self.assertEqual(_encoder_fingerprint(enc), clean)  # bound under strict FP32
        with self.fake_loaders():
            with torch.autocast("cpu", dtype=torch.bfloat16):
                with self.assertRaisesRegex(ValueError, "reduced-precision"):
                    enc.encode_queries(["x"])  # a bound encoder refuses to load under autocast
            self.assertEqual((enc._model, enc._tok, enc._reuse_digests), (None, None, None))
            self.assertEqual(_encoder_fingerprint(enc), clean)  # autocast gone: rebinds, then loads verified
            self.assertEqual(enc.encode_queries(["x"]).shape, (1, 384))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                self.assertIsNone(_encoder_fingerprint(enc))  # loaded and bound, but the ambient state is not FP32
            self.assertEqual(_encoder_fingerprint(enc), clean)

    def test_reduced_matmul_precision_and_onednn_fpmath_disable_reuse_fail_closed(self) -> None:
        self._matmul_precision_restored()
        path = self.bge_snap()
        clean = _encoder_fingerprint(self.bge(path))
        torch.set_float32_matmul_precision("medium")
        self.assertIsNone(_encoder_fingerprint(self.bge(path)))
        torch.set_float32_matmul_precision("highest")
        enc = self.bge(path)
        self.assertEqual(_encoder_fingerprint(enc), clean)  # bound while strict...
        torch.set_float32_matmul_precision("medium")  # ...then the precision drops before the lazy load
        with self.fake_loaders(), self.assertRaisesRegex(ValueError, "reduced-precision"):
            enc.encode_queries(["x"])
        self.assertEqual((enc._model, enc._reuse_digests), (None, None))
        torch.set_float32_matmul_precision("highest")
        self.assertEqual(_encoder_fingerprint(self.bge(path)), clean)
        for key in ("ONEDNN_DEFAULT_FPMATH_MODE", "DNNL_DEFAULT_FPMATH_MODE"):
            for value, ok in (("BF16", False), ("tf32", False), ("any", False), ("strict", True), (" ", True)):
                with self.subTest(env=key, value=value), mock.patch.dict(os.environ, {key: value}):
                    self.assertEqual(_encoder_fingerprint(self.bge(path)) == clean, ok)

    def test_reduced_precision_checkpoints_never_reuse(self) -> None:
        path = self.bge_snap()
        clean = _encoder_fingerprint(self.bge(path))
        for key in ("torch_dtype", "dtype"):
            for value, ok in (("float32", True), ("bfloat16", False), ("float16", False)):
                with self.subTest(key=key, value=value):
                    (path / "config.json").write_text(json.dumps({**_BGE_CFG, key: value}), encoding="utf-8")
                    self.assertEqual(_encoder_fingerprint(self.bge(path)) is not None, ok)
        (path / "config.json").write_text(json.dumps(_BGE_CFG), encoding="utf-8")
        self.assertEqual(_encoder_fingerprint(self.bge(path)), clean)

        # A bound load verifies the loaded weights and model config too, not only the JSON on disk.
        class Bf16Model(_Fake384Model):
            weight_dtype = torch.bfloat16

        class OtherConfig(_Fake384Model):
            config = SimpleNamespace(**{**_BGE_CFG, "num_hidden_layers": 6})

        for model_cls, msg in ((Bf16Model, "reduced-precision"), (OtherConfig, "supported reuse recipe")):
            with self.subTest(model=model_cls.__name__):
                enc = self.bge(path)
                self.assertEqual(_encoder_fingerprint(enc), clean)
                with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=_FakeTok()), mock.patch(
                    "transformers.AutoModel.from_pretrained", side_effect=lambda *a, _m=model_cls, **k: _m()
                ):
                    with self.assertRaisesRegex(ValueError, msg):
                        enc.encode_queries(["x"])
                self.assertEqual((enc._model, enc._tok, enc._reuse_digests), (None, None, None))

    def test_checkpoint_swap_during_recipe_reads_binds_nothing(self) -> None:
        from atlas import embed as embed_mod

        path = self.bge_snap()
        real_read = embed_mod._read_json_dict

        def swap_then_read(p):
            (path / "model.safetensors").write_bytes(b"weights-swapped-between-reads")
            return real_read(p)

        enc = self.bge(path)
        with mock.patch.object(embed_mod, "_read_json_dict", side_effect=swap_then_read):
            self.assertIsNone(_encoder_fingerprint(enc))  # digests before != digests after the config reads
        self.assertIsNone(enc._reuse_digests)
        self.assertIsInstance(_encoder_fingerprint(enc), str)  # stable files bind normally

    def test_mid_encode_precision_flip_persists_no_reuse_keys_and_never_mixes_cached_rows(self) -> None:
        from atlas import snapshot as snap_mod

        self._matmul_precision_restored()
        path = self.bge_snap()

        class Flipping(_Fake384Model):
            def __call__(self, input_ids, attention_mask, **kw):
                torch.set_float32_matmul_precision("medium")  # an ambient precision flip while a batch encodes
                return super().__call__(input_ids, attention_mask, **kw)

        @contextlib.contextmanager
        def loaders(model_cls):
            with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=_FakeTok()), mock.patch(
                "transformers.AutoModel.from_pretrained", side_effect=lambda *a, **k: model_cls()
            ):
                yield

        def counted(enc):
            calls, orig = [], enc.encode_units

            def encode_units(texts, **kw):
                calls.append(len(texts))
                return orig(texts, **kw)

            enc.encode_units = encode_units  # instance attribute: type(enc), hence reuse eligibility, is kept
            return enc, calls

        paras = [(f"paragraph {i} " + "routing ledger vault quota " * 20).strip() for i in range(4)]
        srcs = [("doc.txt", "\n\n".join(paras).encode())]
        edited = [("doc.txt", "\n\n".join(paras + ["a brand new closing paragraph " * 15]).encode())]
        with loaders(_Fake384Model):
            snap = snap_mod.AtlasSnapshot.build_from_sources(srcs, self.bge(path))
            twin = snap_mod.AtlasSnapshot.build_from_sources(srcs, self.bge(path))
        self.assertIsNotNone(snap._reuse_keys)  # control: a clean build persists keys
        with loaders(Flipping):
            with self.assertRaisesRegex(ValueError, "reduced-precision|precision drift"):
                snap_mod.AtlasSnapshot.build_from_sources(srcs, self.bge(path))
        torch.set_float32_matmul_precision("highest")
        n_new = len([u for sid, data in edited for u in snap_mod._sanitized_units(
            snap_mod.chunk_bytes(sid, data), data, snap.tokenizer_version)])
        enc, clean_calls = counted(self.bge(path))
        with loaders(_Fake384Model):
            twin.maintain(add_or_edit_sources=edited, encoder=enc)
        self.assertEqual(len(clean_calls), 1)
        self.assertLess(clean_calls[0], n_new)  # control: a clean maintain reuses cached rows
        self.assertIsNotNone(twin._reuse_keys)
        before_ver, before_active = snap.data_version, snap._n_active
        before_x = snap._X.copy()
        before_keys = snap._reuse_keys.copy()
        enc, flip_calls = counted(self.bge(path))
        with loaders(Flipping):
            with self.assertRaisesRegex(ValueError, "reduced-precision|precision drift"):
                snap.maintain(add_or_edit_sources=edited, encoder=enc)
        # Aborted fail-closed before touching live state: prior snapshot, vectors, and reuse keys stay intact.
        self.assertEqual((snap.data_version, snap._n_active), (before_ver, before_active))
        np.testing.assert_array_equal(snap._X, before_x)
        np.testing.assert_array_equal(snap._reuse_keys, before_keys)


class OnnxReuseFingerprintTests(_TmpCase):
    """The exact ONNX CPU class reuses only at batch size 1 (`singleton_bs1`) under its pinned artifact
    digests and a passed singleton determinism check (fail-closed otherwise)."""

    WORDS = OnnxCpuEncoderTests.WORDS
    _tiny_model = OnnxCpuEncoderTests._tiny_model

    def _encoder(self, onnx_path: Path, tok_path: Path, **kw):
        return OnnxCpuEncoderTests._encoder(self, onnx_path, tok_path, **{"batch_size": 1, **kw})

    def _graph_model(self, kind: str) -> tuple[Path, Path]:
        """Sum-pooled 8-wide export over the tiny vocabulary (`[PAD]` row zero), varied by `kind`:
        `if_b_gt_2`: independent-review counterexample, `If(B > 2)` adds a bias row (exact at B <= 2, moved at B >= 3);
        `mean_pad`: mean pooling with a nonzero `[PAD]` row (padding inside a batch moves a vector);
        `random`: unseeded RandomNormalLike noise on the output (non-deterministic even alone);
        `zero`: an all-zero embedding (degenerate vectors)."""
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        _, tok_path, _, vocab = self._tiny_model()
        emb = np.random.default_rng(5).standard_normal((len(vocab), 8)).astype(np.float32)
        if kind == "zero":
            emb[:] = 0.0
        elif kind != "mean_pad":
            emb[vocab["[PAD]"]] = 0.0
        init = [numpy_helper.from_array(emb, "emb")]
        if kind != "mean_pad":  # ReduceSum-17 takes axes as an input (ReduceMean-17 as an attribute)
            init.append(numpy_helper.from_array(np.array([1], np.int64), "axes"))
        pool = (helper.make_node("ReduceMean", ["h"], ["pooled"], axes=[1], keepdims=0) if kind == "mean_pad"
                else helper.make_node("ReduceSum", ["h", "axes"], ["pooled"], keepdims=0))
        nodes = [helper.make_node("Gather", ["emb", "input_ids"], ["h"], axis=0), pool]
        if kind == "if_b_gt_2":
            init += [numpy_helper.from_array(np.array(0, np.int64), "zero_idx"),
                     numpy_helper.from_array(np.array(2, np.int64), "two"),
                     numpy_helper.from_array(np.full(8, 0.447, np.float32), "bump")]
            branch = lambda name, node: helper.make_graph(  # noqa: E731
                [node], name, [], [helper.make_tensor_value_info("out", TensorProto.FLOAT, ["b", 8])])
            nodes += [
                helper.make_node("Shape", ["input_ids"], ["shp"]),
                helper.make_node("Gather", ["shp", "zero_idx"], ["bsz"], axis=0),
                helper.make_node("Greater", ["bsz", "two"], ["cond"]),
                helper.make_node("If", ["cond"], ["out"],
                                 then_branch=branch("then", helper.make_node("Add", ["pooled", "bump"], ["out"])),
                                 else_branch=branch("else", helper.make_node("Identity", ["pooled"], ["out"]))),
            ]
        elif kind == "random":
            nodes += [helper.make_node("RandomNormalLike", ["pooled"], ["noise"], scale=0.5),
                      helper.make_node("Add", ["pooled", "noise"], ["out"])]
        else:
            nodes.append(helper.make_node("Identity", ["pooled"], ["out"]))
        graph = helper.make_graph(
            nodes, kind, [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "s"])],
            [helper.make_tensor_value_info("out", TensorProto.FLOAT, ["b", 8])], initializer=init,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8
        path = self.root / f"{kind}.onnx"
        onnx.save(model, str(path))
        return path, tok_path

    def test_fingerprint_binds_artifacts_and_survives_close_reload(self) -> None:
        onnx_path, tok_path, _, _ = self._tiny_model()
        fp0 = _encoder_fingerprint(self._encoder(onnx_path, tok_path))  # unloaded: loads, pins and checks
        self.assertIsInstance(fp0, str)
        self.assertEqual(_encoder_fingerprint(self._encoder(onnx_path, tok_path)), fp0)
        self.assertNotEqual(_encoder_fingerprint(self._encoder(onnx_path, tok_path, dim=3)), fp0)
        self.assertNotEqual(_encoder_fingerprint(self._encoder(onnx_path, tok_path, doc_prefix="d: ")), fp0)
        enc = self._encoder(onnx_path, tok_path)
        enc.encode(["alpha"])  # load before fingerprint: the load pins the same digests
        self.assertEqual(_encoder_fingerprint(enc), fp0)
        pins = (enc.model_id, enc._onnx_sha256, enc._tok_sha256)
        enc.close()
        self.assertIsNone(enc._sess)
        self.assertEqual((enc.model_id, enc._onnx_sha256, enc._tok_sha256), pins)  # identity survives close()
        self.assertEqual(_encoder_fingerprint(enc), fp0)
        enc.encode(["beta"])  # reload verifies the bound bytes
        self.assertEqual(_encoder_fingerprint(enc), fp0)

    def test_artifact_replacement_fails_closed(self) -> None:
        onnx_path, tok_path, _, _ = self._tiny_model()
        pristine = {p: p.read_bytes() for p in (onnx_path, tok_path)}
        other_onnx, _, _, _ = self._tiny_model(seed=11, name="other.onnx")
        fp0 = _encoder_fingerprint(self._encoder(onnx_path, tok_path))
        for target, swapped in ((onnx_path, other_onnx.read_bytes()), (tok_path, pristine[tok_path] + b"\n")):
            with self.subTest(target=target.name):
                for p, b in pristine.items():
                    p.write_bytes(b)
                enc = self._encoder(onnx_path, tok_path)
                enc.encode(["alpha"])
                target.write_bytes(swapped)
                self.assertEqual(_encoder_fingerprint(enc), fp0)  # pinned identity, never the new bytes
                enc.close()
                with self.assertRaisesRegex(ValueError, "changed on disk"):
                    enc.encode(["alpha"])
                self.assertNotEqual(_encoder_fingerprint(self._encoder(onnx_path, tok_path)), fp0)

    def test_missing_metadata_unreadable_corrupt_or_tampered_pins_and_subclasses_return_none(self) -> None:
        from atlas.embed import OnnxCpuEncoder

        onnx_path, tok_path, _, _ = self._tiny_model()
        for missing in ("onnxruntime", "tokenizers"):
            with self.subTest(missing=missing), mock.patch(
                "atlas.embed._dist_version", side_effect=lambda n, m=missing: "" if n == m else "1.0"
            ):
                self.assertIsNone(_encoder_fingerprint(self._encoder(onnx_path, tok_path)))
        enc = self._encoder(onnx_path, tok_path)
        enc.encode(["alpha"])  # loaded and checked: only the digest-shape check can reject now
        self.assertIsInstance(_encoder_fingerprint(enc), str)
        enc._onnx_sha256 = "NOT-A-DIGEST"
        self.assertIsNone(_encoder_fingerprint(enc))
        copy = self.root / "copy.onnx"
        copy.write_bytes(onnx_path.read_bytes())
        gone = self._encoder(copy, tok_path)
        copy.unlink()  # never hashed: model_id raises OSError
        self.assertIsNone(_encoder_fingerprint(gone))
        # Corrupt artifacts: the ORT / tokenizer load error is translated, never an uncaught InvalidProtobuf.
        bad_onnx, bad_tok = self.root / "corrupt.onnx", self.root / "corrupt_tok.json"
        bad_onnx.write_bytes(b"\x08\x07 definitely not a protobuf model")
        bad_tok.write_bytes(b"{not json")
        for o, t in ((bad_onnx, tok_path), (onnx_path, bad_tok)):
            with self.subTest(corrupt=(o.name, t.name)):
                broken = self._encoder(o, t)
                self.assertIsNone(_encoder_fingerprint(broken))
                with self.assertRaisesRegex(ValueError, "failed to load"):
                    broken.supports_singleton_reuse()

        class Sub(OnnxCpuEncoder):
            pass

        self.assertIsNone(_encoder_fingerprint(Sub(onnx_path, tok_path, dim=4, native_dim=8, batch_size=1)))

    def test_batch_size_above_one_never_fingerprints_and_never_loads(self) -> None:
        from atlas.embed import _onnx_fingerprint_fields

        if_path, tok_path = self._graph_model("if_b_gt_2")
        tiny_path, _, _, _ = self._tiny_model()
        for path in (tiny_path, if_path):
            for bs in (2, 16, 32):
                with self.subTest(model=path.name, bs=bs):
                    enc = self._encoder(path, tok_path, batch_size=bs)
                    self.assertIsNone(_encoder_fingerprint(enc))
                    # The gate is first: nothing hashed, loaded or checked.
                    self.assertEqual((enc._sess, enc._model_id_cache, enc._singleton_deterministic), (None, None, None))
            enc = self._encoder(path, tok_path)
            self.assertEqual(_onnx_fingerprint_fields(enc)["reuse_mode"], "singleton_bs1")

    def test_if_batch_gt_two_counterexample_reuses_only_at_batch_size_one(self) -> None:
        """Independent review P1 #1a: a finite B=1/B=2 probe would pass this graph; only `batch_size == 1` is safe."""
        path, tok_path = self._graph_model("if_b_gt_2")
        texts = ["alpha", "beta gamma", "delta epsilon zeta", "gamma"]
        enc = self._encoder(path, tok_path)
        self.assertTrue(enc.supports_singleton_reuse())
        fp1 = _encoder_fingerprint(enc)
        self.assertIsInstance(fp1, str)
        ref = enc.encode(texts)
        outs = {}
        for bs in (2, 3, 16, 32):
            enc.set_batch_size(bs)
            self.assertIsNone(_encoder_fingerprint(enc))
            outs[bs] = enc.encode(texts)
        self.assertEqual(float(np.abs(outs[2] - ref).max()), 0.0)  # premise: B <= 2 is exact ...
        for bs in (3, 16, 32):  # ... and B >= 3 is not
            self.assertGreater(float(np.abs(outs[bs] - ref).max()), 1e-3, bs)
        enc.set_batch_size(1)
        self.assertEqual(_encoder_fingerprint(enc), fp1)
        np.testing.assert_array_equal(enc.encode(texts), ref)

    def test_singleton_check_caches_across_close_and_rejects_nondeterministic_or_degenerate(self) -> None:
        from atlas.embed import OnnxCpuEncoder

        dep_path, tok_path = self._graph_model("mean_pad")  # batch-dependent, yet exact alone
        dep = self._encoder(dep_path, tok_path)
        self.assertTrue(dep.supports_singleton_reuse())
        fp1 = _encoder_fingerprint(dep)
        self.assertIsInstance(fp1, str)
        with mock.patch.object(OnnxCpuEncoder, "_probe_singleton_locked", side_effect=AssertionError("re-probed")):
            dep.close()
            dep.encode(["alpha"])  # the reload re-verifies the pinned bytes; the cached check survives close()
        self.assertEqual(_encoder_fingerprint(dep), fp1)
        rnd_path, _ = self._graph_model("random")
        rnd = self._encoder(rnd_path, tok_path)
        a, b = rnd.encode(["alpha"]), rnd.encode(["alpha"])
        self.assertGreater(float(np.abs(a - b).max()), 1e-3)  # premise: really non-deterministic
        self.assertFalse(rnd.supports_singleton_reuse())
        self.assertIsNone(_encoder_fingerprint(rnd))
        zero_path, _ = self._graph_model("zero")
        zero = self._encoder(zero_path, tok_path)
        self.assertFalse(zero.supports_singleton_reuse())
        self.assertIsNone(_encoder_fingerprint(zero))
        enc = self._encoder(dep_path, tok_path)
        enc._ensure_loaded()
        tiny_vocab = SimpleNamespace(get_vocab=lambda: {"[PAD]": 0, "alpha": 2})
        self.assertFalse(enc._probe_singleton_locked(enc._sess, tiny_vocab, enc._inputs, enc._out_name, 0))
        with mock.patch.object(OnnxCpuEncoder, "_run_batch_raw", side_effect=RuntimeError("ort failure")):
            self.assertFalse(enc._probe_singleton_locked(enc._sess, enc._tok, enc._inputs, enc._out_name, 0))

    def test_set_batch_size_validates_bumps_generation_and_is_numerically_inert(self) -> None:
        onnx_path, tok_path, _, _ = self._tiny_model()
        enc = self._encoder(onnx_path, tok_path)
        fp = _encoder_fingerprint(enc)
        self.assertIsInstance(fp, str)
        for bad in (0, -1, 33, True, 1.5, "4", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                enc.set_batch_size(bad)
        self.assertEqual((enc._batch_size, enc._batch_gen), (1, 0))
        for want_gen, bs in enumerate((1, 16, 1), start=1):  # every call bumps, even an unchanged value
            enc.set_batch_size(bs)
            self.assertEqual((enc._batch_size, enc._batch_gen), (bs, want_gen))
        self.assertEqual(_encoder_fingerprint(enc), fp)  # the generation is never part of the identity
        words = self.WORDS[2:]
        rng = np.random.default_rng(0)
        texts = [" ".join(rng.choice(words, size=int(rng.integers(1, 40)))) for _ in range(70)]
        outs = {}
        for bs in (1, 16, 32):
            enc.set_batch_size(bs)
            self.assertEqual(_encoder_fingerprint(enc), fp if bs == 1 else None)
            outs[bs] = (enc.encode(texts), enc.encode_units(texts, max_subspans=4))
            perm = rng.permutation(len(texts))[:23]  # a different batch composition
            np.testing.assert_allclose(enc.encode([texts[i] for i in perm]), outs[bs][0][perm], atol=1e-4)
        ref, (ref_r, ref_mv) = outs[1][0], outs[1][1]
        for bs in (16, 32):  # this CLS export is batch-invariant, though only batch size 1 may reuse
            routing, (units_r, units_mv) = outs[bs][0], outs[bs][1]
            for a, b in ((routing, ref), (units_r, ref_r), (np.vstack(units_mv), np.vstack(ref_mv))):
                self.assertLessEqual(float(np.abs(a - b).max()), 1e-4)
                cos = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
                self.assertGreaterEqual(float(cos.min()), 0.9999)

    def test_encoder_tx_state_brackets_the_runtime_generation(self) -> None:
        from atlas.embed import _encoder_tx_state

        hashing = HashingEncoder(dim=16)
        self.assertEqual(_encoder_tx_state(hashing), (_encoder_fingerprint(hashing), None))
        onnx_path, tok_path, _, _ = self._tiny_model()
        enc = self._encoder(onnx_path, tok_path)
        fp = _encoder_fingerprint(enc)
        self.assertEqual(_encoder_tx_state(enc), (fp, 0))
        before = _encoder_tx_state(enc)
        enc.set_batch_size(16)
        enc.set_batch_size(1)  # ABA: same batch size and fingerprint, new generation
        self.assertEqual(_encoder_fingerprint(enc), fp)
        self.assertEqual(_encoder_tx_state(enc), (fp, 2))
        self.assertNotEqual(_encoder_tx_state(enc), before)

        def racing(e):  # the generation moves while the fingerprint is being computed
            e.set_batch_size(1)
            return _encoder_fingerprint(e)

        with self.assertRaisesRegex(ValueError, "batch_size changed concurrently"):  # never a silent (None, None)
            _encoder_tx_state(enc, racing)
        self.assertEqual(_encoder_tx_state(enc, lambda e: "injected"), ("injected", 3))  # caller's fingerprint fn

    def test_singleton_probe_requires_distinct_encoded_ids(self) -> None:
        """Independent review P1 #1a: "Alpha" and "alpha" are distinct vocabulary strings, yet a lowercasing normalizer
        encodes both as `[2]`; two identical probes certify nothing, so reuse stays off."""
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

        self._tiny_model()  # skips when the optional ONNX dependencies are absent
        vocab = {"[PAD]": 0, "[UNK]": 1, "alpha": 2, "Alpha": 3}
        emb = np.random.default_rng(7).standard_normal((len(vocab), 8)).astype(np.float32)
        graph = helper.make_graph(
            [helper.make_node("Gather", ["emb", "input_ids"], ["last_hidden_state"], axis=0)], "lower",
            [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "s"])],
            [helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, ["b", "s", 8])],
            initializer=[numpy_helper.from_array(emb, "emb")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8
        onnx_path = self.root / "lower.onnx"
        onnx.save(model, str(onnx_path))
        for lower in (True, False):
            with self.subTest(lowercase=lower):
                tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
                tok.pre_tokenizer = pre_tokenizers.Whitespace()
                if lower:
                    tok.normalizer = normalizers.Lowercase()
                    self.assertEqual([tok.encode(w).ids for w in ("Alpha", "alpha")], [[2], [2]])  # premise
                tok_path = self.root / f"lower_{lower}.json"
                tok.save(str(tok_path))
                enc = self._encoder(onnx_path, tok_path)
                self.assertIs(enc.supports_singleton_reuse(), not lower)  # control: distinct ids certify
                if lower:
                    self.assertIsNone(_encoder_fingerprint(enc))
                else:
                    self.assertIsInstance(_encoder_fingerprint(enc), str)


if __name__ == "__main__":
    unittest.main()
