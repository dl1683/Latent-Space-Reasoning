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
    make_harrier_encoder,
    resolve_encoder_prompts,
)
from atlas import cli, mcp_orient
from atlas.engine import Atlas
from atlas.snapshot import AtlasSnapshot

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
        # Legacy (profile-less) snapshots + encoders keep their prior permissive load behaviour.
        leg_dir = self.root / "atl_legacy"
        leg = Atlas(encoder=HashingEncoder(dim=32, seed=1))
        leg.maintain(add_or_edit_sources=[("a.txt", b"alpha beta")], rotate_epoch=True)
        leg.save(leg_dir)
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
        # Legacy (profile-less) readers still tolerate a blank on-disk encoder_id.
        legacy = HashingEncoder(dim=32, seed=11)
        ldir = self._profile_atlas("legacy", legacy)
        lreader = Atlas.load(ldir, legacy)
        blank(ldir)
        self.assertFalse(lreader.refresh(ldir))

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
        inf.assert_called_once_with(self.root, "harrier", device="cpu")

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


class CodexAuditRegressionTests(_TmpCase):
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


if __name__ == "__main__":
    unittest.main()
