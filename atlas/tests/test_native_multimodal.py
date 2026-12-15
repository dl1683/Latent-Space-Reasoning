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



def test_capture_uses_same_visual_rows_and_only_changes_cross_record_attention(monkeypatch):
    """Exercise real processor, scatter, masks and SDPA with explicit 8B-shaped arrays."""
    from types import SimpleNamespace
    from atlas.benchmarks import native_facet_pilot as pilot
    from atlas.benchmarks.native_multimodal import capture_orders, input_digest, source_digest

    path = (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-VL-Embedding-8B"
            / "snapshots" / REVISION)
    if not (path / "preprocessor_config.json").exists():
        pytest.skip("requires pinned 8B processor")
    transformers = pytest.importorskip("transformers")
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
    image = pytest.importorskip("PIL.Image")
    processor = transformers.AutoProcessor.from_pretrained(path, local_files_only=True)
    config = transformers.Qwen3VLConfig.from_pretrained(path, local_files_only=True)
    records = []
    for color in ("red", "blue"):
        raw = BytesIO()
        image.new("RGB", (48, 48), color).save(raw, format="PNG")
        records.extend(((color, raw.getvalue()), (color + " label", None)))
    batches = [prepare(processor, config, order, max_tokens=4096) for order in (records, records[::-1])]
    pins = (source_digest(records), *map(input_digest, batches))
    calls, guards, decoded = [], [], []

    class Probe:
        visual = SimpleNamespace(training=False)
        get_placeholder_mask = Qwen3VLModel.get_placeholder_mask

        def get_input_embeddings(self):
            return self.embed_tokens

        def get_image_features(self, pixels, grid, return_dict):
            assert grid.tolist() == [[1, 16, 16]] and pixels.shape == (256, 1536)
            calls.append(tensor_digest(pixels))
            rows = torch.full((64, 4096), float(len(calls)))
            return SimpleNamespace(pooler_output=(rows,), deepstack_features=[rows+i for i in (2, 4, 6)])

        def __call__(self, *, inputs_embeds, visual_pos_masks, deepstack_visual_embeds,
                     position_ids, attention_mask, use_cache, return_dict):
            arm = len(decoded)
            batch = batches[arm//2]
            assert not use_cache and return_dict and torch.equal(position_ids, batch["position_ids"])
            owners = batch["owners"]
            n = len(owners)
            expected = torch.ones(n, n, dtype=torch.bool).tril()
            if arm % 2:
                expected &= owners[:, None] == owners[None, :]
            assert torch.equal(attention_mask[0, 0], expected)
            visual = inputs_embeds[visual_pos_masks]
            assert visual[::64, 0].tolist() == ([1., 2.] if arm % 4 < 2 else [2., 1.])
            for i, layer in enumerate(deepstack_visual_embeds):
                assert torch.equal(layer, visual+2*(i+1))
            decoded.append(arm)
            q = torch.zeros(1, 32, n, 128)
            v = torch.ones_like(q)
            for _ in range(36):
                torch.nn.functional.scaled_dot_product_attention(q, q, v, attn_mask=attention_mask)
            deepstack_visual_embeds[0].zero_()
            return SimpleNamespace(last_hidden_state=inputs_embeds)

    model = Probe()
    model.config = config
    model.embed_tokens = lambda ids: torch.ones(1, ids.shape[-1], 4096)
    model.embed_tokens.weight = torch.empty(0)
    monkeypatch.setattr(pilot, "checked_language", lambda *args: model)
    opts = dict(before=lambda: guards.append(True), max_tokens=4096, tolerance=.001, boundary_limit=0.)
    with pytest.raises(ValueError, match="changed"):
        capture_orders(model, processor, records, (pins[0], pins[2], pins[1]), **opts)
    with pytest.raises(ValueError, match="original"):
        capture_orders(model, processor, records[::-1], pins, **opts)
    assert not calls and not guards
    views, pooled, errors, drift = capture_orders(model, processor, records, pins, **opts)
    assert len(set(calls)) == 2 and len(guards) == 6 and decoded == list(range(4))
    assert len(errors) == 4 and max(errors) < .001 and drift == (0., 0.)
    for order, last in zip(views, pooled):
        assert [float(order[k][0, 0]) for k in (0, 2)] == [1., 2.]
        assert last.shape == (4, 4096)

    from atlas.benchmarks import native_multimodal_eval as ev
    from atlas.benchmarks.native_multimodal import _capture

    calls.clear()
    guards.clear()
    decoded.clear()
    wrong = [records[2], records[1], records[0], records[3]]
    wrong_pin = (source_digest(wrong), *(input_digest(prepare(processor, config, order, max_tokens=4096))
                                        for order in (wrong, wrong[::-1])))
    with pytest.raises(ValueError, match="visual inputs"):
        _capture(model, processor, [(records, pins), (wrong, wrong_pin)], **opts)
    assert not calls and not guards
    hidden = ev.hide_titles(records)
    batches[:0] = [prepare(processor, config, order, max_tokens=4096)
                   for order in (hidden, hidden[::-1])]
    pin = dict(bank="same", images="2", sources="4", source_digest=pins[0],
               forward=pins[1], reverse=pins[2])
    masked = dict(bank="same", source_digest=source_digest(hidden),
                  forward=input_digest(batches[0]), reverse=input_digest(batches[1]))
    query_ids = []

    def encode(language, frames, is_query, *, before):
        assert len(decoded) == 8 and is_query and len(frames) == 1
        before()
        ids, pos = frames[0]
        assert ids[-1] == 151643 and pos[-1] < len(ids)-1
        query_ids.append(ids)
        return torch.ones(1, 4096).numpy(), []

    monkeypatch.setattr(ev, "checked_language", lambda *args: model)
    monkeypatch.setattr(ev, "checked_independent", encode)
    result = ev.run_bank(model, processor, pin, masked, tuple("abcd"), records,
                         ("What is red?", "What is blue?"), before=opts["before"])
    assert len(calls) == len(set(calls)) == len(set(query_ids)) == 2
    assert len(guards) == result["forwards"] == 12
    assert len(result["traces"]) == 24
    assert all(ids == ("b", "a") and size == len(records[0][1])+9
               for ids, size in result["traces"].values())
    import json
    result = json.loads(json.dumps(result))
    cases = [(q, dict(text=t, image=im),
              dict(question_sha256=h, disjoint=1, follow=0, follow_first=0, linked=1))
             for (q, t, im), h in zip([("What is red?", "b", "a"), ("What is blue?", "d", "c")],
                                      result["questions"], strict=True)]
    result["traces"]["hidden/isolated/0"] = [["d", "c"], len(records[2][1])+10]
    result["traces"]["hidden/isolated/1"] = result["traces"]["hidden/isolated/0"]
    rows = ev.grade_bank(result, pin, tuple("abcd"), records, cases)
    assert [row["delta"] for row in rows] == [1, -1, 0, 0]
    with pytest.raises(ValueError, match="misaligned"):
        ev.grade_bank(result, pin, tuple("abcd"), records, cases[::-1])
    result["audits"]["hidden"]["drift"][0] = float("nan")
    with pytest.raises(ValueError, match="audit"):
        ev.grade_bank(result, pin, tuple("abcd"), records, cases)


def test_title_follow_uses_verified_text_and_full_image_payload(tmp_path):
    from atlas.benchmarks.native_multimodal_reads import Sources
    from atlas.benchmarks.verified_opens import OpenLedger

    records = [("The concert was held in New York.", None), ("York", b"first"),
               ("New York", b"second"), ("Yorkshire", b"third")]
    ids = ("text", "a", "b", "c")
    paths = {k: tmp_path / k for k in ids}
    for k, (body, raw) in zip(ids, records):
        paths[k].write_bytes(raw or body.encode())
    bank = Sources.bind(ids, records)
    ledger = OpenLedger(paths, 2, 200)
    result = bank.read(ledger, (0, 3, 1, 2), title_follow=True)
    assert result == (("text", records[0][0].encode()), ("b", b"second"))
    assert ledger.verified == ledger.calls == 2
    assert ledger.bytes_read == len(records[0][0].encode()) + 6
    with pytest.raises(ValueError, match="fresh"):
        bank.read(ledger, (0, 1))
    with pytest.raises(ValueError, match="all image"):
        bank.read(OpenLedger(paths, 2, 200), (0, 1), title_follow=True)
    assert bank.lexical(OpenLedger(paths, 2, 200), "concert", "split")[1][0] == "a"
    assert bank.lexical(OpenLedger(paths, 2, 200), "concert", "follow") == result
    paths["b"].write_bytes(b"edited")
    with pytest.raises(RuntimeError, match="unverified"):
        bank.lexical(OpenLedger(paths, 2, 200), "concert", "follow")
    paths["text"].write_bytes(b"changed")
    ledger = OpenLedger(paths, 2, 200)
    with pytest.raises(RuntimeError, match="unverified"):
        bank.lexical(ledger, "concert", "follow")
    assert ledger.calls == 1 and not ledger.verified


def test_linked_first_read_uses_title_membership_and_falls_back(tmp_path):
    from atlas.benchmarks.native_multimodal_reads import Sources
    from atlas.benchmarks.verified_opens import OpenLedger

    ids = ("a", "b", "c")
    paths = {k: tmp_path / k for k in ids}
    for city, first in (("New York", "b"), ("New Yorkshire", "a")):
        records = (("concert concert", None), (f"The show in {city}", None), ("New York", b"img"))
        bank = Sources.bind(ids, records)
        for k, (body, raw) in zip(ids, records):
            paths[k].write_bytes(raw or body.encode())
        assert bank.lexical(OpenLedger(paths, 2, 80), "concert", "follow")[0][0] == "a"
        reads = bank.lexical(OpenLedger(paths, 2, 80), "concert", "linked")
        assert [s for s, _ in reads] == [first, "c"]


def test_terminal_maps_share_capture_and_reuse_across_questions(monkeypatch, tmp_path):
    from atlas.benchmarks import native_multimodal_map as mm
    from atlas.benchmarks.native_facet_capture import TokenViews
    from atlas.benchmarks.verified_opens import OpenLedger

    ids = ("a", "b", "c", "d")
    records = (("one", None), ("two", None), ("three", b"3"), ("four", b"4"))
    bank = mm.Sources.bind(ids, records)
    paths = {k: tmp_path / k for k in ids}
    for k, (body, raw) in zip(ids, records):
        paths[k].write_bytes(raw or body.encode())
    x, y = torch.eye(2, 4096)
    forward = torch.stack([x, y, x, y])
    reverse = torch.stack([x, y, 100*y, 100*x])
    calls = []

    def capture(model, processor, inputs, expected, **kwargs):
        calls.append(inputs)
        assert expected == ("source", "f", "r")
        return None, TokenViews(forward, reverse, reverse, reverse), (), ()

    monkeypatch.setattr(mm, "capture_orders", capture)
    pin = dict(source_digest="source", forward="f", reverse="r")
    maps, _, _ = mm.build_maps(None, None, ids, records, pin, hidden=True)
    assert calls == [records[:2] + (("Image", b"3"), ("Image", b"4"))]
    assert len(maps) == 6
    forward.zero_()
    assert maps["joint"].vectors[2, :2].tolist() == pytest.approx([2**-.5]*2)
    for name, q, expected in (("joint_forward", x, "ac"), ("joint_reverse", x, "ad"),
                              ("joint", x, "ac"), ("joint", y, "bc"),
                              ("isolated", x, "ad"), ("isolated", y, "bc")):
        ledger = OpenLedger(paths, 2, 10)
        reads = maps[name].read(bank, ledger, q)
        assert "".join(k for k, _ in reads) == expected and ledger.verified == 2
    assert len(calls) == 1
    for edit in (("edited", b"4"), ("four", b"new")):
        ledger = OpenLedger(paths, 2, 10)
        with pytest.raises(ValueError, match="changed"):
            maps["joint"].read(mm.Sources.bind(ids, records[:-1]+(edit,)), ledger, x)
        assert ledger.calls == 0
    for bad in (x*0, x*float("nan"), x[:3]):
        with pytest.raises(ValueError):
            maps["joint"].rank(bad)
    with pytest.raises(ValueError, match="cancelling"):
        mm.SourceMap.build(bank, reverse, -reverse)


def test_resume_only_complete_blind_banks(monkeypatch, tmp_path):
    from hashlib import sha256
    import json
    from atlas.benchmarks import native_multimodal_run as run

    hashes = [sha256(q.encode()).hexdigest() for q in ("one", "two")]
    cases = [(q, dict(text="t", image="i"), dict(question_sha256=h, disjoint=1,
              follow=0, linked=1, follow_first=0)) for q, h in zip(("one", "two"), hashes)]
    pins = [dict(bank=b) for b in ("first", "second")]
    monkeypatch.setattr(run, "_csv", lambda name: pins)
    monkeypatch.setattr(run, "panel", lambda *args: [
        (p, ("t", "i"), (("text", None), ("title", b"img")), cases) for p in pins])

    def reopen(key="run"):
        return run.Collection(tmp_path, None, None, run_id=key)

    def fixture(i):
        return dict(bank=pins[i]["bank"], forwards=11, questions=hashes,
                    audits={c: dict(sdpa=[0]*4, drift=[0]*2) for c in ("hidden", "visible")},
                    traces={f"{c}/{a}{s}/{q}": [("t", "i"), 7]
                            for c in ("hidden", "visible") for a in ("joint", "isolated")
                            for s in ("", "_forward", "_reverse") for q in range(2)})

    run1 = reopen()
    run1.begin(0)
    with pytest.raises(ValueError, match="interrupted"):
        reopen().begin(0)
    bad = fixture(0)
    bad["traces"]["hidden/joint/0"][1] = 8
    with pytest.raises(ValueError, match="byte count"):
        run1.finish(0, bad, {})
    run1.finish(0, fixture(0), {})
    with pytest.raises(ValueError, match="incomplete"):
        reopen().grade()
    with pytest.raises(ValueError, match="identity"):
        reopen("different").next_index()
    run2 = reopen()
    assert run2.next_index() == 1
    with pytest.raises(ValueError, match="unexpected bank"):
        run2.begin(0)
    run2.begin(1)
    run2.finish(1, fixture(1), {})
    assert len(reopen().grade()) == 8
    partial = tmp_path / "second.partial"
    partial.write_text("{")
    with pytest.raises(ValueError, match="unexpected files"):
        reopen().grade()
    partial.unlink()
    saved = tmp_path / "first.json"
    body = json.loads(saved.read_text())
    body["data"]["telemetry"]["changed"] = True
    saved.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="damaged"):
        reopen().next_index()
