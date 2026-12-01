"""Regression checks for authority routing and the Atlas writer budget."""
import json
from types import SimpleNamespace

from tokenizers import Tokenizer

from iteration2 import MAP_CAP, compact_map, run_episode
from iteration2_worlds import indexed_world
from judge import encode
from stage0 import TOKENIZER


def search_world():
    class World:
        def location(self, row):
            return {"id": "notice" if row in (0, 23) else str(row), "status": "withdrawn" if row in (0, 23) else ""}

        def order(self, arm, query, vector):
            assert arm == "search" and query == vector
            return range(24)

        def open(self, row, handle, **_):
            return {"ref": handle, "source": str(row), "text": f"Verified row {row}"}, 24

    notice = b"\nWithdrawn with effect from November 16, 2021"
    return indexed_world(World(), str, range(24), notice_text=lambda row: notice if row == 23 else b"")


def sample_map(summary):
    return SimpleNamespace(
        version_pin="f" * 64,
        absence_summary={"authority_witnesses": [
            {"doc_id": "notice", "title": "Withdrawal", "pointer": "notice@100-240"},
        ]},
        consensus_regions=[],
        summary=summary,
        map_cost={"bytes_read_from_text": 0},
    )


def make_meter():
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


def test_exact_serialized_map_cap_keeps_witness():
    note = 'Use "quoted" labels and literal \\ paths.\n' * 100
    meter = make_meter()
    record = compact_map(sample_map("Check withdrawal.\n\n" + note), meter)
    assert meter(encode(record)) <= MAP_CAP
    content = json.loads(record["text"])
    assert content["authority_witnesses"][0]["pointer"] == "notice@100-240"
    assert content["summary"] == "Check withdrawal."


def test_matching_budgets_and_writer_sees_exact_map(tmp_path):
    class Atlas:
        calls = 0

        def map_many(self, phrasings, **_):
            self.calls += 1
            assert phrasings == ["one", "two", "three"]
            return sample_map("Check the withdrawal notice.")

    atlas = Atlas()
    meter = make_meter()
    results = {}
    for arm in ("search", "atlas_then_search"):
        prompts = {}

        def writer(model, prompt, receipt, **_):
            prompts[receipt.stem] = json.loads("{" + prompt.split("\n{", 1)[1])
            if receipt.stem == "followup":
                return {"queries": ["follow one", "follow two", "follow three"]}
            return {"answer": "A fact [E01]." + (" See [M01]." if arm == "atlas_then_search" else "")}

        row = run_episode(arm, search_world(), atlas, meter, {"question": "Which notice applies?"},
                          ["one", "two", "three"], tmp_path / arm, transport=writer, summarizer="none")
        assert prompts["final"].get("orientation") == prompts["followup"].get("orientation") == row["map"]
        assert row["delivered_tokens"] == meter(encode(row["opened"]))
        assert row["calls"] == 12
        assert len(row["opened"]) == 15
        results[arm] = row

    assert atlas.calls == 1
    assert results["atlas_then_search"]["opened"][0]["source"] == "23"
    assert results["search"]["opened"][0]["source"] == "0"
    assert [item["ref"] for item in results["atlas_then_search"]["citations"]] == ["E01", "M01"]
    assert results["atlas_then_search"]["map_tokens"] > 0
    assert results["search"]["map_tokens"] == 0


def test_flat_adapter_reads_active_rows_and_exposes_exact_code_lines():
    from hashlib import sha256

    import numpy as np

    from iteration2_worlds import AtlasFlat

    doc_id = "repo/example.py"
    body = "α = 1\nfirst = α\nsecond = first\n"
    start = len("α = 1\n".encode())
    stop = len(body.encode())

    def open_span(pointer):
        assert pointer == {"doc_id": doc_id, "start_byte": start, "end_byte": stop}
        return SimpleNamespace(text=body.encode()[start:stop].decode())

    envelope = SimpleNamespace(doc_id=doc_id, title=doc_id, date="", status="", bytes=stop,
                               sha256=sha256(body.encode()).hexdigest())
    at = SimpleNamespace(
        hierarchy=SimpleNamespace(unit_fine_id=np.array([0])),
        bank_isolated=[object()],
        unit_doc_idx=np.array([0]),
        unit_start_byte=np.array([start]),
        unit_end_byte=np.array([stop]),
        envelopes=[envelope],
        env_by_doc_id={doc_id: envelope},
        pin="b" * 64,
        open=open_span,
    )
    world = AtlasFlat(at, [{"doc_id": doc_id, "text": body}], line_locators=True)
    record, cost = world.open(0, "E01", max_source_bytes=stop)
    assert record["source"] == "repo/example.py:2-3"
    assert record["text"] == "first = α\nsecond = first\n"
    assert cost == stop
