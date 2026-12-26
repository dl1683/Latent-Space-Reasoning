"""End-to-end and contract checks for the installed Living Atlas self-test."""
import hashlib
import time

import pytest

from atlas import selftest


def test_full_check_exercises_the_four_tool_living_mcp(capsys):
    started = time.monotonic()
    assert selftest.full_check() == 0
    elapsed = time.monotonic() - started
    out = capsys.readouterr().out
    assert "exact static schemas for atlas_map, atlas_open, atlas_changes, atlas_trace" in out
    assert "energy.txt ranked first with p_" in out
    assert "scope.complete=true" in out
    assert "energy.txt modification detected" in out
    assert "confirmation accepted with a recorded receipt" in out
    assert "0 leaked subprocesses" in out
    assert "ALL 8 CHECKS PASSED" in out
    assert "FAIL" not in out
    assert elapsed < selftest.TOTAL_BUDGET_S


def test_tool_contract_rejects_the_legacy_single_tool_server():
    with pytest.raises(selftest.Failed, match="expected exactly"):
        selftest.verify_tools({"tools": [{"name": "atlas_orient", "inputSchema": {"type": "object"}}]})


def test_tool_contract_requires_static_flat_schemas():
    listing = {"tools": [{"name": name, "inputSchema": {
        "type": "object", "properties": {key: {"type": "string"} for key in selftest.TOOL_PROPERTIES[name]},
        "required": selftest.TOOL_REQUIRED[name]}} for name in selftest.TOOL_NAMES]}
    listing["tools"][0]["inputSchema"]["oneOf"] = []
    with pytest.raises(selftest.Failed, match="composed or referenced"):
        selftest.verify_tools(listing)


def test_open_contract_recomputes_the_returned_span_hash():
    text = "Exact evidence.\n"
    digest = hashlib.sha256(text.encode()).hexdigest()
    answer = {"verified": True, "ptr_id": "p_123456789abc_0", "text": text,
              "unit_span_sha256": digest, "returned_span_sha256": digest,
              "scope": {"complete": True}}
    selftest.verify_open(answer, answer["ptr_id"])
    answer["returned_span_sha256"] = "0" * 64
    with pytest.raises(selftest.Failed, match="does not match"):
        selftest.verify_open(answer, answer["ptr_id"])


def test_main_returns_nonzero_for_a_failed_check(monkeypatch):
    monkeypatch.setattr(selftest, "header", lambda: None)
    monkeypatch.setattr(selftest, "full_check", lambda: 1)
    assert selftest.main([]) == 1
    assert selftest.main(["--help"]) == 0
    assert selftest.main(["unknown"]) == 2
