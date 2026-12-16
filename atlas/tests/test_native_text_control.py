from hashlib import sha256

import pytest
import torch

from atlas.benchmarks import native_text_control as control
from atlas.benchmarks.verified_opens import follow_prompt


def test_receipt_recovery_requires_unique_unopened_size():
    data = dict(lead=b"123", a=b"abc", b=b"abcd", c=b"wxyz")
    assert control._unique_continuation(data, "lead", 6) == "a"
    for charged in (7, 12):
        with pytest.raises(ValueError, match="unique"):
            control._unique_continuation(data, "lead", charged)


def test_text_control_uses_full_corpus_and_verified_lead(monkeypatch):
    data = {sha256(raw).hexdigest()+".txt": raw for raw in (b"origin", b"destination", b"alternative")}
    lead, target, other = data
    question = "Where?"
    monkeypatch.setattr(control, "_bank", lambda _: (data, [(question, lead, target, [other])]))
    calls = []

    def encode(texts, role):
        calls.append((texts, role))
        vectors = torch.zeros(len(texts), 4096)
        if role == control.DOCUMENT:
            for i, name in enumerate(sorted(data)):
                vectors[i, (lead, target, other).index(name)] = 1
        else:
            vectors[0, 0] = 1
            vectors[0, 1 if role == control.FOLLOW else 2] = .5
        return vectors

    question_only, both = control.evaluate(None, encode)
    assert calls == [([data[k].decode() for k in sorted(data)], control.DOCUMENT),
                     ([question], control.QUESTION),
                     ([follow_prompt(question, data[lead])], control.FOLLOW)]
    assert (question_only["hit"], question_only["rank"], question_only["bytes"]) == (0, 2, 17)
    assert (both["hit"], both["rank"], both["bytes"]) == (1, 1, 17)


def test_blind_retrieval_never_encodes_unverified_text(tmp_path):
    from atlas.benchmarks.portable_joint_map import Reader
    from atlas.benchmarks.verified_opens import OpenLedger

    data = {"a": b"first", "b": b"second", "c": b"third"}
    paths = {k: tmp_path/k for k in data}
    for k, p in paths.items():
        p.write_bytes(data[k])
    calls = []
    vectors = torch.eye(3, 4096)

    def encode(texts, role):
        calls.append((texts, role))
        if role == control.DOCUMENT:
            return vectors
        return vectors[[0 if role == control.QUESTION else 2]]

    blob, digest = control.export_text_map(data, encode, runtime="local")
    plan = Reader(blob, digest=digest, runtime="local").plan
    result = control.read_two(plan, "q", encode, OpenLedger(paths, 2, 10))
    assert result == (("a", b"first"), ("c", b"third"))
    assert calls[-1] == ([follow_prompt("q", b"first")], control.FOLLOW)
    paths["a"].write_bytes(b"other")
    with pytest.raises(RuntimeError, match="unverified"):
        control.read_two(plan, "q", encode, OpenLedger(paths, 2, 10))
    assert calls[-1] == (["q"], control.QUESTION)
