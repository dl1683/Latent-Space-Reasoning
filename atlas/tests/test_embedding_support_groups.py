import pytest

from atlas.benchmarks.embedding_support_groups import breakdown, incoming_links, support_groups


def test_heading_groups_distinguish_external_links_and_ambiguous_titles():
    data = {"a": b"Lake District\nSilver Town and Ocean Beach", "b": b"Silver Town\nQ",
            "c": b"One\nQ", "d": b"Ocean Beach\nQ", "e": b"Ocean Beach\nQ"}
    incoming = incoming_links(data)
    assert incoming == {"a": set(), "b": {"a"}, "c": set(), "d": set(), "e": set()}
    labels = [{s: {(0, 1)} for s in keys} for keys in ("ab", "bc", "ad", "e")]
    groups = support_groups(incoming, labels)
    assert groups == ["direct", "external", "none", "single"]
    with pytest.raises(ValueError, match="known"):
        support_groups(incoming, [{"missing"}])
    rows = [{"bits_linked": [[s, 0, 1] for s in label]} for label in labels]
    second = [{"base": tuple(map(tuple, row["bits_linked"]))} for row in rows]
    report = breakdown(groups, labels, rows, {"c"}, second=second)
    assert report["no_direct"][0]["questions"] == 2
    assert report["no_direct"][1]["base"]["full"] == 1
    assert report["direct"][1]["bits_linked"]["full"] == 1
    with pytest.raises(ValueError, match="matching"):
        breakdown(groups, labels, rows, set(), second=second[::-1])
