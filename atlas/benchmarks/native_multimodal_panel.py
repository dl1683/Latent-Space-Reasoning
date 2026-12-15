"""Offline replay of the pinned public MultiModalQA TRAIN banks, no inference.

python -m atlas.benchmarks.native_multimodal_panel DATASET_DIR IMAGES_ZIP PROCESSOR_DIR

Use allenai/multimodalqa at 4dd14328c6d02a4daa357cc6032915a0b14602e3
and the original image archive or a subset preserving filenames and bytes.
No model weights, network access, precomputed length caches or answer files.
"""
import argparse
import csv
from collections import defaultdict
import gzip
from hashlib import sha1, sha256
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from atlas.benchmarks.native_code_banks import _rank
from atlas.benchmarks.native_facet_pilot import REVISION
from atlas.benchmarks.native_multimodal import input_digest, prepare, source_digest
from atlas.benchmarks.native_multimodal_reads import Sources
from atlas.benchmarks.verified_opens import OpenLedger


BLOBS = dict(train="a6f55fedf35225a217defa3777338f66716304a2",
             images="4a389fe5be9cd4ceabb00191590fda7af2bb9959",
             tables="c2a8c4add0f12c60cdedd91ab193483bfe0ffa6f",
             texts="debfcc4389f2ddd84647f8b6a2bde3ef41431343")


def _rows(root, name):
    path = root / f"MMQA_{name}.jsonl.gz"
    with path.open("rb") as stream:
        digest = sha1(f"blob {path.stat().st_size}\0".encode())
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        if digest.hexdigest() != BLOBS[name]:
            raise ValueError(f"unexpected MMQA {name} revision")
        stream.seek(0)
        with gzip.GzipFile(fileobj=stream) as rows:
            yield from map(json.loads, rows)


def _csv(name):
    with Path(__file__).with_name(f"native_multimodal_{name}.csv").open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _table(row):
    table = row["table"]
    lines = [str(row["title"]), str(table["table_name"])]
    lines.append("\t".join(c["column_name"] for c in table["header"]))
    lines.extend("\t".join(c["text"] for c in cells) for cells in table["table_rows"])
    return "\n".join(lines)


def panel(root, archive):
    """Reconstruct whole unions by inventory digest, independently of questions and labels."""
    pins = _csv("inputs")
    controls = _csv("controls")
    wanted = {r["bank"] for r in pins}
    groups = defaultdict(set)
    questions = defaultdict(list)
    hashes = {r["question_sha256"] for r in controls}
    for row in _rows(root, "train"):
        m = row["metadata"]
        t = m["table_id"]
        inv = frozenset(m["image_doc_ids"]), frozenset(m["text_doc_ids"])
        groups[t].add(inv)
        h = sha256(row["question"].encode()).hexdigest()
        if h in hashes:
            questions[h].append((t, inv, row["question"], row["supporting_context"]))
    selected = {}
    for t, group in groups.items():
        for (a, b), (c, d) in combinations(group, 2):
            key = json.dumps([t, sorted(a | c), sorted(b | d)], separators=(",", ":"))
            digest = sha256(key.encode()).hexdigest()
            if digest in wanted:
                selected[digest] = t, a | c, b | d
    if (len(wanted) != len(pins) or len(wanted) != 12 or set(selected) != wanted
            or len(hashes) != 24 or len(controls) != 24):
        raise ValueError("incomplete panel")
    images = set().union(*(im for _, im, _ in selected.values()))
    texts = set().union(*(tx for _, _, tx in selected.values()))
    tables = {t for t, _, _ in selected.values()}
    data = {x["id"]: (x["title"]+"\n"+x["text"], None)
            for x in _rows(root, "texts") if x["id"] in texts}
    data.update({x["id"]: (_table(x), None) for x in _rows(root, "tables") if x["id"] in tables})
    with ZipFile(archive) as z:
        files = {PurePosixPath(p).name: p for p in z.namelist() if "__MACOSX" not in p}
        for image in _rows(root, "images"):
            if image["id"] in images:
                data[image["id"]] = image["title"], z.read(files[image["path"]])

    def order(i):
        body, raw = data[i]
        return sha256(body.encode()+b"\0"+(raw or b"")).digest(), i

    independent, all_support = set(), set()
    for pin in pins:
        t, im, tx = selected[pin["bank"]]
        ids = tuple(sorted(im | tx | {t}, key=order))
        records = tuple(data[i] for i in ids)
        if (source_digest(records) != pin["source_digest"] or len(ids) != int(pin["sources"])
                or len(im) != int(pin["images"])):
            raise ValueError("source mismatch")
        expected = [r for r in controls if pin["bank"].startswith(r["bank"])]
        cases = []
        for number, r in enumerate(expected, 1):
            if int(r["question"]) != number or r["disjoint"] not in ("0", "1"):
                raise ValueError("invalid question or subset marker")
            matches = [(q, gold) for table, (a, b), q, gold in questions[r["question_sha256"]]
                       if table == t and a <= im and b <= tx]
            (q, gold), = matches
            target = {s["doc_part"]: s["doc_id"] for s in gold}
            if len(gold) != 2 or target.get("image") not in im or target.get("text") not in tx:
                raise ValueError("unexpected support")
            cases.append((q, target, r))
        if len(cases) != 2 or len({s for _, target, _ in cases for s in target.values()}) != 4:
            raise ValueError("expected disjoint pair")
        if expected[0]["disjoint"] != expected[1]["disjoint"]:
            raise ValueError("inconsistent subset marker")
        evidence = {sha256(data[s][1] or data[s][0].encode()).digest()
                    for _, target, _ in cases for s in target.values()}
        if len(evidence) != 4:
            raise ValueError("duplicate evidence within bank")
        all_support.update(evidence)
        if expected[0]["disjoint"] == "1":
            if independent.intersection(evidence):
                raise ValueError("support repeated in disjoint subset")
            independent.update(evidence)
        yield pin, ids, records, cases
    if len(independent) != 40 or len(all_support) != 41:
        raise ValueError("unexpected panel evidence coverage")


def verify_controls(ids, records, cases, costs):
    """Replay all blind reads before the known-text diagnostic."""
    bank = Sources.bind(ids, records)
    budget = sum(sorted((size for size, _ in bank.receipts), reverse=True)[:2])
    with TemporaryDirectory() as temp:
        paths = {s: Path(temp)/str(i) for i, s in enumerate(ids)}
        for s, (body, raw) in zip(ids, records, strict=True):
            paths[s].write_bytes(body.encode() if raw is None else raw)
        traces = {}
        for arm in ("global", "split", "follow", "swapped_follow", "fixed", "known_text"):
            for i, (question, target, expected) in enumerate(cases):
                ledger = OpenLedger(paths, 2, budget)
                if arm == "known_text":
                    order = _rank(bank.bodies, question)
                    choices = [ids.index(target["text"]), *(j for j in order if bank.images[j])]
                    reads = bank.read(ledger, choices, title_follow=True)
                elif arm == "fixed":
                    reads = bank.read(ledger, [bank.images.index(False), bank.images.index(True)])
                else:
                    q = cases[1-i][0] if arm == "swapped_follow" else question
                    reads = bank.lexical(ledger, q, arm.removeprefix("swapped_"))
                chosen = tuple(s for s, _ in reads)
                traces[arm, i] = chosen
                hits = set(target.values()).intersection(chosen)
                metrics = {"": len(hits) == 2, "_first": chosen[0] in hits,
                           "_text": target["text"] in hits, "_image": target["image"] in hits,
                           "_bytes": ledger.bytes_read, "_tokens": sum(costs[s] for s in chosen),
                           "_irrelevant": 2-len(hits)}
                if ledger.verified != 2 or any(int(expected[arm+k]) != v for k, v in metrics.items()):
                    raise ValueError(f"measurement mismatch for {arm}")
        if (traces["fixed", 0] != traces["fixed", 1]
                or any(traces["follow", i] != traces["swapped_follow", 1-i] for i in (0, 1))):
            raise ValueError("control traces disagree")


def main():
    import torch
    from transformers import AutoProcessor, Qwen3VLConfig

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "images", "processor"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.processor.name != REVISION:
        raise ValueError("expected pinned 8B processor directory")
    torch.set_num_threads(1)
    processor = AutoProcessor.from_pretrained(args.processor, local_files_only=True)
    config = Qwen3VLConfig.from_pretrained(args.processor, local_files_only=True)
    for pin, ids, records, cases in panel(args.dataset, args.images):
        for name, order in (("reverse", records[::-1]), ("forward", records)):
            batch = prepare(processor, config, order, max_tokens=4096)
            if input_digest(batch) != pin[name] or batch["input_ids"].numel() != int(pin["tokens"]):
                raise ValueError(f"{name} input mismatch")
        costs = dict(zip(ids, torch.bincount(batch["owners"]).tolist(), strict=True))
        verify_controls(ids, records, cases, costs)
        print(pin["bank"][:6], sum(costs.values()), "verified")
    print("Verified 12 banks, 24 questions and 288 source opens including diagnostics.")


if __name__ == "__main__":
    main()
