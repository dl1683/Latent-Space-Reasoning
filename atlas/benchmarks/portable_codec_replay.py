"""Compare snapshot codecs with blind leads, verified reads and identical call limits."""
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.benchmarks.portable_remaining import Reader, export
from atlas.benchmarks.verified_opens import OpenLedger, follow_prompt


def replay(bank, questions, lookup, *, runtime):
    bodies, rows, links, queries, targets = bank
    ids = list(map(str, range(len(rows))))
    indexes, lengths = {}, {}
    for codec in ("float32", "block4", "corpus4"):
        blob, digest = export(ids, bodies, rows, links, runtime=runtime, codec=codec)
        indexes[codec] = Reader(blob, digest=digest, runtime=runtime)
        lengths[codec] = len(blob)
        del blob
    records = []
    with TemporaryDirectory() as tmp:
        files = {key: Path(tmp)/key for key in ids}
        for key, body in zip(ids, bodies, strict=True):
            files[key].write_bytes(body)
        for ordinal, (question, query, gold) in enumerate(zip(questions, queries, targets, strict=True)):
            record = dict(ordinal=ordinal)
            for codec, index in indexes.items():
                ledger = OpenLedger(files, 8, 4096)

                def read(item):
                    raw = ledger.open(item["id"], 0, item["bytes"], item["sha256"])
                    if raw is None:
                        raise ValueError("unverified source")
                    return raw

                request = dict(vector=query, max_bytes=4096, limit=8, policy="multi_title")
                first, = index.plan(**request)
                if codec == "float32":
                    reference = first
                follow = lookup(follow_prompt(question, read(first)))
                result = dict(same_lead=int(first == reference), lead_hit=int(int(first["id"]) in gold),
                              available=int(follow is not None))
                if follow is not None:
                    rest = index.plan(**request, verified=first, followup=follow.reshape(4096))
                    selected = {int(first["id"])}
                    for item in rest:
                        read(item)
                        selected.add(int(item["id"]))
                    if len(selected) != ledger.calls:
                        raise ValueError("duplicate source")
                    result.update(full=int(gold <= selected), calls=ledger.calls, spent=ledger.bytes_read,
                                  off_support=sum(len(bodies[i]) for i in selected - gold))
                record[codec] = result
            records.append(record)
    return lengths, records


def audit_rows(panel, records, baseline):
    """Retain cache gaps, checking the float arm against the isolated replay."""
    seen = set()
    for record in records:
        i = record["ordinal"]
        if i in seen:
            raise ValueError("duplicate ordinal")
        seen.add(i)
        row = dict(panel=panel, ordinal=i)
        reference = record["float32"]
        if bool(reference["available"]) != (i in baseline):
            raise ValueError("float coverage changed")
        if i in baseline and any(reference[k] != int(baseline[i][k])
                                 for k in ("full", "calls", "spent", "off_support")):
            raise ValueError("float replay changed")
        for codec in ("float32", "block4", "corpus4"):
            for key in ("same_lead", "lead_hit", "available", "full", "calls", "spent", "off_support"):
                row[codec + "_" + key] = record[codec].get(key, "")
        yield row
    if not set(baseline) <= seen:
        raise ValueError("missing baseline ordinals")
