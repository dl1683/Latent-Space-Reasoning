"""Matched 8B public-bank retrieval. Caller owns admission, pacing and release."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from atlas.benchmarks.native_facet_framing import frame
from atlas.benchmarks.native_facet_pilot import checked_language
from atlas.benchmarks.native_facet_sdpa import checked_independent
from atlas.benchmarks.native_multimodal import _capture
from atlas.benchmarks.native_multimodal_map import hide_titles, terminal_maps
from atlas.benchmarks.native_multimodal_reads import Sources
from atlas.benchmarks.verified_opens import OpenLedger


QUERY = "Given a question, retrieve relevant sources that help answer the question."


def question_frame(processor, question):
    """Match the attended processor terminal used by the source maps."""
    tok = processor.tokenizer
    ids, offsets = frame(tok, question, system=QUERY)
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": QUERY}, {"role": "user", "content": question}],
        tokenize=False, add_generation_prompt=True)
    batch = processor(text=[prompt], return_tensors="pt", padding=False)
    tokens = (*ids, 151643)
    if (len(tokens) > 128 or batch.input_ids.tolist() != [list(tokens)]
            or not batch.attention_mask.all()):
        raise ValueError("unexpected query length or terminal")
    return tokens, offsets


def _read_all(sources, records, maps, queries):
    """Freeze choices and charge both opens before seeing support labels."""
    budget = sum(sorted((size for size, _ in sources.receipts), reverse=True)[:2])
    traces = {}
    with TemporaryDirectory() as folder:
        paths = {s: Path(folder)/str(i) for i, s in enumerate(sources.ids)}
        for key, (body, raw) in zip(sources.ids, records, strict=True):
            paths[key].write_bytes(body.encode() if raw is None else raw)
        for condition, arms in maps.items():
            for name, index in arms.items():
                for i, query in enumerate(queries):
                    ledger = OpenLedger(paths, 2, budget)
                    reads = index.read(sources, ledger, query)
                    if ledger.verified != 2 or ledger.calls != 2:
                        raise RuntimeError("expected two verified reads")
                    traces[f"{condition}/{name}/{i}"] = (tuple(key for key, _ in reads), ledger.bytes_read)
    return traces


def run_bank(model, processor, pin, hidden, ids, records, questions, *, before):
    """Build both conditions, encode the two questions once each, then open sources.

    Pass only original questions, no targets or control outcomes. Hidden first.
    The pins and canonical source order come from the verified offline panel.
    """
    records = tuple(records)
    sources = Sources.bind(ids, records)
    questions = tuple(questions)
    if (hidden["bank"] != pin["bank"] or len(questions) != 2 or len(set(questions)) != 2
            or len(records) != int(pin["sources"]) or sum(sources.images) != int(pin["images"])):
        raise ValueError("inconsistent bank or question pair")
    frames = [question_frame(processor, q) for q in questions]
    language = checked_language(model, processor.tokenizer, before, .001)
    limit = sum(sources.images) + 8 + 2
    calls = 0

    def guard():
        nonlocal calls
        if calls >= limit:
            raise RuntimeError("unexpected extra forward")
        before()
        calls += 1

    variants = [(rows, tuple(p[k] for k in ("source_digest", "forward", "reverse")))
                for rows, p in ((hide_titles(records), hidden), (records, pin))]
    results = _capture(model, processor, variants, before=guard, max_tokens=4096,
                       tolerance=.05, boundary_limit=.001)
    maps, audits = {}, {}
    for name, (_, views, errors, drift) in zip(("hidden", "visible"), results, strict=True):
        maps[name] = terminal_maps(sources, views)
        audits[name] = dict(sdpa=errors, drift=drift)
    del results
    queries = [torch.from_numpy(checked_independent(language, [f], True, before=guard)[0][0])
               for f in frames]
    if calls != limit:
        raise RuntimeError("missing forward")
    traces = _read_all(sources, records, maps, queries)
    return dict(bank=pin["bank"], questions=tuple(sha256(q.encode()).hexdigest() for q in questions),
                audits=audits, forwards=calls, traces=traces)


def validate_traces(result, pin, ids, records, questions):
    """Check the complete trace without support labels."""
    sources = Sources.bind(ids, records)
    if (result["bank"] != pin["bank"] or len(questions) != 2
            or tuple(result["questions"]) != tuple(sha256(q.encode()).hexdigest() for q in questions)
            or result["forwards"] != sum(sources.images) + 10):
        raise ValueError("misaligned result")
    traces = result["traces"]
    if len(traces) != 24:
        raise ValueError("incomplete traces")
    for condition in ("hidden", "visible"):
        audit = result["audits"][condition]
        for key, count, limit in (("sdpa", 4, .05), ("drift", 2, .001)):
            if len(audit[key]) != count or not all(0 <= v <= limit for v in audit[key]):
                raise ValueError("failed capture audit")
        for arm in ("joint", "isolated"):
            for suffix in ("", "_forward", "_reverse"):
                for i in range(2):
                    pair, cost = traces[f"{condition}/{arm}{suffix}/{i}"]
                    a, b = (sources.ids.index(s) for s in pair)
                    if (sources.images[a] or not sources.images[b]
                            or cost != sources.receipts[a][0] + sources.receipts[b][0]):
                        raise ValueError("invalid choices or byte count")
    return traces


def grade_bank(result, pin, ids, records, cases):
    """Join targets only after collection. Accept in-memory or JSON round-tripped traces."""
    traces = validate_traces(result, pin, ids, records, [q for q, _, _ in cases])
    expected = tuple(r["question_sha256"] for _, _, r in cases)
    if tuple(result["questions"]) != expected:
        raise ValueError("misaligned controls")
    rows = []
    for condition in ("hidden", "visible"):
        for i, (_, target, control) in enumerate(cases):
            row = dict(bank=pin["bank"][:6], question=i+1, condition=condition,
                       question_sha256=expected[i], disjoint=int(control["disjoint"]),
                       follow=int(control["follow"]), linked=int(control["linked"]),
                       follow_first=int(control["follow_first"]))
            for arm in ("joint", "isolated"):
                choices = []
                for suffix in ("", "_forward", "_reverse"):
                    name = arm + suffix
                    pair, cost = traces[f"{condition}/{name}/{i}"]
                    choices.append(tuple(pair))
                    text, image = pair[0] == target["text"], pair[1] == target["image"]
                    row[name] = int(text and image)
                    if not suffix:
                        row[arm+"_text"] = int(text)
                        row[arm+"_image"] = int(image)
                        row[arm+"_bytes"] = cost
                        row[arm+"_irrelevant"] = 2 - text - image
                row[arm+"_order_changed"] = int(choices[1] != choices[2])
            row["delta"] = row["joint"] - row["isolated"]
            rows.append(row)
    return rows
