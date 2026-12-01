"""Build frozen, label-audited development panels without producing rankings."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from itertools import islice
from pathlib import Path
import json
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "bench"))
from loaders import dolphin, icici_document, icici_rehearsal, loong, musique_eval80, yaml_file
from schema import checked, evidence_units, allowed, KEY_MATERIAL

PROJECTS = Path("C:/Users/devan/Projects")
DATA = Path("C:/Users/devan/lsr_atlas_data")
ICICI = Path("C:/corpus-data/icici-demo")
HUB = Path.home() / ".cache/huggingface/hub"
OUT = DATA / "probes/space/d2-v3"
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
STOP = frozenset("""a an and are as at be been being but by can could did do does doing for
from had has have how i if in into is it its may me might more most must my no of on once
or our out over same shall she should so some than that the their them then there these
they this those to too under up us very via was we were what when where which who whom
why will with would you your he his her him not about before after all any only also""".split())


def words(text):
    return {m.group().casefold() for m in TOKEN.finditer(text)
            if len(m.group()) >= 2 and m.group().casefold() not in STOP}


def json_write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def group(label, docs, units, kind):
    return dict(label=label, docs=list(docs), units=list(dict.fromkeys(units)), kind=kind)


def panel(corpus, groups, units, **notes):
    corpus.validate()
    source = corpus.documents
    rows = []
    for unit in units:
        if source[unit.document_id].text[unit.start:unit.end] != unit.text:
            raise ValueError(f"Span mismatch: {unit.id}")
        if KEY_MATERIAL.search(unit.text):
            raise ValueError("A source failed the private-material filter")
        rows.append(asdict(unit))
    lookup = {u["id"]: u["document_id"] for u in rows}
    if len(lookup) != len(rows):
        raise ValueError(f"{corpus.id}: nonunique evidence units")
    tasks = []
    for t in corpus.tasks:
        labels = groups[t.id]
        if not labels or any(not set(g["units"]) <= lookup.keys()
                             or not {lookup[i] for i in g["units"]} <= set(g["docs"]) for g in labels):
            raise ValueError(f"{t.id}: evidence points outside source")
        tasks.append(dict(id=t.id, question=t.question, groups=labels))
    return dict(id=corpus.id, units=rows, tasks=tasks, notes=notes)


def split_docs(corpus, *, turn=False):
    return {k: list(evidence_units(v, turn=turn)) for k, v in corpus.documents.items()}


def flat(units):
    return [u for doc_units in units.values() for u in doc_units]


def dolphin_panel():
    root = PROJECTS / "benchmarks/dolphinbench"
    corpus = next(dolphin(root, ("alex",)))
    units = split_docs(corpus, turn=True)
    facts = {str(f["id"]): f for f in yaml_file(root / "registry/personas/alex/facts.yaml")["facts"]}
    groups = {}
    unit_words = {u.id: words(u.text) for u in flat(units)}
    for t in corpus.tasks:
        groups[t.id] = []
        for g in t.evidence:
            fact = facts[g.label.split()[-1]]
            terms = words(fact["statement"])
            for doc in g.ids:
                scored = [(len(terms & unit_words[u.id]), u.id) for u in units[doc]]
                peak = max((s for s, _ in scored), default=0)
                matches = [uid for s, uid in scored if s == peak] if peak >= 2 else []
                groups[t.id].append(group(g.label, [doc], matches, "fact-turn-lexical-proxy"))
    return panel(corpus, groups, flat(units), source_scope="all Alex sessions",
                 unit_labels="highest content-token overlap with fact statement in each official source session, minimum two shared lookup terms")


def musique_panel():
    paths = list((HUB / "datasets--voidful--MuSiQue/snapshots").glob("*/musique_ans_v1.0_dev.jsonl"))
    corpus, answers = musique_eval80(paths[0])
    units = split_docs(corpus)
    groups = {}
    for t in corpus.tasks:
        groups[t.id] = []
        for g in t.evidence:
            doc, = g.ids
            target = answers.get((t.id, doc))
            match = r"(?<!\w)" + re.escape(target) + r"(?!\w)" if target else None
            hits = [u.id for u in units[doc] if match and re.search(match, u.text, re.I)]
            groups[t.id].append(group(g.label, [doc], hits, "hop-answer-literal-proxy"))
    # Use eight calibration rows from historical DEV20, retaining the full pool.
    fit = [t.id for t in corpus.tasks[:8]]
    eval_id_sha = sha256("".join(t.id + "\n" for t in corpus.tasks[20:]).encode()).hexdigest()
    if eval_id_sha != "51cb2e5dc7b8b40c3e0ca12e6ca22c5ad7238759b4c014df2780bb07bb895cf4":
        raise ValueError("MuSiQue evaluation IDs differ from historical EVAL80")
    corpus.tasks = corpus.tasks[:8] + corpus.tasks[20:]
    fit_docs = {d for t in corpus.tasks if t.id in fit for g in groups[t.id] for d in g["docs"]}
    # Stop any calibration evidence source appearing as a scored positive for the head arms.
    overlap = [t.id for t in corpus.tasks if t.id not in fit and
               any(set(g["docs"]) & fit_docs for g in groups[t.id])]
    return panel(corpus, groups, flat(units), fit=fit, overlap=overlap,
                 source_scope="union of all 20 paragraphs from the first 100 answerable dev examples with exact title+text deduplication",
                 unit_labels="literal official hop answer inside official supporting paragraphs")


def norm(text):
    return " ".join(m.group().casefold() for m in TOKEN.finditer(text))


def loong_panel():
    corpus = next(loong(PROJECTS / "agent-bench/benchmarks/data/loong",
                        select=lambda r: r["type"] == "paper" and r["language"] == "en" and r["set"] == 1 and bool(r["question"].strip()),
                        limit=8, question_only=True))
    units = split_docs(corpus)
    titles = {key: norm(doc.title) for key, doc in corpus.documents.items()}
    unit_names = {key: [(u, norm(u.text)) for u in vals] for key, vals in units.items()}
    groups = {}
    for t in corpus.tasks:
        docs = t.evidence[0].ids
        query_title = norm(t.question)
        subject = [key for key in docs if titles[key] == query_title]
        if len(subject) != 1:
            raise ValueError(f"{t.id}: ambiguous paper subject")
        t_question = t.question
        from dataclasses import replace
        i = len(groups)
        corpus.tasks[i] = replace(t, question="Find references and incoming citations for " + t_question)
        groups[t.id] = []
        for relation in ("Reference", "Citation"):
            for name in t.gold[relation]:
                target = norm(name)
                peers = [d for d in docs if titles[d] == target]
                if len(peers) != 1:
                    raise ValueError(f"{t.id}: missing citation endpoint")
                citing, cited = (subject[0], peers[0]) if relation == "Reference" else (peers[0], subject[0])
                hits = [u.id for u, s in unit_names[citing] if titles[cited] in s and s != titles[cited]]
                groups[t.id].append(group(relation + " citation line", [citing], hits, "cited-title-literal"))
        groups[t.id].extend(group("labelled instance document", [d], [], "document-only") for d in docs)
    return panel(corpus, groups, flat(units),
                 source_scope="pooled first eight English paper-domain Set 1 instances with nonblank subject",
                 unit_labels="literal cited title in the gold relation's citing paper; title fragments are unlocated")


def icici_panel():
    from schema import Corpus, Task
    from loaders import GROUNDING

    questions, manifest = icici_rehearsal(ICICI, PROJECTS / "icici-demo-corpus/research/DEMO_QUESTIONS.md")
    rules = json.loads((HERE / "icici_rules.json").read_text(encoding="utf-8"))
    required = {d for entries in rules.values() for d, _ in entries}
    eligible = [r for r in manifest.values() if r.get("text_path") and allowed(ICICI / r["text_path"])]
    sides = [
        sorted((r for r in eligible if r["source"] == origin and r["doc_id"] not in required),
               key=lambda r: sha256(("atlas-space-d2:" + r["doc_id"]).encode()).digest())[:n]
        for origin, n in [("internal", 48), ("rbi", 48)]
    ]
    rows = [manifest[d] for d in sorted(required)] + [r for side in sides for r in side]
    docs = {r["doc_id"]: icici_document(ICICI, r) for r in rows}
    corpus = Corpus("icici/rehearsal", docs, [])
    units = split_docs(corpus)
    groups, misses = {}, []
    for number, entries in sorted(rules.items(), key=lambda v: int(v[0])):
        question = questions[int(number)]
        if number == "7":
            question = "What documents are needed for a customer name change for a sole proprietorship?"
        if number == "17":
            question = questions[16] + " " + question
        labels = []
        for d, pattern in entries:
            hits = [u.id for u in units[d] if re.search(pattern, u.text, re.I)]
            if not hits:
                misses.append([number, d, pattern])
            labels.append(group(pattern, [d], hits, "curated-regex-anchor"))
        groups[number] = labels
        corpus.tasks.append(Task(number, question, (), GROUNDING))
    return panel(corpus, groups, flat(units), missing_anchors=misses,
                 absent_question_numbers=sorted(set(questions) - {int(i) for i in rules}),
                 source_scope="curated source texts plus 48 synthetic and 48 RBI hash-sampled distractor documents",
                 unit_labels="preselected lexical anchors in the named source; partial label coverage")


def full_icici_size():
    _, manifest = icici_rehearsal(ICICI, PROJECTS / "icici-demo-corpus/research/DEMO_QUESTIONS.md")
    counts = defaultdict(int)
    for row in manifest.values():
        counts["manifest_rows"] += 1
        if not row.get("text_path") or not allowed(ICICI / row["text_path"]):
            counts["excluded_or_no_text"] += 1
            continue
        try:
            doc = icici_document(ICICI, row)
        except (FileNotFoundError, UnicodeError):
            counts["missing_or_undecodable"] += 1
            continue
        if KEY_MATERIAL.search(doc.text):
            counts["excluded_key_material"] += 1
            continue
        counts["documents"] += 1
        counts["chars"] += len(doc.text)
        counts["units"] += sum(1 for _ in evidence_units(doc))
    return counts


if __name__ == "__main__":
    import psutil

    if psutil.virtual_memory().used + 3e9 > 50e9:
        raise SystemExit("Host RAM admission refused")
    for builder in (dolphin_panel, musique_panel, loong_panel, icici_panel):
        built = builder()
        path = OUT / (built["id"].replace("/", "_") + ".json")
        print(built["id"], len(built["units"]), len(built["tasks"]), built["notes"], flush=True)
        json_write(path, built)
    json_write(OUT / "icici-full-size.json", full_icici_size())

