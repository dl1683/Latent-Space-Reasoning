"""Adapters for the local Atlas development sets."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json
import re

from schema import Corpus, Document, Evidence, KEY_MATERIAL, Task, allowed, checked, read, walk


PERSONAS = ("alex", "morgan", "riley")
AD_HOC_REFS = {
    "gemini-cli": "gemini-cli-agent-tooling",
    "latent-space": "latent-space-reasoning-spend-gate",
    "mapu": "mapu-recall-fix-memory-control-plane",
}
GROUNDING = ("Assess factual accuracy, coverage of the request, and whether cited source "
             "documents support consequential claims. Accept any valid framing. Reward "
             "well-scoped uncertainty where the source is incomplete.")


def json_file(path: Path):
    return json.loads(read(path))


def json_lines(path: Path):
    with checked(path).open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def yaml_file(path: Path):
    import yaml

    # The released registry contains unquoted zero-prefixed session IDs.
    return yaml.load(read(path), Loader=getattr(yaml, "CBaseLoader", yaml.BaseLoader))


def dolphin(root: Path, personas=PERSONAS):
    for persona in personas:
        registry = root / "registry" / "personas" / persona
        sessions = yaml_file(registry / "life_sim.yaml")["sessions"]
        documents = {}
        for s in sessions:
            sid = str(s["id"]).zfill(6)
            turns = [m if isinstance(m, str) else str(m.get("content", "")) for m in s["messages"]]
            text = "\n".join(turns)
            if text.strip():
                start, spans = 0, []
                for turn in turns:
                    spans.append((start, start + len(turn)))
                    start += len(turn) + 1
                documents[sid] = Document(sid, text, f"registry/personas/{persona}/life_sim.yaml#{sid}",
                                           s.get("narrative_date", ""), tuple(spans))
        facts = {str(f["id"]): f for f in yaml_file(registry / "facts.yaml")["facts"]}
        tasks = []
        for i in range(1, 201):
            t = yaml_file(root / "tests" / persona / f"{i:03}.yaml")
            entries = [facts[str(n)] for n in t["load_bearing_facts"]]
            groups = tuple(Evidence(f"fact {f['id']}",
                                    tuple(dict.fromkeys(str(s).zfill(6) for s in f["source_session_ids"])))
                           for f in entries)
            checks = t["grade"].get("config", {}).get("assertions", [])
            criteria = [a["criterion"] for a in checks if a.get("criterion")]
            rubric = ("Assess the source-grounded content of the requested reply or action. "
                      "A draft or action description is sufficient. Ignore runtime tool receipts. "
                      "Use relevant source facts and satisfy the content checks that apply.\n"
                      + "\n".join(criteria + [f["statement"] for f in entries]))
            tasks.append(Task(f"{persona}/{i:03}", t["test"], groups, rubric,
                              external_judge_ok=True,
                              tags=tuple(t.get("expected_tool_calls", []))))
        yield Corpus(f"dolphin/{persona}", documents, tasks)


def loong(root: Path, *, select=None, limit=None, question_only=False):
    domains = {}
    admitted = 0
    for line_number, row in enumerate(json_lines(root / "loong.jsonl"), 1):
        if select is not None and not select(row):
            continue
        if limit is not None and admitted >= limit:
            break
        admitted += 1
        domain = row["type"]
        corpus = domains.setdefault(domain, Corpus(f"loong/{domain}", {}, []))
        ids = []
        for doc_index, body in enumerate(row["doc"]):
            key = hashlib.sha256(body.encode()).hexdigest()
            if key not in corpus.documents:
                corpus.documents[key] = Document(key, body, f"loong.jsonl#row-{line_number}/doc/{doc_index}",
                                                 body.split("\n", 1)[0][:160])
            ids.append(key)
        gold = row["answer"]
        rubric = (GROUNDING + "\nCheck every required item, relationship and calculation "
                  "against the supplied answer facts. Equivalent format and reasoning are valid.")
        question = row["question"] if question_only else f"{row['instruction']}\n\n{row['question']}"
        corpus.tasks.append(Task(row["id"], question,
                                 (Evidence("instance documents", tuple(dict.fromkeys(ids))),),
                                 rubric, gold=gold, tags=(row["language"], f"level-{row['level']}")))
    yield from sorted(domains.values(), key=lambda c: c.id)


def pdf_text(path: Path, root: Path) -> str:
    import fitz

    with fitz.open(checked(path, root)) as pdf:
        return "\n".join(page.get_text(sort=True) for page in pdf)


def admit(documents, path: Path, root: Path, *, doc_id=None, title=None) -> None:
    key = doc_id or path.relative_to(root).as_posix()
    body = pdf_text(path, root) if path.suffix.casefold() == ".pdf" else read(path, root)
    if not body.strip() or KEY_MATERIAL.search(body):
        return
    doc = Document(key, body, path.relative_to(root).as_posix(), title or path.stem)
    if key in documents and documents[key].text != body:
        raise ValueError(f"Conflicting copies of {key}")
    documents[key] = doc


def filings(root: Path):
    directory = checked(root / "filings", root)
    records = csv.DictReader(read(directory / "index.csv", root).splitlines())
    forms = {"10-K", "10-Q", "8-K", "DEF 14A", "424B4", "S-1", "S-1/A", "ARS"}
    by_accession = {r["accession"]: r for r in records if r["form"] in forms}
    docs, meta = {}, {}
    for path in walk(directory, {".pdf"}):
        rel = path.relative_to(directory)
        if rel.parts[0] == "sec":
            row = by_accession.get(path.stem[11:])
            if not row:
                continue
            title = f"{row['form']} filed {row['filingDate']} report date {row['reportDate']} {row['primaryDoc']}"
        elif rel.parts[0] == "ir":
            row = {}
            title = path.stem.replace("-", " ").replace("_", " ")
        else:
            continue
        key = rel.as_posix()
        admit(docs, path, root, doc_id=key, title=title)
        if key in docs:
            meta[key] = row
    return docs, meta


def gold_sections(path: Path):
    parts = re.split(r"(?m)^## (\d+)\. ", read(path))
    return {int(parts[i]): parts[i + 1].strip() for i in range(1, len(parts), 2)}


def ad_hoc(projects: Path, animations: Path | None = None):
    root = projects / "ant-irys" / "results"
    base = root / "smoke_v3" / "ad_hoc"
    by_domain = defaultdict(list)
    for row in json_file(base / "manifest.json")["tasks"]:
        source, task_id = row["task_id"].split("/")
        by_domain[source].append((task_id, json_file(base / "tasks" / source / task_id / "task.json")))
    for domain, rows in sorted(by_domain.items()):
        docs, sections, meta, originals = {}, {}, {}, {}
        if domain in AD_HOC_REFS:
            for _, task_id, task in safe_task_folders(base / "tasks" / domain):
                folder = task_id / "source_documents"
                for path in walk(folder, {".md", ".txt", ".json"}):
                    admit(docs, path, folder, doc_id=path.name)
            sections = gold_sections(root / "ad_hoc_repo_eval" / "tasks" / AD_HOC_REFS[domain] / "gold_standard.md")
        elif domain == "animations":
            folder = animations or Path(rows[0][1]["docs_path"])
            for path in walk(folder, {".pdf"}):
                admit(docs, path, folder, doc_id=path.relative_to(folder).as_posix(),
                      title=re.sub(r"^\d+-", "", path.stem).replace("-", " "))
        else:
            folder = projects / {"datadog": "Data Dog", "servicenow": "ServiceNow"}[domain]
            docs, meta = filings(folder)
            originals = {str(x["id"]): x for x in json_file(folder / "questions.json")}
        by_name = defaultdict(list)
        for doc in docs.values():
            by_name[Path(doc.id).name.casefold()].append(doc.id)
        tasks = []
        for task_id, task in rows:
            task_meta = task["metadata"]
            original = originals.get(str(task_meta["question_id"]))
            if originals and original is None:
                raise ValueError(f"{domain}/{task_id}: task missing from source question bank")
            requirements = (original or task_meta)["requires_documents"]
            if original and (original["question"] != task["instructions"]
                             or requirements != task_meta["requires_documents"]):
                raise ValueError(f"{domain}/{task_id}: source and smoke task disagree")
            groups = []
            for label in requirements:
                if meta:
                    groups.extend(filing_evidence(domain, label, docs, meta))
                else:
                    ids = by_name[label.casefold()] if allowed(Path(label)) else []
                    groups.append(Evidence(label, tuple(ids), "any"))
            rubric = GROUNDING + "\nAddress the request's exact figures, units, comparisons, and qualifications where applicable."
            if sections:
                section = sections[int(task_meta["question_id"])]
                rubric += "\nUse these source-derived requirements as a checklist, accepting other supported findings:\n" + section
            tasks.append(Task(f"{domain}/{task_id}", task["instructions"], tuple(groups), rubric,
                              external_judge_ok=domain in {"datadog", "servicenow"},
                              tags=(task_meta.get("type", ""), task_meta.get("difficulty", ""))))
        yield Corpus(f"ad-hoc/{domain}", docs, tasks)


def safe_task_folders(root: Path):
    for path in sorted(checked(root).iterdir()):
        if not allowed(path) or not (path / "source_documents").is_dir():
            continue
        yield path.name, checked(path, root), None


def filing_evidence(domain, label, docs, meta):
    def group(key, matches):
        return Evidence(key, tuple(sorted(matches)), "any")

    date = re.search(r"\b\d{4}-\d{2}-\d{2}\b", label)
    form = re.search(r"\b(10-K|10-Q|DEF 14A|424B4)\b", label)
    if form:
        year = re.search(r"\b(?:FY)?(20\d\d)\b", label).group(1)
        return [group(label, [key for key, row in meta.items()
                              if row.get("form") == form.group(1)
                              and (row["filingDate"] == date.group() if date else
                                   (year is None or (row["reportDate"] if form.group(1) == "10-K" else
                                    row["filingDate"]).startswith(year)))])]
    if "Form 8-K" in label:
        return [group(label, [key for key, row in meta.items() if row.get("form") == "8-K"
                              and row["filingDate"] in {"2026-04-01", "2026-04-22"}])]
    rules = {
        "AWS partnership and competency IR press releases": {"partnership": r"strategic-partnership-aws",
                                                              "competencies": r"aws-security-networking-and-retail-competencies"},
        "Google Cloud partnership IR press releases": {"partnership": r"google-cloud-extend-strategic-partnership|expands-strategic-partnership-google-cloud"},
        "Microsoft Azure partnership IR press releases": {"partnership": r"microsoft-announce-strategic-partnership|partners-microsoft-azure-cloud"},
        "Oracle Cloud support IR press releases": {"support": r"expanded-support-oracle-cloud|availability-datadog-monitoring-oracle"},
        "Gartner and analyst-recognition IR press releases": {"recognition": r"gartner.*magic-quadrant"},
        "2025 Financial Analyst Day presentation": {"presentation": r"servicenow-financial-analyst-day-2025"},
        "2026 IR press release on Moveworks and Autonomous Workforce": {"launch": r"launches-Autonomous-Workforce.*Moveworks"},
        "2026 IR press release on completing the Armis acquisition": {"close": r"completes-Armis-acquisition"},
        "2026 IR press release on Autonomous Security and Risk": {"launch": r"launches-Autonomous-Security--Risk"},
        "2026 IR press release on AI Control Tower": {"launch": r"expands-AI-Control-Tower"},
        "2026 IR press release on Autonomous Workforce and Moveworks": {"launch": r"launches-Autonomous-Workforce.*Moveworks"},
        "2026 IR press releases on OpenAI, Google Cloud, Microsoft, NVIDIA, and Anthropic partnerships": {
            "OpenAI": r"and-OpenAI-collaborate", "Google Cloud": r"and-Google-Cloud-unite",
            "Microsoft": r"governance-through-deeper-integration-with-Microsoft",
            "NVIDIA": r"governance.*with-NVIDIA", "Anthropic": r"and-Anthropic-partner"},
        "Q4 FY2025 earnings release and investor presentation": {
            "release": r"news-releases/.*Reports-Fourth-Quarter-and-Full-Year-2025",
            "presentation": r"documents/.*2025_q4_.*(?:investor|presentation|Reports-Fourth-Quarter)"},
        "2026 IR press releases on AI partnerships and product launches": {
            "partnership": r"2026_.*(?:and-OpenAI-collaborate|and-Google-Cloud-unite|and-Anthropic-partner)",
            "product launch": r"2026_.*(?:expands-AI-Control-Tower|launches-Autonomous-Workforce)"},
    }
    if label not in rules:
        raise ValueError(f"{domain}: uncurated filing label {label}")
    return [group(f"{label} — {sub}", [key for key in docs if key.startswith("ir/")
                                       and re.search(pattern, key, re.I)])
            for sub, pattern in rules[label].items()]



MUSIQUE_DEV_SHA256 = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"


def musique_eval80(path: Path):
    """Source pool of the historical DEV20/EVAL80 panel."""
    source = checked(path)
    if hashlib.sha256(source.read_bytes()).hexdigest() != MUSIQUE_DEV_SHA256:
        raise ValueError("Unexpected MuSiQue development snapshot")
    from itertools import islice

    rows = islice((r for r in json_lines(source) if r["id"].startswith("2hop")), 100)
    corpus = Corpus("musique/eval80", {}, [])
    hops = {}
    for row in rows:
        ids = {}
        paragraphs = {p["idx"]: p for p in row["paragraphs"]}
        if len(paragraphs) != len(row["paragraphs"]):
            raise ValueError(f"{row['id']}: duplicate paragraph index")
        for p in paragraphs.values():
            body = p["paragraph_text"]
            title = p["title"]
            key = hashlib.sha256((title + "\n" + body).encode()).hexdigest()
            ids[p["idx"]] = key
            corpus.documents.setdefault(key, Document(
                key, body, f"{path.name}#{row['id']}/paragraphs/{p['idx']}/paragraph_text", title))
        groups = tuple(Evidence(f"support paragraph {i}", (ids[i],))
                       for i in ids if paragraphs[i]["is_supporting"])
        for hop in row["question_decomposition"]:
            hops[row["id"], ids[hop["paragraph_support_idx"]]] = hop["answer"]
        if len(groups) != 2:
            raise ValueError(f"{row['id']}: expected two supports")
        corpus.tasks.append(Task(row["id"], row["question"], groups, GROUNDING))
    if len(corpus.tasks) != 100:
        raise ValueError("Incomplete MuSiQue panel")
    return corpus, hops


def icici_rehearsal(root: Path, questions: Path):
    """Expose the published rehearsal prompts and manifest separately."""
    rows = {}
    for line in read(questions).splitlines():
        match = re.fullmatch(r"\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|.*", line)
        if match:
            number, prompt = match.groups()
            rows[int(number)] = prompt.replace("**", "")
    if set(rows) != set(range(1, 32)):
        raise ValueError("Unexpected rehearsal question bank")
    return rows, {r["doc_id"]: r for r in json_lines(root / "manifest.jsonl")}


def icici_document(root: Path, row):
    source = checked(root / row["text_path"], root)
    return Document(row["doc_id"], source.read_bytes().decode("utf-8-sig"),
                    source.relative_to(root.resolve()).as_posix(), row["title"])

