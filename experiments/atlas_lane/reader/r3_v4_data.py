"""Version 4 source custody and reader labels (Round 5 amendment)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

import r2_contract as c
import round2_data as r2
import smoke
from build_panels import HUB, PROJECTS
from loaders import dolphin, json_lines
from schema import Document, KEY_MATERIAL, evidence_units
from r3_data import (AllNearIndex, HEAD_FLOOR, HEAD_FLOOR_PER_SCALE,
                     MIN_QUERIES, PRIOR, SPLIT_V2, WORLD_SLOTS, World, atlas_stats,
                     build_world, claim_world, fragments, head_eligible, kmeans_atlas,
                     official_rows, rebind_task, short_repeats, window)

OUT = smoke.DATA / "reader/round3"
SPLIT = OUT / "r3_split_v4.json"
AUDIT = OUT / "r3_split_audit_v4.json"
SOURCE_LEDGER = OUT / "r3_legacy_sources_v4.json"
PERSONAS = PROJECTS / "benchmarks/dolphinbench"
LEGACY_RECEIPT = c.ROOT / "wsp/TRAIN_D2_V4_RECEIPT.json"
LEGACY_INPUTS = (r2.OFFICIAL, r2.OLD, LEGACY_RECEIPT,
                 *(PERSONAS / f"registry/personas/{p}/{f}"
                   for p in ("morgan", "riley") for f in ("facts.yaml", "life_sim.yaml")))
NOMIC = HUB / ("models--nomic-ai--nomic-embed-text-v1.5/snapshots/"
               "e9b6763023c676ca8431644204f50c2b100d9aab")


def legacy_sig(text):
    # WSP used whitespace-normalized Unicode, preserving punctuation in its document IDs.
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return sha256(normalized.encode()).hexdigest()


def legacy_sources(worlds):
    """Rebind each admitted ID and unit; retain every official occurrence of a MuSiQue ID."""
    by_name = {w["name"]: w for w in worlds}
    if set(by_name) != {"musique_train", "dolphin_morgan", "dolphin_riley"} or len(worlds) != 3:
        raise ValueError("Legacy WSP world roster drift")
    for w in worlds:
        list(zip(w["docs"], w["units"], strict=True))
    wanted = set(by_name["musique_train"]["docs"])
    found = defaultdict(list)
    for row in json_lines(r2.OFFICIAL):
        for p in row["paragraphs"]:
            uid = legacy_sig(p["title"] + "\n" + p["paragraph_text"])
            if uid in wanted:
                rec = r2.paragraph_record(row, p)
                found[uid].append(Document(uid, rec["text"], rec["origin"], rec["title"]))
    resolved = {"musique_train": found}
    for persona in ("morgan", "riley"):
        corpus = next(dolphin(PERSONAS, (persona,)))
        resolved[f"dolphin_{persona}"] = {doc.id: [doc] for doc in corpus.documents.values()}
    for name, world in by_name.items():
        admitted = defaultdict(set)
        for uid, text in zip(world["docs"], world["units"], strict=True):
            admitted[uid].add(legacy_sig(text))
        for uid, units in sorted(admitted.items()):
            docs = resolved[name].get(uid)
            if not docs:
                raise ValueError(f"Unresolved legacy source {name}/{uid}")
            possible = {legacy_sig(u.text) for doc in docs
                        for u in evidence_units(doc, turn=name.startswith("dolphin_"))}
            if not units <= possible:
                raise ValueError(f"Legacy units do not rebind to {name}/{uid}")
            for doc in sorted(docs, key=lambda d: (d.source, d.title, d.text)):
                yield dict(world=name, id=uid, text=doc.text, origin=doc.source,
                           title=doc.title, family=r2.article_family(doc.title))


def source_ledger():
    old = smoke.read_json(r2.OLD)
    frozen = smoke.read_json(LEGACY_RECEIPT)
    if old["receipt"] != frozen or set(frozen["train_sha256"]) != {str(p) for p in LEGACY_INPUTS
                                                                 if p not in (r2.OLD, LEGACY_RECEIPT)}:
        raise ValueError("Legacy WSP inputs differ from the original training receipt")
    for path, digest in frozen["train_sha256"].items():
        smoke.check_hash(Path(path), digest)
    sources = list(legacy_sources(old["worlds"]))
    return dict(inputs={str(p): smoke.digest(p) for p in LEGACY_INPUTS},
                ids=dict(Counter(name for name, _ in {(s["world"], s["id"]) for s in sources})),
                sources=sources)


class PriorScreen:
    def __init__(self, sources):
        self.units, self.frags, self.titles, self.prompts = (r2.NearIndex() for _ in range(4))
        self.families, self.origins, self.tasks = set(), set(), set()
        for path in PRIOR:
            for world in smoke.read_json(path)["worlds"]:
                for u in world["units"]:
                    self.add_source(u)
                self.add_tasks(world)
        for record in sources:
            self.add_source(record)
        for world in smoke.read_json(r2.OLD)["worlds"]:
            for text in world["units"]:
                self.units.add(text)
            self.add_tasks(world)

    def add_tasks(self, world):
        for task in world["tasks"]:
            self.prompts.add(task["question"])
            self.tasks.update(r2.task_family(task["id"]))

    def add_source(self, record):
        self.units.add(record["text"])
        for text in fragments(record["id"], record["text"], record["origin"], record["title"]):
            self.frags.add(text)
        family = r2.article_family(record["title"])
        if family:
            self.families.add(family)
            self.titles.add(family)
        self.origins.add(record["origin"])

    def passage(self, record, frags):
        family = r2.article_family(record["title"])
        return bool(family in self.families or record["family"] in self.families
                    or self.titles.match(family) or record["origin"] in self.origins
                    or self.units.match(record["text"])
                    or any(self.units.match(f) or self.frags.match(f) for f in frags))

    def prompt(self, question, families):
        return bool(families & self.tasks or self.prompts.match(question))


class Screens:
    def __init__(self, sources):
        (self.eval_units, self.eval_bodies, self.eval_prompts, _,
         self.eval_tasks, self.eval_origins) = r2.panel_exclusions()
        self.eval_titles = r2.NearIndex(r2.article_family(s["title"])
                                       for name in smoke.PANELS
                                       for s in smoke.read_json(smoke.D2 / f"{name}.json")["sources"].values())
        self.prior = PriorScreen(sources)
        self.docs, self.frags, self.titles, self.prompts = (AllNearIndex() for _ in range(4))
        self.family_owner, self.task_owner = {}, {}

    def prompt_conflict(self, question, families, owner, split):
        return bool(families & self.eval_tasks or any(self.task_owner.get(f, owner) != owner for f in families)
                    or self.eval_prompts.match(question) or self.prompts.other_owner(question, owner)
                    or KEY_MATERIAL.search(question)
                    or (split == "dev" and self.prior.prompt(question, families)))

    def passage_conflict(self, record, owner, split):
        text, family = record["text"], record["family"]
        frags = fragments(record["id"], text, record["origin"], record["title"])
        return (not family or not r2.canonical(text) or KEY_MATERIAL.search(text)
                or self.family_owner.get(r2.key(family), owner) != owner
                or self.docs.other_owner(text, owner) or self.titles.other_owner(family, owner)
                or any(self.frags.other_owner(f, owner) for f in frags)
                or self.eval_units.match(text) or self.eval_bodies.match(text) or self.eval_titles.match(family)
                or any(self.eval_units.match(f) for f in frags) or record["origin"] in self.eval_origins
                or (split == "dev" and self.prior.passage(record, frags)))

    def claim(self, record, owner):
        self.docs.add(record["text"], owner)
        self.titles.add(record["family"], owner)
        for f in fragments(record["id"], record["text"], record["origin"], record["title"]):
            self.frags.add(f, owner)
        self.family_owner[r2.key(record["family"])] = owner


def prepare_dev(base=SPLIT_V2, split=SPLIT, audit=AUDIT, ledger=SOURCE_LEDGER):
    """Keep the v2 TRAIN worlds byte-for-byte and rebuild DEV under the full prior screen."""
    if any(p.exists() for p in (split, audit, ledger)):
        raise FileExistsError("Use fresh paths for a revised round-3 split")
    prior = smoke.read_json(base)
    train = [w for w in prior["worlds"] if w["split"] == "train"]
    sources = source_ledger()
    screens, counters, used = Screens(sources["sources"]), Counter(), set()
    for w in train:
        claim_world(screens, w, used)
    rows = sorted((r for r in json_lines(r2.OFFICIAL) if r["id"].startswith("2hop__")),
                  key=lambda r: r2.key("r3-split", r["id"]))
    dev = []
    for i, slots in enumerate(WORLD_SLOTS):
        world = build_world(World(f"r3-dev-{i}", "dev", slots), rows, screens, counters, used)
        dev.append(world)
        print(world["name"], len(world["units"]), len(world["tasks"]), flush=True)
    worlds = dev + train
    smoke.write_json(split, dict(worlds=worlds, procedure="round3 v4: v2 TRAIN kept; DEV rebuilt using rebound legacy source families",
                                 train_from=str(base), train_from_sha256=smoke.digest(base)))
    smoke.write_json(ledger, sources)
    raw = (*LEGACY_INPUTS, base, ledger, *PRIOR, *(smoke.D2 / f"{n}.json" for n in smoke.PANELS))
    eligible = Counter(w["regions"] for w in train for t in w["tasks"] if head_eligible(t))
    smoke.write_json(audit, dict(split_sha256=smoke.digest(split), raw_sha256={str(p): smoke.digest(p) for p in raw},
                                 family_owner=screens.family_owner, task_owner=screens.task_owner,
                                 counters=dict(counters), head_eligible=dict(eligible)))
    return verify(split, audit, ledger)


class HeadLabels:
    """Index paragraph membership once per world and rebind each task's distractors."""

    def __init__(self, world, rows):
        self.units = world["units"]
        self.rows = rows
        self.members = {}
        canon = {r2.canonical(u["text"]): i for i, u in enumerate(self.units)}
        self.unit_index = {u["id"]: i for i, u in enumerate(self.units)}
        for p in world["paragraphs"]:
            self.members[p["id"]] = {canon[c] for u in evidence_units(
                Document(p["id"], p["text"], p["origin"], p["title"]))
                if (c := r2.canonical(u.text)) in canon}

    def labels(self, task, assign):
        row = self.rows[task["id"]]
        support_ids = {n["paragraph"] for n in task["needs"]}
        support = set().union(*(self.members[pid] for pid in support_ids))
        # The official task gives membership even if an earlier task first admitted the
        # paragraph or every sentence in it was deduplicated to another paragraph.
        distract = {self.unit_index[uid] for uid in task["distractor_units"]}
        for p in row["paragraphs"]:
            if not p["is_supporting"]:
                pid = r2.paragraph_record(row, p)["id"]
                if pid not in support_ids:
                    distract.update(self.members.get(pid, ()))
        answers, mention = set(), set()
        for n in task["needs"]:
            pattern = re.compile(r"(?<!\w)" + re.escape(n["answer"]) + r"(?!\w)", re.I)
            answers.update(i for i in self.members[n["paragraph"]]
                           if pattern.search(self.units[i]["text"]))
            mention.update(i for i, u in enumerate(self.units) if i not in support and pattern.search(u["text"]))
        pos = {int(assign[i]) for i in answers}
        touched = {int(assign[i]) for i in support | mention}
        neg = {int(assign[i]) for i in distract - support} - touched
        return pos, neg, touched - pos


def head_labels(world, task, assign, index=None):
    if index is None:
        index = HeadLabels(world, official_rows({task["id"]}))
    return index.labels(task, assign)


def verify(split=SPLIT, audit=AUDIT, ledger=SOURCE_LEDGER):
    """Rebuild every screen from scratch; no state from prepare() is trusted."""
    receipt = smoke.read_json(audit)
    smoke.check_hash(split, receipt["split_sha256"])
    for path, digest in receipt["raw_sha256"].items():
        smoke.check_hash(path, digest)
    blob = smoke.read_json(split)
    wanted = {p["origin"].split("#", 1)[1].split("/", 1)[0] for w in blob["worlds"] for p in w["paragraphs"]}
    wanted |= {t["id"] for w in blob["worlds"] for t in w["tasks"]}
    rows = official_rows(wanted)
    official = {rid: {p["idx"]: p for p in row["paragraphs"]} for rid, row in rows.items()}
    rebound = source_ledger()
    if smoke.read_json(ledger) != rebound:
        raise ValueError("Legacy source ledger differs from the official sources")
    screens = Screens(rebound["sources"])
    legacy_families = {r["family"] for r in rebound["sources"] if r["family"]}
    dev_families = {r2.article_family(p["title"]) for w in blob["worlds"] if w["split"] == "dev"
                    for p in w["paragraphs"]}
    if dev_families & legacy_families:
        raise ValueError("DEV contains a rebound legacy article family")
    train = [w for w in blob["worlds"] if w["split"] == "train"]
    if train != [w for w in smoke.read_json(SPLIT_V2)["worlds"] if w["split"] == "train"]:
        raise ValueError("The v2 TRAIN worlds changed")
    docs, frags, titles, prompts = (AllNearIndex() for _ in range(4))
    task_owner, family_owner = {}, {}
    for w in blob["worlds"]:
        owner = w["name"]
        lo, hi = window(w["regions"])
        ids = [u["id"] for u in w["units"]]
        canon = [r2.canonical(u["text"]) for u in w["units"]]
        if len(set(ids)) != len(ids) or len(set(canon)) != len(canon) or not lo <= len(ids) <= hi:
            raise ValueError(f"{owner}: unit roster or window drift")
        if len(w["tasks"]) < MIN_QUERIES[w["split"]]:
            raise ValueError(f"{owner}: too few queries")
        by_paragraph = defaultdict(list)
        for u in w["units"]:
            by_paragraph[u["paragraph"]].append(u)
        for p in w["paragraphs"]:
            row_id, rest = p["origin"].split("#", 1)[1].split("/paragraphs/")
            source = official[row_id][int(rest)]
            if (source["paragraph_text"] != p["text"] or source["title"] != p["title"]
                    or sha256(p["text"].encode()).hexdigest() != p["byte_sha256"]):
                raise ValueError(f"{owner}: paragraph does not rebind to its official row")
            for u in by_paragraph[p["id"]]:
                if p["text"][u["start"]:u["end"]] != u["text"]:
                    raise ValueError("Unit span drift")
            if family_owner.setdefault(r2.key(p["family"]), owner) != owner:
                raise ValueError("Article family in two worlds")
            if screens.passage_conflict(p, owner, w["split"]):   # eval + prior screens only (indexes empty)
                raise ValueError(f"{owner}: evaluation or prior-split overlap in {p['origin']}")
            docs.add(p["text"], owner)
            titles.add(p["family"], owner)
            for f in fragments(p["id"], p["text"], p["origin"], p["title"]):
                frags.add(f, owner)
        known = set(ids)
        paragraph_ids = {p["id"] for p in w["paragraphs"]}
        for t in w["tasks"]:
            fams = set(t["family"])
            if any(task_owner.setdefault(f, owner) != owner for f in fams):
                raise ValueError("Task family in two worlds")
            if screens.prompt_conflict(t["question"], fams, owner, w["split"]):
                raise ValueError(f"{owner}: prompt overlaps evaluation or prior split")
            prompts.add(t["question"], owner)
            if (not all(set(n["units"]) <= known and set(n["answer_units"]) <= set(n["units"]) for n in t["needs"])
                    or not set(t["distractor_units"]) <= known):
                raise ValueError("Task label escaped its world")
            rebind_task(t, rows[t["id"]], by_paragraph, paragraph_ids)
        orphans = {u["paragraph"] for u in w["units"]} - {p["id"] for p in w["paragraphs"]}
        if orphans:
            raise ValueError(f"{owner}: units without a paragraph record")
    conflicts = Counter()
    for w in blob["worlds"]:
        owner = w["name"]
        for p in w["paragraphs"]:
            conflicts["paragraph"] += docs.other_owner(p["text"], owner)
            conflicts["title"] += titles.other_owner(p["family"], owner)
            conflicts["fragment"] += sum(frags.other_owner(f, owner)
                                         for f in fragments(p["id"], p["text"], p["origin"], p["title"]))
        conflicts["prompt"] += sum(prompts.other_owner(t["question"], owner) for t in w["tasks"])
    if sum(conflicts.values()):
        raise ValueError(f"Cross-world near-duplicates: {dict(conflicts)}")
    if family_owner != receipt["family_owner"] or task_owner != receipt["task_owner"]:
        raise ValueError("Ownership audit differs from the rebuilt audit")
    return dict(receipt, legacy_ids=rebound["ids"], legacy_dev_family_overlap=0, verified_conflicts=dict(conflicts), short_exact_repeats=short_repeats(blob, screens.prior),
                worlds={w["name"]: dict(units=len(w["units"]), tasks=len(w["tasks"]),
                                        head_eligible=sum(map(head_eligible, w["tasks"])))
                        for w in blob["worlds"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare-dev", "verify"))
    action = {"prepare-dev": prepare_dev, "verify": verify}[parser.parse_args().stage]
    summary = {}
    from r3_v4_jobs import cpu_guard
    cpu_guard(lambda: summary.update(action()))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("family_owner", "task_owner")}, indent=1))
