"""Round 3 TRAIN/DEV unit banks built with the SMOKE procedure at SMOKE sizes.

* Units: MuSiQue official TRAIN paragraphs split by the SMOKE unitizer
  (bench/schema.evidence_units, as build_panels.split_docs does for the MuSiQue panel).
* Size: 16 units per requested region, so ceil(units/16) equals 314, 336 or 1,275.
* Regions: smoke.build_one's MiniBatchKMeans call, byte-for-byte parameters (atlas stage).
* Screening: every near-duplicate candidate is checked for a different owner (fixes the
  round-2 first-match hole, codex R2-3 / agy B6 / opus NB-3); verify() rebuilds the whole
  cross-owner audit from scratch and rebinds every paragraph to its official row.
* Queries: MuSiQue questions are used as witness-selection queries only. Stage A's
  objective is label-free; official support flags are used only for the closed-form K2
  head and are never an evaluation label.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import re

import numpy as np

import r2_contract as c
import round2_data as r2
import smoke
from loaders import json_lines
from schema import Document, KEY_MATERIAL, evidence_units

OUT = smoke.DATA / "reader/round3"
SPLIT_V2 = OUT / "r3_split.json"           # v2: TRAIN worlds are kept byte-for-byte from here
SPLIT = OUT / "r3_split_v3.json"           # v3: DEV rebuilt under the prior-family screen (codex R3-2)
AUDIT = OUT / "r3_split_audit_v3.json"
WORLD_SLOTS = r2.WORLD_SLOTS
UNITS_PER_REGION = 16
MIN_QUERIES = {"train": 64, "dev": 16}
MIN_DISTRACTORS = 4
HEAD_FLOOR, HEAD_FLOOR_PER_SCALE = 60, 16
FRAGMENT_WORDS = 8
PRIOR = (r2.TRAIN, r2.DEV)          # fitted/inspected in round 2: excluded from fresh DEV


def window(slots):
    return UNITS_PER_REGION * (slots - 1) + 1, UNITS_PER_REGION * slots


class AllNearIndex(r2.NearIndex):
    """NearIndex that returns EVERY qualifying candidate and remembers owners per digest."""

    def __init__(self):
        super().__init__()
        self.owners = defaultdict(set)

    def add(self, text, owner=None):
        super().add(text)
        self.owners[r2.key(r2.canonical(text))].add(owner)

    def matches(self, text):
        found = set()
        exact = r2.key(r2.canonical(text))
        if exact in self.values:
            found.add(exact)
        grams = r2.shingles(text)
        if len(grams) < 2:
            return found
        probe = sorted(grams, key=lambda g: (len(self.postings.get(g, ())), g))[:len(grams)//5+1]
        for candidate in {i for g in probe for i in self.postings.get(g, ())}:
            other = self.values[candidate]
            if 5 * min(len(grams), len(other)) < 4 * max(len(grams), len(other)):
                continue
            if 5 * len(grams & other) >= 4 * len(grams | other):
                found.add(candidate)
        return found

    def other_owner(self, text, owner):
        return any(self.owners[d] - {owner} for d in self.matches(text))


def fragments(uid, text, origin, title):
    return [u.text for u in evidence_units(Document(uid, text, origin, title))
            if len(r2.canonical(u.text).split()) >= FRAGMENT_WORDS]


class PriorScreen:
    """Everything fitted or inspected before round 3 (codex R3-2, agy NB1).

    Indexes, for round-2 TRAIN, the inspected round-2 DEV candidate and the legacy WSP
    worlds (Dolphin Morgan/Riley and MuSiQue): whole paragraph text, every >= 8-word
    constituent span, canonical article families (exact and near title aliases through
    r2.article_family, the same normaliser the candidates use), MuSiQue origins, prompts
    and task/hop families. Applied to DEV whole tasks AND filler paragraphs.
    """

    def __init__(self):
        self.units, self.frags, self.titles, self.prompts = (r2.NearIndex() for _ in range(4))
        self.families, self.origins, self.tasks = set(), set(), set()
        for path in PRIOR:
            for world in smoke.read_json(path)["worlds"]:
                for u in world["units"]:
                    self.add_text(u["id"], u["text"], u["origin"], u["title"])
                    family = r2.article_family(u["title"])
                    self.families.add(family)
                    self.titles.add(family)
                    self.origins.add(u["origin"])
                for t in world["tasks"]:
                    self.prompts.add(t["question"])
                    self.tasks.update(r2.task_family(t["id"]))
        for world in smoke.read_json(r2.OLD)["worlds"]:      # legacy WSP fit worlds (texts only)
            for text in world["units"]:
                self.add_text(r2.key(text), text, "legacy", "")
            for t in world["tasks"]:
                self.prompts.add(t["question"])
                self.tasks.update(r2.task_family(t["id"]))

    def add_text(self, uid, text, origin, title):
        self.units.add(text)
        for f in fragments(uid, text, origin, title):
            self.frags.add(f)

    def passage(self, record, frags):
        family = r2.article_family(record["title"])
        return bool(family in self.families or record["family"] in self.families
                    or self.titles.match(family) or record["origin"] in self.origins
                    or self.units.match(record["text"])
                    or any(self.units.match(f) or self.frags.match(f) for f in frags))

    def prompt(self, question, families):
        return bool(families & self.tasks or self.prompts.match(question))


class Screens:
    def __init__(self):
        (self.eval_units, self.eval_bodies, self.eval_prompts, self.eval_titles,
         self.eval_tasks, self.eval_origins) = r2.panel_exclusions()
        self.prior = PriorScreen()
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


class World:
    def __init__(self, name, split, slots):
        self.name, self.split, self.slots = name, split, slots
        self.units, self.paragraphs, self.tasks, self.seen_text = [], {}, [], set()
        self.lo, self.hi = window(slots)

    def unit_rows(self, record):
        rows, local = [], set()
        for u in evidence_units(Document(record["id"], record["text"], record["origin"], record["title"])):
            canon = r2.canonical(u.text)
            if not canon or canon in self.seen_text or canon in local or KEY_MATERIAL.search(u.text):
                continue
            local.add(canon)
            rows.append(dict(id=u.id, paragraph=record["id"], text=u.text, start=u.start, end=u.end))
        return rows

    def add_paragraph(self, record, rows):
        self.paragraphs[record["id"]] = record
        for row in rows:
            self.seen_text.add(r2.canonical(row["text"]))
            self.units.append(row)
        return [row["id"] for row in rows]


def answer_units(rows, answer):
    pattern = re.compile(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", re.I)
    return [row["id"] for row in rows if pattern.search(row["text"])]


def build_world(world, rows, screens, counters, used_rows):
    owner = world.name
    for row in rows:
        if row["id"] in used_rows:
            continue
        families, q = r2.task_family(row["id"]), row["question"]
        if screens.prompt_conflict(q, families, owner, world.split):
            counters[owner + "_excluded_prompt"] += 1
            continue
        paragraphs = {p["idx"]: p for p in row["paragraphs"]}
        support = {i for i, p in paragraphs.items() if p["is_supporting"]}
        hops = row["question_decomposition"]
        if (len(paragraphs) != len(row["paragraphs"]) or len(hops) != 2
                or {h["paragraph_support_idx"] for h in hops} != support
                or any(not r2.canonical(h["answer"]) for h in hops)):
            counters[owner + "_excluded_alignment"] += 1
            continue
        staged, ok = {}, True
        for idx, p in paragraphs.items():
            record = r2.paragraph_record(row, p)
            if record["id"] in world.paragraphs or any(r["id"] == record["id"] for r, _ in staged.values()):
                staged[idx] = (record, None)
            elif screens.passage_conflict(record, owner, world.split):
                if idx in support:
                    ok = False
                    break
                counters[owner + "_excluded_passage"] += 1
            else:
                staged[idx] = (record, world.unit_rows(record))
        distractors = [i for i in staged if i not in support]
        if not ok or len(distractors) < MIN_DISTRACTORS:
            counters[owner + "_excluded_task_passages"] += 1
            continue
        new_units = sum(len(rows_) for _, rows_ in staged.values() if rows_ is not None)
        if len(world.units) + new_units > world.hi:
            break
        unit_ids = {}
        for idx, (record, rows_) in staged.items():
            if rows_ is None:
                unit_ids[idx] = [u["id"] for u in world.units if u["paragraph"] == record["id"]]
            else:
                screens.claim(record, owner)
                # Re-filter: two new paragraphs of one task may share a sentence.
                unit_ids[idx] = world.add_paragraph(record, world.unit_rows(record))
        by_id = {u["id"]: u for u in world.units}
        needs = []
        for h in hops:
            ids = unit_ids[h["paragraph_support_idx"]]
            needs.append(dict(question=h["question"], answer=h["answer"],
                              paragraph=staged[h["paragraph_support_idx"]][0]["id"], units=ids,
                              answer_units=answer_units([by_id[i] for i in ids], h["answer"])))
        world.tasks.append(dict(id=row["id"], question=q, family=sorted(families), needs=needs,
                                distractor_units=sorted({u for i in distractors for u in unit_ids[i]})))
        screens.prompts.add(q, owner)
        screens.task_owner.update({f: owner for f in families})
        used_rows.add(row["id"])
    if len(world.tasks) < MIN_QUERIES[world.split]:
        raise ValueError(f"{owner}: only {len(world.tasks)} tasks before the unit window")
    # Fill to the exact SMOKE window with screened single paragraphs from unused rows.
    for row in rows:
        if world.lo <= len(world.units):
            break
        if row["id"] in used_rows:
            continue
        for p in row["paragraphs"]:
            record = r2.paragraph_record(row, p)
            if record["id"] in world.paragraphs or screens.passage_conflict(record, owner, world.split):
                continue
            rows_ = world.unit_rows(record)
            if rows_ and len(world.units) + len(rows_) <= world.hi:
                screens.claim(record, owner)
                world.add_paragraph(record, rows_)
                counters[owner + "_filler_paragraphs"] += 1
            if world.lo <= len(world.units):
                break
        used_rows.add(row["id"])
    if not world.lo <= len(world.units) <= world.hi:
        raise ValueError(f"{owner}: {len(world.units)} units outside {world.lo}..{world.hi}")
    if math.ceil(len(world.units) / UNITS_PER_REGION) != world.slots:
        raise AssertionError("Window arithmetic")
    return dict(name=owner, split=world.split, regions=world.slots, units=world.units,
                paragraphs=list(world.paragraphs.values()), tasks=world.tasks)


def head_eligible(task):
    return all(n["answer_units"] for n in task["needs"]) and bool(task["distractor_units"])


def prepare(split, audit):
    """Historical v2 builder (DEV then TRAIN from scratch). v3 uses prepare_dev_v3."""
    if split.exists() or audit.exists():
        raise FileExistsError("Use fresh paths for a revised round-3 split")
    screens, counters, used = Screens(), Counter(), set()
    rows = sorted((r for r in json_lines(r2.OFFICIAL) if r["id"].startswith("2hop__")),
                  key=lambda r: r2.key("r3-split", r["id"]))
    worlds = []
    for name in ("dev", "train"):     # DEV first, so TRAIN can never claim a DEV family
        for i, slots in enumerate(WORLD_SLOTS):
            world = build_world(World(f"r3-{name}-{i}", name, slots), rows, screens, counters, used)
            worlds.append(world)
            print(world["name"], len(world["units"]), len(world["tasks"]), flush=True)
    eligible = Counter(w["regions"] for w in worlds if w["split"] == "train"
                       for t in w["tasks"] if head_eligible(t))
    if sum(eligible.values()) < HEAD_FLOOR or min(eligible[s] for s in WORLD_SLOTS) < HEAD_FLOOR_PER_SCALE:
        raise ValueError(f"Too few head-eligible TRAIN tasks: {dict(eligible)}")
    smoke.write_json(split, dict(worlds=worlds, procedure="round3 SMOKE unitizer, 16 units per region"))
    raw = (r2.OFFICIAL, r2.OLD, *PRIOR, *(smoke.D2 / f"{n}.json" for n in smoke.PANELS))
    smoke.write_json(audit, dict(split_sha256=smoke.digest(split), raw_sha256={str(p): smoke.digest(p) for p in raw},
                                 family_owner=screens.family_owner, task_owner=screens.task_owner,
                                 counters=dict(counters), head_eligible=dict(eligible)))
    return verify(split, audit)


def claim_world(screens, world, used):
    """Pre-claim a frozen world so a rebuilt world can never share its families or texts."""
    owner = world["name"]
    for p in world["paragraphs"]:
        screens.claim(p, owner)
        used.add(p["origin"].split("#", 1)[1].split("/", 1)[0])
    for t in world["tasks"]:
        screens.prompts.add(t["question"], owner)
        screens.task_owner.update({f: owner for f in t["family"]})
        used.add(t["id"])


def prepare_dev_v3(base=SPLIT_V2, split=SPLIT, audit=AUDIT):
    """Keep the v2 TRAIN worlds byte-for-byte and rebuild DEV under the full prior screen."""
    if split.exists() or audit.exists():
        raise FileExistsError("Use fresh paths for a revised round-3 split")
    prior = smoke.read_json(base)
    train = [w for w in prior["worlds"] if w["split"] == "train"]
    screens, counters, used = Screens(), Counter(), set()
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
    smoke.write_json(split, dict(worlds=worlds, procedure="round3 v3: v2 TRAIN kept; DEV rebuilt under the prior-family screen",
                                 train_from=str(base), train_from_sha256=smoke.digest(base)))
    raw = (r2.OFFICIAL, r2.OLD, base, *PRIOR, *(smoke.D2 / f"{n}.json" for n in smoke.PANELS))
    eligible = Counter(w["regions"] for w in train for t in w["tasks"] if head_eligible(t))
    smoke.write_json(audit, dict(split_sha256=smoke.digest(split), raw_sha256={str(p): smoke.digest(p) for p in raw},
                                 family_owner=screens.family_owner, task_owner=screens.task_owner,
                                 counters=dict(counters), head_eligible=dict(eligible)))
    return verify(split, audit)


def official_rows(wanted):
    return {row["id"]: row for row in json_lines(r2.OFFICIAL) if row["id"] in wanted}


def rebind_task(task, row, by_paragraph, world_paragraphs):
    """Rebind question, hop/support locators, answers, memberships and distractors to the official row."""
    if row["question"] != task["question"] or sorted(r2.task_family(row["id"])) != task["family"]:
        raise ValueError(f"{task['id']}: question or family does not rebind")
    records = {p["idx"]: r2.paragraph_record(row, p) for p in row["paragraphs"]}
    hops = row["question_decomposition"]
    support = {h["paragraph_support_idx"] for h in hops}
    if support != {p["idx"] for p in row["paragraphs"] if p["is_supporting"]}:
        raise ValueError(f"{task['id']}: support flags do not rebind")
    for need, hop in zip(task["needs"], hops, strict=True):
        rec = records[hop["paragraph_support_idx"]]
        units = by_paragraph.get(rec["id"], [])
        if (need["paragraph"] != rec["id"] or need["answer"] != hop["answer"] or need["question"] != hop["question"]
                or need["units"] != [u["id"] for u in units]
                or need["answer_units"] != answer_units(units, hop["answer"])):
            raise ValueError(f"{task['id']}: hop locator, answer or membership does not rebind")
    allowed = {u["id"] for i, rec in records.items() if i not in support and rec["id"] in world_paragraphs
               for u in by_paragraph.get(rec["id"], [])}
    supporting = {u for n in task["needs"] for u in n["units"]}
    if not set(task["distractor_units"]) <= allowed or set(task["distractor_units"]) & supporting:
        raise ValueError(f"{task['id']}: distractor units do not rebind to non-support paragraphs")


def short_repeats(blob, prior=None):
    """Exact canonical unit repeats shorter than the fragment screen, audited separately (codex R3-2)."""
    owner = {}
    for w in blob["worlds"]:
        for u in w["units"]:
            owner.setdefault(r2.canonical(u["text"]), set()).add(w["split"])
    cross = sorted(k for k, v in owner.items() if len(v) > 1)
    prior_hits = []
    if prior is not None:
        prior_hits = sorted({r2.canonical(u["text"]) for w in blob["worlds"] if w["split"] == "dev"
                             for u in w["units"] if r2.key(r2.canonical(u["text"])) in prior.units.values})
    both = cross + prior_hits
    return dict(train_dev_exact=len(cross), dev_prior_exact=len(prior_hits),
                max_words=max((len(k.split()) for k in both), default=0), examples=both[:20],
                at_or_above_fragment_words=sum(len(k.split()) >= FRAGMENT_WORDS for k in both))


def head_labels(world, task, assign):
    """Region labels for the closed-form K2 head (codex R3-3, frozen in R3_AMENDMENT_2.md).

    Memberships are alias-aware: every evidence unit of a task paragraph is mapped through
    its canonical text to the retained world row, so a sentence dropped as a duplicate is
    still known to belong to the paragraph. Policy (positive over distractor):
      positive  region holds a retained row of a hop's supporting paragraph that contains
                that hop's answer;
      negative  region holds a distractor row of this task and EVERY row in it is clear of
                all support rows (aliases included) and of any literal hop-answer mention;
      unknown   everything else that touches support or an answer mention (excluded).
    """
    canon = {r2.canonical(u["text"]): i for i, u in enumerate(world["units"])}
    paragraphs = {p["id"]: p for p in world["paragraphs"]}
    row_id = task["id"]
    mine = [p for p in world["paragraphs"] if p["origin"].split("#", 1)[1].split("/", 1)[0] == row_id]

    def members(p):
        return {canon[c] for u in evidence_units(Document(p["id"], p["text"], p["origin"], p["title"]))
                if (c := r2.canonical(u.text)) in canon}
    support_ids = {n["paragraph"] for n in task["needs"]}
    support = set().union(*(members(paragraphs[pid]) for pid in support_ids))
    answers, mention = set(), set()
    for n in task["needs"]:
        pattern = re.compile(r"(?<!\w)" + re.escape(n["answer"]) + r"(?!\w)", re.I)
        hop_rows = members(paragraphs[n["paragraph"]])
        answers |= {i for i in hop_rows if pattern.search(world["units"][i]["text"])}
        mention |= {i for i, u in enumerate(world["units"]) if i not in support and pattern.search(u["text"])}
    distract = set().union(set(), *(members(p) for p in mine if p["id"] not in support_ids)) - support
    pos = {int(assign[i]) for i in answers}
    touched = {int(assign[i]) for i in support | mention}
    neg = {int(assign[i]) for i in distract} - touched
    return pos, neg, touched - pos


def verify(split=SPLIT, audit=AUDIT):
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
    screens = Screens()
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
        for t in w["tasks"]:
            fams = set(t["family"])
            if any(task_owner.setdefault(f, owner) != owner for f in fams):
                raise ValueError("Task family in two worlds")
            if screens.prompt_conflict(t["question"], fams, owner, w["split"]):
                raise ValueError(f"{owner}: prompt overlaps evaluation or prior split")
            prompts.add(t["question"], owner)
            known = set(ids)
            if (not all(set(n["units"]) <= known and set(n["answer_units"]) <= set(n["units"]) for n in t["needs"])
                    or not set(t["distractor_units"]) <= known):
                raise ValueError("Task label escaped its world")
            rebind_task(t, rows[t["id"]], by_paragraph, {p["id"] for p in w["paragraphs"]})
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
    return dict(receipt, verified_conflicts=dict(conflicts), short_exact_repeats=short_repeats(blob, screens.prior),
                worlds={w["name"]: dict(units=len(w["units"]), tasks=len(w["tasks"]),
                                        head_eligible=sum(map(head_eligible, w["tasks"])))
                        for w in blob["worlds"]})


def kmeans_atlas(vectors, slots):
    """smoke.build_one's exact clustering call on normalized Nomic unit vectors."""
    from sklearn.cluster import MiniBatchKMeans

    requested = math.ceil(len(vectors) / UNITS_PER_REGION)
    if requested != slots:
        raise ValueError("World size differs from its SMOKE scale")
    model = MiniBatchKMeans(n_clusters=requested, random_state=371, n_init=1, batch_size=1024,
                            max_iter=5, max_no_improvement=None, reassignment_ratio=0)
    _, assign = np.unique(model.fit_predict(vectors), return_inverse=True)
    count = int(assign.max()) + 1
    if count != slots:
        raise ValueError(f"K-means produced {count} non-empty regions, expected {slots}")
    sizes = np.bincount(assign)
    sums = np.zeros((count, vectors.shape[1]), dtype=np.float32)
    np.add.at(sums, assign, vectors)
    return sums / sizes[:, None].astype(np.float32), assign.astype(np.int32)


def atlas_stats(world, vectors, queries, assign):
    """Structure receipts, including how often a labelled positive is NOT its region's witness."""
    from score_round2 import witnesses, unit_keys

    keys = unit_keys(world)
    index = {u["id"]: i for i, u in enumerate(world["units"])}
    sizes = np.bincount(assign)
    hidden = total = 0
    for t, q in zip(world["tasks"], queries, strict=True):
        if not head_eligible(t):
            continue
        selected = witnesses(vectors @ q, assign, keys, len(sizes))
        positives = {index[u] for n in t["needs"] for u in n["answer_units"]}
        for region in {int(assign[i]) for i in positives}:
            total += 1
            hidden += int(selected[region]) not in positives
    words = [len(u["text"].split()) for u in world["units"]]
    return dict(units=len(assign), regions=len(sizes), size_min=int(sizes.min()),
                size_median=float(np.median(sizes)), size_max=int(sizes.max()),
                words_median=float(np.median(words)), positive_regions=total,
                positive_not_witness=hidden, positive_not_witness_rate=hidden / max(total, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prepare-dev-v3", "verify"))
    args = ap.parse_args()
    action = prepare_dev_v3 if args.stage == "prepare-dev-v3" else verify
    result = {}
    smoke.cpu_guard(lambda: result.update(action()), allow_gpu_overlap=True)
    print(json.dumps({k: v for k, v in result.items() if k not in ("family_owner", "task_owner")}, indent=1))


if __name__ == "__main__":
    main()
