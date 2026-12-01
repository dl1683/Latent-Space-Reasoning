"""Prepare a provenance-preserving, family-screened MuSiQue split for WSP and SGD."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re
import unicodedata

import r2_contract as c
import smoke
from build_panels import HUB
from loaders import json_lines
from schema import Document, KEY_MATERIAL, evidence_units

OFFICIAL = HUB / ("datasets--voidful--MuSiQue/snapshots/"
                  "a7d9f9adf6191604fc67cde318ee1a86fcf7babc/musique_ans_v1.0_train.jsonl")
OLD = smoke.DATA / "reader/wsp-d2-v4/train.json"
TRAIN = c.OUT / "family_train_v2.json"
DEV = c.OUT / "family_dev_candidate_v2.json"
AUDIT = c.OUT / "family_audit_v2.json"
WORLD_SLOTS = (314, 336, 1275)
TASKS_PER_WORLD = 32
FIT_PAIRS = 512
POSITIVE_AUDITS = tuple(c.ROOT / f"round2_train_positive_{i}.json" for i in range(3))


def key(*parts):
    return sha256("\0".join(map(str, parts)).encode("utf-8")).hexdigest()


def canonical(text):
    cleaned = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", cleaned))


def shingles(text):
    words = canonical(text).split()
    width = 3 if len(words) >= 8 else 2
    return frozenset(" ".join(words[i:i+width]) for i in range(len(words)-width+1))


class NearIndex:
    """Exact candidate enumeration for Jaccard >= 0.8 via a rare-shingle prefix."""

    def __init__(self, texts=()):
        self.values, self.postings = {}, defaultdict(list)
        for text in texts:
            self.add(text)

    def add(self, text):
        exact = key(canonical(text))
        if exact in self.values:
            return
        grams = shingles(text)
        self.values[exact] = grams
        for g in grams:
            self.postings[g].append(exact)

    def match(self, text):
        exact = key(canonical(text))
        if exact in self.values:
            return "exact", exact
        grams = shingles(text)
        if len(grams) < 2:
            return None
        # Any >=80% Jaccard match must share > floor(0.2*|query|) query grams.
        probe = sorted(grams, key=lambda g: (len(self.postings.get(g, ())), g))[:len(grams)//5+1]
        for candidate in sorted({i for g in probe for i in self.postings.get(g, ())}):
            other = self.values[candidate]
            if 5 * min(len(grams), len(other)) < 4 * max(len(grams), len(other)):
                continue
            if 5 * len(grams & other) >= 4 * len(grams | other):
                return "shingle", candidate
        return None


def article_family(title):
    # Normalize Unicode/punctuation and drop explicit edition/revision suffixes.
    base = re.sub(r"\s*(?:\[(?:rev|edition|version)[^\]]*\]|\((?:rev|edition|version)[^)]*\))\s*$",
                  "", title, flags=re.I)
    return canonical(base)


def task_family(id_):
    parts = id_.split("__", 1)
    if len(parts) != 2 or not all(p.isdecimal() for p in parts[1].split("_")):
        return {id_}
    return set(parts[1].split("_"))


def panel_exclusions():
    unit, body, prompts, titles, task_ids, origins = [], [], [], [], set(), set()
    for name in smoke.PANELS:
        panel = smoke.read_json(smoke.D2 / f"{name}.json")
        unit.extend(u["text"] for u in panel["units"])
        prompts.extend(t["question"] for t in panel["tasks"])
        task_ids.update(family for t in panel["tasks"] for family in task_family(t["id"]))
        for source in panel["sources"].values():
            titles.append(source["title"])
            origins.add(source["origin"])
            path = smoke.D2 / "sources/leaves" / f"{source['version']}.txt"
            smoke.check_hash(path, source["version"])
            body.append(path.read_text(encoding="utf-8", newline=""))
    return NearIndex(unit), NearIndex(body), NearIndex(prompts), NearIndex(titles), task_ids, origins


def independent_legacy_exclusions():
    old = smoke.read_json(OLD)
    return (NearIndex(t for w in old["worlds"] for t in w["units"]),
            NearIndex(t["question"] for w in old["worlds"] for t in w["tasks"]),
            {family for w in old["worlds"] for t in w["tasks"] for family in task_family(t["id"])})


def paragraph_record(row, p):
    text, title, index = p["paragraph_text"], p["title"], p["idx"]
    family = article_family(title)
    return dict(id=key(family, text), family=family, title=title, text=text,
                origin=f"{OFFICIAL.name}#{row['id']}/paragraphs/{index}",
                byte_sha256=sha256(text.encode("utf-8")).hexdigest(), paragraph_index=index)


def prepare(train=TRAIN, dev=DEV, audit=AUDIT):
    """Use official paragraph identities. Sentence-level literal proxies are excluded."""
    if any(p.exists() for p in (train, dev, audit)):
        raise FileExistsError("Use fresh paths for a revised split")
    eval_units, eval_bodies, eval_prompts, eval_titles, eval_tasks, eval_origins = panel_exclusions()
    old_units, old_prompts, old_tasks = independent_legacy_exclusions()
    counters = Counter()
    exclusions = defaultdict(list)
    raw_rows = sorted((row for row in json_lines(OFFICIAL) if row["id"].startswith("2hop__")),
                      key=lambda row: key("family-split-r2", row["id"]))
    assigned_families, assigned_tasks = {}, {}
    local_docs, local_fragments, local_prompts, local_titles = (NearIndex() for _ in range(4))
    fragments_by_digest = {}
    represented = {}
    split_data = {}

    for split in ("dev", "train"):
        worlds = []
        for world_index, span in enumerate(WORLD_SLOTS):
            occupied, tasks = {}, []
            owner = f"{split}-{world_index}"
            for row in raw_rows:
                t = row["id"]
                families = task_family(t)
                q = row["question"]
                if (families & (eval_tasks | assigned_tasks.keys()) or eval_prompts.match(q)
                        or local_prompts.match(q) or KEY_MATERIAL.search(q)
                        or (split == "dev" and (families & old_tasks or old_prompts.match(q)))):
                    counters[owner + "_excluded_prompt_family"] += 1
                    continue
                paragraphs = {p["idx"]: p for p in row["paragraphs"]}
                if len(paragraphs) != len(row["paragraphs"]):
                    raise ValueError("Repeated paragraph index")
                support_ids = {idx for idx, p in paragraphs.items() if p["is_supporting"]}
                hops = row["question_decomposition"]
                if len(hops) != 2 or {hop["paragraph_support_idx"] for hop in hops} != support_ids:
                    counters[owner + "_excluded_unaligned_support"] += 1
                    continue
                if any(not canonical(hop["answer"]) for hop in hops):
                    counters[owner + "_excluded_missing_answer"] += 1
                    continue
                admitted = {}
                for idx, p in paragraphs.items():
                    record = paragraph_record(row, p)
                    text, family, uid = record["text"], record["family"], record["id"]
                    if uid in occupied:
                        admitted[idx] = uid
                        continue
                    if not family or not canonical(text) or KEY_MATERIAL.search(text):
                        continue
                    fragments = [u.text for u in evidence_units(Document(uid, text, record["origin"], record["title"]))
                                 if len(canonical(u.text).split()) >= 8]
                    chunk_conflict = next((match for fragment in fragments
                        if (match := eval_units.match(fragment))), None)
                    local_chunk_conflict = any(
                        (match := local_fragments.match(fragment)) and fragments_by_digest[match[1]] != owner
                        for fragment in fragments)
                    matches = (eval_units.match(text), eval_bodies.match(text), eval_titles.match(family),
                               chunk_conflict)
                    prior = local_docs.match(text)
                    prior_title = local_titles.match(family)
                    near_other = prior and represented[prior[1]] != owner
                    near_title_other = prior_title and assigned_families[prior_title[1]] != owner
                    conflict = (assigned_families.get(key(family)) not in (None, owner)
                                or near_other or near_title_other or local_chunk_conflict or any(matches) or record["origin"] in eval_origins
                                or (split == "dev" and old_units.match(text)))
                    if conflict:
                        counters[owner + "_excluded_passage_family"] += 1
                        if len(exclusions[owner]) < 100:
                            exclusions[owner].append(dict(origin=record["origin"], family=family, matches=matches,
                                                          near_other_world=bool(near_other),
                                                          near_title_other_world=bool(near_title_other)))
                        continue
                    admitted[idx] = uid

                if not support_ids <= admitted.keys() or len(admitted) < 4:
                    continue
                # A source may support one task and be an annotated distractor for another.
                # Keep that distinction per task and ignore all other units in the fit.
                need_rows = [dict(paragraph_index=hop["paragraph_support_idx"], question=hop["question"], answer=hop["answer"],
                                  unit_id=admitted[hop["paragraph_support_idx"]]) for hop in hops]
                negatives = sorted(set(admitted.values()) - {need["unit_id"] for need in need_rows})
                if len({need["unit_id"] for need in need_rows}) != 2 or not negatives:
                    continue
                for idx, uid in admitted.items():
                    if uid in occupied:
                        continue
                    record = occupied[uid] = paragraph_record(row, paragraphs[idx])
                    family = record["family"]
                    local_docs.add(record["text"])
                    for fragment in evidence_units(Document(uid, record["text"], record["origin"], record["title"])):
                        if len(canonical(fragment.text).split()) >= 8:
                            local_fragments.add(fragment.text)
                            fragments_by_digest[key(canonical(fragment.text))] = owner
                    local_titles.add(family)
                    represented[key(canonical(record["text"]))] = owner
                    assigned_families[key(family)] = owner
                if len(tasks) < TASKS_PER_WORLD:
                    tasks.append(dict(id=t, question=q, needs=need_rows, explicit_distractors=negatives,
                                      family=sorted(families)))
                    local_prompts.add(q)
                    assigned_tasks.update({id_: owner for id_ in families})
                if len(tasks) == TASKS_PER_WORLD and len(occupied) >= 3 * span:
                    break
            if len(tasks) != TASKS_PER_WORLD or len(occupied) < 3 * span:
                raise ValueError(f"Insufficient disjoint official data: {owner}, {len(tasks)} tasks, {len(occupied)} units")
            worlds.append(dict(name=owner, regions=span, units=list(occupied.values()), tasks=tasks))
            print(owner, len(occupied), len(tasks), "regions", span, flush=True)
        split_data[split] = dict(worlds=worlds, split=split)
    fit = sorted((u for w in split_data["train"]["worlds"] for u in w["units"]),
                 key=lambda u: key("bridge", u["id"]))[:FIT_PAIRS]
    split_data["train"]["fit"] = fit
    smoke.write_json(train, split_data["train"])
    smoke.write_json(dev, split_data["dev"])
    origins = (OFFICIAL, OLD, *(smoke.D2 / f"{name}.json" for name in smoke.PANELS))
    smoke.write_json(audit, dict(train_sha256=smoke.digest(train), dev_sha256=smoke.digest(dev),
        raw_sha256={str(p): smoke.digest(p) for p in origins},
        family_membership=assigned_families, task_family_membership=assigned_tasks,
        exclusion_counts=dict(counters), sample_exclusions=dict(exclusions),
        near_match_method="punctuation-free exact + shingle Jaccard >= .8, title alias proxy and constituent span checks",
        coverage="MuSiQue official paragraph provenance. Other families are evaluation-only. "
                 "Unknown Wikipedia redirects, hidden benchmark overlap, pretrained overlap and semantic false negatives remain open. "
                 "Independent fresh-dev support adjudication is still required."))
    verify_train(train, dev, audit)



def admitted_training():
    """Conservative adjudication over official whole-paragraph positives and same-task distractors."""
    train = smoke.read_json(TRAIN)
    counts = {}
    for world, path in zip(train["worlds"], POSITIVE_AUDITS, strict=True):
        ledger = smoke.read_json(path)
        if set(ledger) != {task["id"] for task in world["tasks"]}:
            raise ValueError("Training audit roster changed")
        admitted = []
        for task in world["tasks"]:
            entry = ledger[task["id"]]
            if type(entry["admit"]) is not bool or not entry["reason"]:
                raise ValueError("Training audit must explain disposition")
            negatives = entry["verified_negatives"]
            if len(negatives) != len(set(negatives)) or not set(negatives) <= set(task["explicit_distractors"]):
                raise ValueError("Verified negative escaped the annotated task roster")
            if entry["admit"] and negatives:
                admitted.append(dict(task, explicit_distractors=negatives))
        counts[world["name"]] = dict(eligible=len(admitted), excluded=len(world["tasks"])-len(admitted))
        world["tasks"] = admitted
    return train, counts


def verify_train(train, dev, audit):
    receipt = smoke.read_json(audit)
    smoke.check_hash(train, receipt["train_sha256"])
    smoke.check_hash(dev, receipt["dev_sha256"])
    for path, digest in receipt["raw_sha256"].items():
        smoke.check_hash(path, digest)
    datasets = [smoke.read_json(p) for p in (train, dev)]
    families, ids = {}, {}
    for data in datasets:
        for world in data["worlds"]:
            scope = world["name"]
            units = {u["id"]: u for u in world["units"]}
            if len(units) != len(world["units"]) or len(units) < 3 * world["regions"] or len(world["tasks"]) != TASKS_PER_WORLD:
                raise ValueError("Incomplete multi-scale atlas")
            for unit in units.values():
                family = key(unit["family"])
                if (families.setdefault(family, scope) != scope
                        or receipt["family_membership"][family] != scope
                        or sha256(unit["text"].encode()).hexdigest() != unit["byte_sha256"]):
                    raise ValueError("Article family, provenance or revision drift")
            for task in world["tasks"]:
                if any(ids.setdefault(f, scope) != scope or receipt["task_family_membership"][f] != scope
                       for f in task["family"]):
                    raise ValueError("Task family overlap")
                positives = {n["unit_id"] for n in task["needs"]}
                negatives = set(task["explicit_distractors"])
                if not positives or not negatives or positives & negatives or not positives | negatives <= units.keys():
                    raise ValueError("Invalid adjudication identities")
    train_units = {u["id"]: u for w in datasets[0]["worlds"] for u in w["units"]}
    fit = datasets[0]["fit"]
    if len(fit) != FIT_PAIRS or any(train_units.get(unit["id"]) != unit for unit in fit):
        raise ValueError("Bridge fit sources escaped TRAIN")
    return receipt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=TRAIN)
    ap.add_argument("--dev", type=Path, default=DEV)
    ap.add_argument("--audit", type=Path, default=AUDIT)
    ap.add_argument("stage", choices=("prepare", "verify"))
    args = ap.parse_args()
    action = prepare if args.stage == "prepare" else verify_train
    smoke.cpu_guard(lambda: action(args.train, args.dev, args.audit), allow_gpu_overlap=True)


if __name__ == "__main__":
    main()

