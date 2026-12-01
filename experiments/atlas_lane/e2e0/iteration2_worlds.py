"""Build the pinned worlds and independent task packets for iteration 2."""
from __future__ import annotations

from hashlib import sha256
from itertools import islice
from pathlib import Path
import json
import re
from time import monotonic
import sys

import numpy as np

from experiments.atlas_lane import atlas
from experiments.atlas_lane.atlas.core import _read_manifest
from experiments.atlas_lane.atlas.encoders import LocalHFEncoder
from experiments.atlas_lane.atlas.safety import checked_path
from experiments.atlas_lane.tasks.code import tasks as code
from experiments.atlas_lane.tasks.dolphin import tasks as dolphin
from experiments.atlas_lane.tasks.irys import tasks as irys
from harness import BM25, flat_orders
from judge import encode, write
from latent import LatentBank, rank
from live import StageWorld
from live_icici import ICICIEncoder, ICICIWorld, frozen_assets, icici_tasks
from live_rfc import rfc_tasks, rfc_worlds
from stage0 import KEY_MATERIAL, QueryEncoder, TOKENIZER, TOKEN, TASK_IDS, digest, guard, read, smoke, words

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
DATA = Path("C:/Users/devan/lsr_atlas_data")
PRIOR = DATA / "e2e0/owner-hydrogen-atlas-final-20261201"
ATLAS_READY = DATA / "atlas_v1"
ENC = DATA / "enc_full"
DOLPHIN_SAMPLE = {"morgan": ("001", "015", "022", "040"), "riley": ("001", "015", "022", "040")}
PUBLIC_IRYS = ("datadog", "servicenow")
CODE_PER_FAMILY = 2
CODE_PANEL = "lsr_exp"
AUTHORITY_PATTERN = re.compile(r"\b(withdrawn|superseded|obsoleted|repealed|revoked)\b", re.I)
SECTION_BYTES = 1250
LIFECYCLE_NOTICE = re.compile(
    rb"(?:^|[\r\n])[ \t]*(?:obsoletes[ \t]*:|withdrawn[ \t]+(?:with effect|by|on)\b|"
    rb"superseded[ \t]+by\b|revoked[ \t]+(?:by|on)\b|repealed[ \t]+by\b)",
    re.I,
)


def checked_digest(path):
    return digest(checked_path(path, must_exist=True))


def freeze(directory, writer, *, finalize=None):
    old = read(PRIOR / "FREEZE.json")
    prepared, fixture, icici = (Path(old[key]) for key in ("prepared", "fixture", "icici"))
    paths = [
        *(HERE / name for name in ("iteration2.py", "iteration2_worlds.py", "ITER2_PROTOCOL.md",
                                   "live.py", "stage0.py", "harness.py", "live_rfc.py",
                                   "live_icici.py", "judge.py", "orientation.py", "latent.py", "revision.py")),
        *(p for p in (LANE / "atlas").glob("*.py") if not p.name.startswith("test_")),
        LANE / "probes/envelope/p10.py", LANE / "precompute/precompute.py", TOKENIZER,
        prepared / "assessor.json", fixture / "receipt.json", fixture / "publications.sqlite3",
        Path(code.SNAPSHOT), Path(code.TASKS), Path(code.MANIFEST), Path(code.__file__),
        Path(irys.MANIFEST_PATH), Path(irys.__file__), Path(dolphin.__file__),
        *(LANE / "tasks/irys/pins" / f"{key}.json" for key in PUBLIC_IRYS),
    ]
    paths.extend(smoke.D2 / f"{name}.json" for name in TASK_IDS)
    paths.extend(prepared / f"{name}.npz" for name in TASK_IDS)
    paths.extend(frozen_assets(icici))

    backend = LANE / "atlas/interpret"
    backend_files = [backend / name for name in ("__init__.py", "backends.py", "grade_maps.py", "prompts.py", "records.py", "render.py") if (backend / name).is_file()]
    impl = "hydrogen"
    if any(path.name == "backends.py" for path in backend_files):
        paths.extend(backend_files)
        impl = "interpreter"
    reuse = {}
    previous_build = DATA / "e2e0/atlas-iter2-20261201g/atlases"
    late_build = DATA / "e2e0/atlas-iter2-20261201i/atlases"
    for name, folder in (("irys_datadog", previous_build), ("code_public_lsr", previous_build),
                         ("irys_servicenow", late_build)):
        atlas_path = folder / name
        ledger = atlas_path / "atlas.sqlite3"
        if ledger.is_file():
            pin, _ = _read_manifest(ledger)
            reuse[name] = {"directory": str(atlas_path), "pin": pin}
            paths.append(ledger)
    metas = {}
    for name in ("icici_full", "dolphin_morgan", "dolphin_riley"):
        atlas_path = ATLAS_READY / name
        pin, _ = _read_manifest(atlas_path / "atlas.sqlite3")
        metas[name] = pin
        paths.append(atlas_path / "atlas.sqlite3")
    paths.extend(dolphin.DEFAULT_ROOT / name for name in dolphin.upstream_grader_digests())
    for panel in ("stage0", "stage1", "icici"):
        root = PRIOR / panel
        paths.extend((root / "judge-items.json", root / ("graded-complete.json" if panel == "icici" else "graded.json")))
    paths.append(DATA / "e2e0/owner-hydrogen-atlas-icici-recovery-20261201/icici/judge-items.json")
    paths.extend((LANE / "reader/SMOKE.json", LANE / "atlas/grade.py"))
    irys_manifest = irys.load_manifest()["corpora"]
    for corpus in PUBLIC_IRYS:
        generation = DATA / "tasks/irys" / corpus / irys_manifest[corpus]["staged_generation"]
        paths.extend(generation / name for name in ("documents.jsonl", "file_manifest.json"))
    files = {str(p): checked_digest(p) for p in dict.fromkeys(paths)}
    spec = {
        "files": files,
        "prepared": str(prepared), "fixture": str(fixture), "icici": str(icici),
        "persisted_atlases": metas, "reuse_builds": reuse, "summary_backend": impl, "writer": writer, "host_gb": 8, "vram_gb": 6,
        "code_panel": CODE_PANEL, "code_per_family": CODE_PER_FAMILY, "irys": PUBLIC_IRYS,
        "dolphin": DOLPHIN_SAMPLE, "training_tokens": 0, "threads": 4, "search_pairs": [2, 2, 2, 3, 3, 3],
        "evidence_tokens": 2048, "map_tokens": 900, "source_bytes": 32 * 1024 * 1024,
    }
    if finalize:
        finalize(spec)
    directory.mkdir()
    write(directory / "FREEZE.json", spec)
    print(digest(directory / "FREEZE.json"), flush=True)


def summarizer_for(spec):
    return spec["summary_backend"]


def cleaned_map(at, first, backend):
    if backend != "interpreter":
        return at.map_many(first, k_regions=3, max_representatives=2, summarizer=backend)
    from dataclasses import replace
    from experiments.atlas_lane.atlas.interpret.records import extract_bundle_from_multi
    from experiments.atlas_lane.atlas.interpret.backends import interpret_bundle

    multi = at.map_many(first, k_regions=3, max_representatives=2)
    bundle = extract_bundle_from_multi(multi, atlas=at, max_regions=3, max_members_per_region=2)
    started = monotonic()
    interpretation = interpret_bundle(bundle, backend="hydrogen", fallback_on_error=True)
    elapsed_ms = round((monotonic() - started) * 1000, 2)
    return replace(multi, summary=interpretation.map_text, map_cost={
        **multi.map_cost, "interpreter": interpretation.backend, "interpreter_ms": elapsed_ms,
        "llm_calls": interpretation.usage.get("attempts", 1), "llm_model": interpretation.model, "usage": interpretation.usage,
        "fallback_used": interpretation.fallback_used, "llm_error": interpretation.error,
        "total_ms": round(multi.map_cost["total_ms"] + elapsed_ms, 2),
    })


class PinnedSearch:
    """Adapt original flat indexes to the same source-ID authority verification seam."""

    def __init__(self, world, embed, by_doc, metadata):
        self.world, self.embed = world, embed
        self.by_doc, self.metadata = by_doc, metadata
        self.order = world.order
        self.open = world.open

    def authority_order(self, candidates, doc_ids):
        ranked = [item for row in candidates if (item := self.metadata(row))]
        ids = [key for key in doc_ids if key]
        ids.extend(item["id"] for item in ranked if AUTHORITY_PATTERN.search(item.get("status") or ""))
        return [self.by_doc[key] for key in dict.fromkeys(ids) if key in self.by_doc]


def indexed_world(world, embed, indices, *, aliases=None, notice_text=None):
    by_doc, notices = {}, {}
    for row in indices:
        meta = world.location(row)
        by_doc.setdefault(meta["id"], row)
        if notice_text is not None and meta["id"] not in notices:
            if LIFECYCLE_NOTICE.search(notice_text(row)):
                notices[meta["id"]] = row
    by_doc.update(notices)
    if aliases:
        for source, target in aliases.items():
            if target in by_doc:
                by_doc[source] = by_doc[target]
    return PinnedSearch(world, embed, by_doc, world.location)


class AtlasFlat:
    """RRF exact isolated cosine and BM25, with opens through the pinned atlas."""

    def __init__(self, at, docs, *, line_locators=False):
        self.at = at
        self.line_locators = line_locators
        self.docs = {doc["doc_id"]: doc["text"].encode("utf-8") for doc in docs}
        if self.docs.keys() != at.env_by_doc_id.keys() or any(
            sha256(self.docs[doc_id]).hexdigest() != envelope.sha256
            for doc_id, envelope in at.env_by_doc_id.items()
        ):
            raise ValueError("Flat search and the pinned Atlas must share the exact source roster")
        self.keys = np.flatnonzero(at.hierarchy.unit_fine_id >= 0)
        self.lexical = BM25(
            (self.location(int(row))["title"] + "\n" + self.raw_span(int(row)).decode("utf-8") for row in self.keys),
            TOKEN, words,
        )
        self.bank = at.bank_isolated
        if len(self.keys) != len(self.bank) or not np.array_equal(self.keys, np.arange(len(self.bank))):
            raise ValueError("Flat task world must use a compact active-only roster")

    def raw_span(self, row):
        env = self.at.envelopes[self.at.unit_doc_idx[row]]
        return self.docs[env.doc_id][self.at.unit_start_byte[row]:self.at.unit_end_byte[row]]

    def location(self, row):
        env = self.at.envelopes[self.at.unit_doc_idx[row]]
        return {"id": env.doc_id, "title": env.title, "date": env.date, "status": env.status}

    def order(self, arm, query, vector):
        dense = rank(self.bank.dot_all(vector), self.keys)
        return flat_orders(dense, self.lexical.score(query), self.keys)["rrf"]

    def open(self, row, handle, *, max_source_bytes=None):
        env = self.at.envelopes[self.at.unit_doc_idx[row]]
        if max_source_bytes is not None and env.bytes > max_source_bytes:
            return None, 0
        start, stop = int(self.at.unit_start_byte[row]), int(self.at.unit_end_byte[row])
        span = self.at.open({"doc_id": env.doc_id, "start_byte": start, "end_byte": stop})
        loc = self.location(row)
        source = loc["title"]
        if self.line_locators:
            body = self.docs[env.doc_id]
            first_line = body.count(b"\n", 0, start) + 1
            last_line = body.count(b"\n", 0, max(start, stop - 1)) + 1
            source = f"{env.doc_id}:{first_line}-{last_line}"
        return {"ref": handle, "document_id": env.doc_id, "source": source, "date": env.date,
                "status": env.status, "text": span.text, "offset": [start, stop], "pin": self.at.pin}, env.bytes


def make_atlas(directory, name, source, *, reuse=None, device="cuda", **kwargs):
    if reuse:
        at = atlas.load(Path(reuse["directory"]), pin=reuse["pin"], verify_hashes=True,
                        verify_vectors=True, device=device)
        print(f"Reused {name}: {at.pin}", flush=True)
        return at
    (directory / "atlases").mkdir(exist_ok=True)
    at = atlas.build(source, directory / "atlases" / name, device=device, **kwargs)
    print(f"Built {name}: {at.pin}", flush=True)
    return at


def get_atlas(name, spec):
    at = atlas.load(ATLAS_READY / name, pin=spec["persisted_atlases"][name],
                    verify_hashes=True, verify_vectors=True, device=spec.get("device", "cuda"))
    print(f"Loaded {name}: {at.pin}", flush=True)
    return at


def bounded_ranges(text, width=SECTION_BYTES):
    """Keep exact character spans, splitting long source objects at newline or space."""
    start = 0
    while start < len(text):
        end = min(len(text), start + width)
        if end < len(text):
            cut = max(text.rfind("\n", start + width // 2, end), text.rfind(" ", start + width // 2, end))
            if cut >= 0:
                end = cut + 1
        yield start, end
        start = end


def flat_query_encoder(device):
    if device == "cpu":
        encoder = LocalHFEncoder("nomic_isolated", device="cpu")

        def encode_one(query):
            # Preserve the original normalized FP16 vector interface.
            vector = encoder.encode_queries([query])[0].astype(np.float16).astype(np.float32)
            return smoke.normalized(vector)
        return encode_one
    encoder = QueryEncoder()
    encoder.load()
    return encoder


def stage0_groups(directory, spec):
    sys.path.insert(0, str(LANE / "probes/envelope"))
    from p10 import verified_documents
    from live import document_type

    device = spec.get("device", "cuda")
    enc = flat_query_encoder(device)
    prepared = Path(spec["prepared"])
    tasks = read(prepared / "assessor.json")
    for name in spec.get("stage0_corpora", TASK_IDS):
        panel = read(smoke.D2 / f"{name}.json")
        base = StageWorld(name, panel, LatentBank(prepared / f"{name}.npz"))
        if name == "dolphin_alex":
            at = make_atlas(directory, name, name, encoder="nomic_isolated",
                            reuse=spec.get("reuse_builds", {}).get(name), device=device)
            if set(at.env_by_doc_id) != set(panel["sources"]):
                raise ValueError("Stage 0 Alex atlas and flat roster differ")
        else:
            docs = []
            for doc_id, _, body, _ in verified_documents(name, panel):
                meta = base.metadata[doc_id]
                docs.append({"doc_id": doc_id, "text": body, "title": meta["title"], "date": meta["date"],
                             "status": meta["status"], "doc_type": document_type(name, doc_id),
                             "turn_spans": tuple(bounded_ranges(body))})
            at = make_atlas(directory, name, docs, corpus_id=name, encoder="nomic_isolated",
                            reuse=spec.get("reuse_builds", {}).get(name), device=device)
        notice_text = None
        if name == "icici_rehearsal":
            notice_text = lambda row: base.units[row]["text"].encode("utf-8")
        yield indexed_world(base, enc, range(len(base.units)), notice_text=notice_text), at, [
            t for t in tasks if t["panel"] == name
        ]


def rfc_groups(directory, spec):
    device = spec.get("device", "cuda")
    enc = flat_query_encoder(device)
    fixture = Path(spec["fixture"])
    work = directory / "rfc-search-bank"
    work.mkdir()
    cached = Path(spec["rfc_search_cache"]) if "rfc_search_cache" in spec else None
    worlds = rfc_worlds(fixture, enc, work, cached_bank=cached)
    all_tasks = rfc_tasks(worlds)
    for label, base in worlds.items():
        name = f"rfc_{label}"
        at = make_atlas(directory, name, fixture, rfc_pin=label, encoder="nomic_isolated",
                        reuse=spec.get("reuse_builds", {}).get(name), device=device)
        aliases = {"old-rule": "supersession"} if "supersession" in base.active else {}
        def notice_text(row):
            if base.locators[row]["id"] != "supersession":
                return b""
            return base.open(row, "authority-index")[0]["text"].encode("utf-8")

        yield indexed_world(base, enc, range(len(base.locators)), aliases=aliases, notice_text=notice_text), at, [
            task for task in all_tasks if task["panel"] == label
        ]


def icici_groups(spec):
    enc = ICICIEncoder(QueryEncoder())
    base = ICICIWorld(Path(spec["icici"]))
    at = get_atlas("icici_full", spec)
    if set(at.env_by_doc_id) != set(base.envelope):
        raise ValueError("Canonical ICICI atlas and flat-search roster differ")
    by_doc = {}
    for doc in base.documents:
        doc_id = doc["doc_id"]
        if doc_id not in base.envelope:
            continue
        first, last = doc["unit_start"], doc["unit_end"]
        by_doc[doc_id] = first
        if not AUTHORITY_PATTERN.search(base.envelope[doc_id]["status"] or ""):
            continue
        start = doc["blob_start"]
        prefix = base.blob[start:min(start + 2048, doc["blob_end"])].tobytes()
        notice = LIFECYCLE_NOTICE.search(prefix)
        if notice:
            offset = notice.end() - 1
            by_doc[doc_id] = first + max(0, int(np.searchsorted(base.starts[first:last], offset, side="right")) - 1)
    tasks = icici_tasks(base)
    yield PinnedSearch(base, enc, by_doc, base.location), at, tasks


def first_rows(at):
    return {env.doc_id: env.unit_start for env in at.env_by_doc_id.values() if env.unit_end > env.unit_start}


def wrap_atlas_flat(at, docs, *, line_locators=False):
    base = AtlasFlat(at, docs, line_locators=line_locators)
    return PinnedSearch(base, lambda query: at.encoder.encode_queries([query])[0],
                        first_rows(at), base.location)


def dolphin_finish(task, persona):
    def finish(invoke, final_prompt, request, _state):
        sandbox = dolphin.AppSandbox(task, dolphin_root=persona.root)
        schema = {
            "type": "object", "additionalProperties": False, "required": ["answer", "actions"],
            "properties": {
                "answer": {"type": "string"},
                "actions": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["tool", "arguments_json"],
                    "properties": {"tool": {"type": "string"}, "arguments_json": {"type": "string"}},
                }},
            },
        }
        result = invoke("final", final_prompt + "\nReturn the exact simulated app actions as well. "
                        "Use only the mock tools defined in the request. Execute no live actions. "
                        "The harness will validate and execute at most ten mock calls.\n" + encode({
                            **request, "mock_tools": sandbox.tool_definitions(),
                        }), schema)
        for action in result["actions"][:10]:
            try:
                args = json.loads(action["arguments_json"])
                if isinstance(args, dict):
                    sandbox.call(action["tool"], args)
            except (ValueError, TypeError):
                continue
        official = dolphin.grade_official(task, sandbox.app_calls, dolphin_root=persona.root, judge_mode="hydrogen")
        return result["answer"], {"official": official}

    return finish


def dolphin_groups(spec):
    from experiments.atlas_lane.tasks.dolphin import runner

    for name, ids in spec["dolphin"].items():
        persona = dolphin.load_persona(name)
        base = runner.HistoryWorld(persona, default_dense_bank="nomic_isolated")
        at = get_atlas("dolphin_" + name, spec)
        if set(at.env_by_doc_id) != set(persona.session_order):
            raise ValueError("Dolphin canonical atlas and flat roster differ")
        base_order = base.order

        class SearchView:
            def order(self, arm, query, vector):
                return base_order(arm, query, vector)

            def open(self, row, handle, *, max_source_bytes=None):
                return base.open(row, handle, max_source_bytes=max_source_bytes)

            def location(self, row):
                return base.location(row)

        selected = []
        for test_id in ids:
            task = persona.get_task(test_id)

            def measure(state, _, task=task, persona=persona):
                return {"dolphin_evidence": dolphin.score_evidence_recall(
                    task, [persona.session_order[row] for row in sorted(state.seen)])}

            selected.append({"id": task.id, "question": task.dated_prompt, "panel": name,
                             "packet": [], "finish": dolphin_finish(task, persona), "measure": measure})
        yield indexed_world(SearchView(), lambda query: at.encoder.encode_queries([query])[0],
                            range(len(persona.session_order))), at, selected


def irys_groups(directory, spec):
    for name in spec["irys"]:
        irys.assert_transport_allowed(name, external_transport=True)
        corpus = irys.load_corpus(name, subset="balanced30")
        docs = [{"doc_id": doc.id, "text": doc.text, "title": doc.title or doc.id,
                 "turn_spans": tuple(bounded_ranges(doc.text))} for doc in corpus.documents.values()]
        corpus_name = "irys_" + name
        at = make_atlas(directory, corpus_name, docs, corpus_id=corpus_name, encoder="bge_isolated",
                        reuse=spec.get("reuse_builds", {}).get(corpus_name), device=spec.get("device", "cuda"))
        tasks = []
        for task in corpus.tasks:
            packet = []
            for group in irys.build_independent_packet(corpus, task, total_packet_chars=7500):
                if "excerpts" in group:
                    group["source_samples"] = [
                        {"source": x["title"], "document_id": x["document_id"], "text": x["excerpt"]}
                        for x in group.pop("excerpts")
                    ]
                packet.append(group)
            tasks.append({"id": task.id, "panel": name, "question": task.question, "rubric": task.rubric,
                          "packet": packet, "external": task.external_judge_ok})
        yield wrap_atlas_flat(at, docs), at, tasks


def code_groups(directory, spec):
    corpus = code.load(spec["code_panel"], split="dev")
    docs = []
    for doc_id, body in corpus.documents.items():
        if KEY_MATERIAL.search(body) or re.search(r"confirm|holdout|sealed", doc_id, re.I):
            continue
        lines = body.splitlines(keepends=True)
        offsets = np.cumsum([0, *map(len, lines)])
        spans = [(int(offsets[i]), int(offsets[min(len(lines), i + 6)])) for i in range(0, len(lines), 4)]
        docs.append({"doc_id": doc_id, "text": body, "title": doc_id, "turn_spans": spans})
    at = make_atlas(directory, "code_public_lsr", docs, corpus_id="code_public_lsr", encoder="bge_isolated",
                    reuse=spec.get("reuse_builds", {}).get("code_public_lsr"), device=spec.get("device", "cuda"))
    tasks = []
    for family in sorted({row["family"] for row in corpus.tasks}):
        available = (row for row in corpus.tasks if row["family"] == family and all(
            span["doc"] in at.env_by_doc_id for group in row["evidence"] for span in group["spans"]))
        for task in islice(available, spec["code_per_family"]):
            packet = []
            for group in task["evidence"]:
                excerpts = []
                for span in group["spans"][:6]:
                    excerpt = "\n".join(corpus.documents[span["doc"]].splitlines()[span["start"] - 1:span["end"]])
                    excerpts.append({"source": f"{span['doc']}:{span['start']}-{span['end']}", "text": excerpt[:800]})
                packet.append({"need": group["label"], "mode": group["mode"], "source_samples": excerpts})
            tasks.append({"id": task["id"], "question": task["question"], "panel": spec["code_panel"],
                          "rubric": task["rubric"] if isinstance(task["rubric"], str) else encode(task["rubric"]),
                          "packet": packet})
    yield wrap_atlas_flat(at, docs, line_locators=True), at, tasks


def groups(panel, directory, spec):
    if panel == "stage0":
        return stage0_groups(directory, spec)
    if panel == "rfc":
        return rfc_groups(directory, spec)
    if panel == "icici":
        return icici_groups(spec)
    if panel == "dolphin":
        return dolphin_groups(spec)
    if panel == "irys":
        return irys_groups(directory, spec)
    if panel == "code":
        return code_groups(directory, spec)
    raise ValueError(f"Unknown panel {panel!r}")






