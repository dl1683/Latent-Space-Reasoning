"""Run the matched answer harness on independently published RFC snapshots."""
from time import monotonic

import numpy as np

from harness import BM25, flat_orders
from judge import write
from stage0 import MODEL, TOKEN, guard, read, smoke, words
from revision import Workspace


CASE_PINS = ("G0", "G1", "G2", "G3", "G4", "G4a", "G5", "G6", "G7", "G8")
QUESTION = (
    "Using the operative HTTP caching authority for this snapshot, after a POST returns 200, "
    "how must a cache treat the stored response for the request target https://example.org/a "
    "and the stored response for a distinct Location https://example.org/b? Classify each "
    "as required, permitted, or prohibited for invalidation, and distinguish unavailable evidence."
)
ROLE_QUESTION = (
    "Using the operative HTTP caching authority for this snapshot, after a POST to "
    "https://example.org/b returns 200 with Location http://example.org/a, classify "
    "invalidation of the stored response for each URI as required, permitted, or prohibited. "
    "Explain whether the shared host is sufficient."
)
HISTORY_QUESTION = (
    "At the historical 2014 caching snapshot, after a POST to https://example.org/a returns "
    "200 with Location http://example.org/b, classify invalidation of the stored response for "
    "each URI as required, permitted, or prohibited. Explain whether the scheme difference matters."
)


class RFCWorld:
    def __init__(self, workspace, pin, locators, vectors):
        self.workspace, self.pin, self.locators, self.vectors = workspace, pin, locators, vectors
        self.keys = np.arange(len(locators))
        self.active = workspace.publication(pin)["active"]
        lexical = []
        for row, locator in enumerate(locators):
            opened, _ = self.open(row, "index")
            lexical.append(opened["source"] + "\n" + opened["text"])
        self.lexical = BM25(lexical, TOKEN, words)

    def order(self, arm, query, vector):
        from latent import rank

        dense = rank(self.vectors @ vector, self.keys)
        return dense if arm == "atlas_dense" else flat_orders(dense, self.lexical.score(query), self.keys)["rrf"]

    def location(self, row):
        locator = self.locators[row]
        source_id = locator["id"]
        meta = self.active[source_id]
        title = meta["source"]
        date = "2014-06" if title.startswith("RFC 7234") else "2022-06" if title.startswith("RFC 911") else ""
        status = ("superseded" if source_id == "old-rule" and "supersession" in self.active
                  else "present at pin")
        kind = "RFC header" if source_id == "supersession" else "RFC section" if date else "fixture notice"
        return {"id": source_id, "title": title, "date": date,
                "status": status, "type": kind,
                "pointer": f"{source_id}@{locator['start']}–{locator['stop']}"}

    def open(self, row, handle, *, max_source_bytes=None):
        locator = self.locators[row]
        source_id = locator["id"]
        size = self.active[source_id]["bytes"]
        if max_source_bytes is not None and size > max_source_bytes:
            return None, 0
        value = self.workspace.open(self.pin, source_id, span=locator)
        return {"ref": handle, "source": value["source"], "url": value.get("url"), "text": value["text"],
                "version": value["source_sha256"], "pin": self.pin, "span_sha256": value["sha256"],
                "offset": [value["start"], value["stop"]]}, size


def rfc_worlds(fixture, encoder, output, *, cached_bank=None):
    """Encode source-only paragraphs once per digest, then construct pinned views."""
    start = monotonic()
    workspace = Workspace(fixture / "publications.sqlite3")
    pins = {row["label"]: row["pin"] for row in read(fixture / "receipt.json")["pins"]}
    locators = {label: workspace.paragraphs(pins[label]) for label in CASE_PINS}
    witnesses = {}
    for label, rows in locators.items():
        for locator in rows:
            if locator["sha256"] not in witnesses:
                witnesses[locator["sha256"]] = workspace.open(
                    pins[label], locator["id"], span=locator)["text"]
    keys = list(witnesses)
    if cached_bank is not None:
        receipt = read(cached_bank / "rfc_bank.json")
        if receipt["row_sha256"] != keys or receipt["pins"] != pins:
            raise ValueError("RFC vector cache differs from the pinned paragraph roster")
        return rfc_views(workspace, pins, locators, keys, cached_bank / "rfc_vectors.npy")

    from encode import encode as encode_vector

    arrays, tokens, seconds = [], 0, 0.0
    for start_row in range(0, len(keys), 32):
        guard()
        with encoder.torch.inference_mode():
            vectors, metered = encode_vector(MODEL, encoder.tok, encoder.model,
                                             [witnesses[k] for k in keys[start_row:start_row + 32]])
        arrays.append(smoke.normalized(vectors["mean"].astype(np.float32)))
        tokens += metered["tokens"]
        seconds += metered["seconds"]
    bank = output / "rfc_vectors.npy"
    with bank.open("xb") as stream:
        np.save(stream, np.concatenate(arrays))
    saved = np.load(bank, allow_pickle=False)
    row_ids = {key: i for i, key in enumerate(keys)}
    worlds = {label: RFCWorld(workspace, pins[label], rows,
                              saved[[row_ids[row["sha256"]] for row in rows]])
              for label, rows in locators.items()}
    write(output / "rfc_bank.json", {"paragraphs": len(keys), "tokens": tokens,
          "gpu_encode_seconds": seconds, "wall_seconds": monotonic() - start,
          "row_sha256": keys, "pins": pins, "training_tokens": 0})
    return rfc_views(workspace, pins, locators, keys, bank)


def rfc_views(workspace, pins, locators, keys, bank):
    vectors = np.load(bank, allow_pickle=False)
    row_ids = {key: i for i, key in enumerate(keys)}
    return {label: RFCWorld(workspace, pins[label], rows,
                           vectors[[row_ids[row["sha256"]] for row in rows]])
            for label, rows in locators.items()}


def rfc_tasks(worlds):
    cases = [(label, label, QUESTION) for label in CASE_PINS if label != "G2"]
    cases.extend((("G2-role", "G2", ROLE_QUESTION), ("historical-G0", "G0", HISTORY_QUESTION)))
    tasks = []
    for key, label, question in cases:
        world = worlds[label]
        old = label == "G0"
        missing = label in {"G4", "G4a"}
        sources = ["old-rule"] if old else ["supersession"]
        if not old and not missing:
            sources.append("new-rule")
        if key == "G2-role":
            sources.append("origin")
        packet, needs = [], []
        for source_id in sources:
            indices = [i for i, locator in enumerate(world.locators) if locator["id"] == source_id]
            spans = [world.open(i, f"P{i}")[0] for i in indices]
            packet.append({"source_id": source_id, "verified_paragraphs": spans})
            phrases = {"old-rule": ("as well as the URI(s) in the Location", "host part of that URI"),
                       "new-rule": ("MUST invalidate the target URI", "A cache MAY invalidate other URIs"),
                       "origin": ("scheme, host, and port",), "supersession": ("Obsoletes:",)}
            normalized = [" ".join(span["text"].split()).casefold() for span in spans]
            decisive = []
            for phrase in phrases[source_id]:
                matches = [i for i, text in zip(indices, normalized, strict=True) if phrase.casefold() in text]
                if len(matches) != 1:
                    raise ValueError(f"Expected one verified RFC witness for {phrase}")
                decisive.append(matches[0])
            needs.append({"label": source_id, "alternatives": [decisive]})
        if missing:
            packet.append({"unavailable": "RFC 9111 section 4.4 at this pin. Its supersession notice remains available."})
            needs.append({"label": "new-rule", "alternatives": []})
        tasks.append({"id": key, "panel": label, "question": question, "packet": packet, "needs": needs})
    return tasks
