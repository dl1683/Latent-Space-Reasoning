"""Scores pairs of texts for contradiction, entailment and neutrality, once, in a process that then exits.

Run as `python -m atlas.nli_worker`: one JSON request on stdin, one JSON answer on stdout, exit code 0 for every answer.
    {"custody": {...}, "pairs": [{"edge_id": ..., "premise": ..., "hypothesis": ...}], "max_pairs": 64, "clauses": false}
`custody` comes back unchanged. `model_spec` in the answer is `compute_nli_model_spec` of the exact bytes that ran, so a
caller that computed the same one before and after knows which model gave the scores.

With `"clauses": true` the two texts of a pair may be whole passages. Each is split into statements; a statement the other
text also makes is left out, and up to `MAX_CLAUSE_PAIRS` pairs of statements about the same thing are scored. The row
of a pair is its most contradictory pair of statements, with their character ranges. A pair without any comparable
statements has no scores: it is listed in `unscored` instead.

The model is an INT8 ONNX DeBERTa-v3-xsmall NLI export that must already be on this computer: the folder named by
ATLAS_NLI_MODEL_DIR if that is set, else the Hugging Face cache. Nothing is downloaded, and a network path, or a link to
one, is refused before anything looks at it; without a model the status is `unavailable`. Until something is scored only
the standard library is imported.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, NamedTuple, Sequence

from ._moonshine import _safe_local_path

MAX_BYTES, MAX_PAIRS, MAX_TOKENS, THREADS = 4 * 1024 * 1024, 64, 256, 2
MAX_CLAUSE_PAIRS, MAX_CLAUSES, MAX_CLAUSE_CHARS, AGREEING_OVERLAP = 4, 64, 600, 0.65
MODEL_DIR_ENV = "ATLAS_NLI_MODEL_DIR"
REPOS = ("cross-encoder/nli-deberta-v3-xsmall", "Xenova/nli-deberta-v3-xsmall")
INT8_NAMES = ("*int8*.onnx", "*quantized*.onnx")
FIELDS = {"contradiction": "nli_contra", "entailment": "nli_entail", "neutral": "nli_neutral"}


class Model(NamedTuple):
    onnx: Path
    tokenizer: Path
    fields: tuple[str, ...]  # the answer field of each output column


def _local(path: Path) -> Path:
    """The safe local target of `path`; else `OSError`, before anything looks at it."""
    if (local := _safe_local_path(path)) is None:
        raise PermissionError("the model is on another computer")
    return local


def _folders() -> Iterator[Path]:
    if chosen := os.environ.get(MODEL_DIR_ENV):
        yield Path(chosen)
        return
    home = os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(home) / "hub")
    for repo in REPOS:
        try:
            yield from sorted(_local(hub / f"models--{repo.replace('/', '--')}" / "snapshots").glob("*"))
        except OSError:
            continue


def _label_fields(folder: Path) -> tuple[str, ...]:
    """The answer field of each output column, as the model's own config names them; an error unless all three are there."""
    labels = json.loads(_local(folder / "config.json").read_text("utf-8"))["id2label"]
    fields = tuple(FIELDS[str(labels[str(i)]).lower()] for i in range(len(labels)))
    if sorted(fields) != sorted(FIELDS.values()):
        raise ValueError("the model config does not name contradiction, neutral and entailment once each")
    return fields


def find_model() -> Model | None:
    """The first folder with an INT8 model, a tokenizer and a config that names all three output columns."""
    for folder in _folders():
        try:
            places = _local(folder), _local(folder / "onnx")
            found = [_local(p) for name in INT8_NAMES for sub in places for p in sorted(sub.glob(name))]
            fields, tokenizer = _label_fields(folder), _local(folder / "tokenizer.json")
            if found and tokenizer.is_file():
                return Model(found[0], tokenizer, fields)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return None


# --- which model, exactly ---

def _model_spec(onnx_sha256: str, tokenizer_sha256: str, fields: Sequence[str], max_length: int, threads: int) -> dict[str, Any]:
    spec = {"onnx_sha256": onnx_sha256, "tokenizer_sha256": tokenizer_sha256,
            "labels": {label: list(fields).index(field) for label, field in FIELDS.items()},
            "max_length": max_length, "threads": threads, "enable_cpu_mem_arena": False, "enable_mem_pattern": False}
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    return {**spec, "fingerprint": f"onnx:nli:{hashlib.sha256(canonical.encode()).hexdigest()}"}


def _file_sha256(path: str | Path) -> str:
    if (path := _safe_local_path(path)) is None:
        raise ValueError("network path not allowed")
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def compute_nli_model_spec(model_path: str | Path, tokenizer_path: str | Path, *, max_length: int = MAX_TOKENS,
                           threads: int = THREADS, labels: Sequence[str] | None = None) -> dict[str, Any]:
    """Everything that decides a score: the SHA-256 of the model and of the tokenizer, which output column means what, and
    the inference settings, with one `fingerprint` over all of it. Plain JSON values, so it compares equal after a round
    trip. It reads both files whole on every call, because a size and a date do not identify them; it loads no model.

    `labels` is `Model.fields`; by default it is read from the `config.json` beside the tokenizer. OSError or ValueError
    (or KeyError) when a file is missing or the labels are not the three expected ones."""
    if labels is None:
        if (config := _safe_local_path(Path(tokenizer_path).parent / "config.json")) is None:
            raise ValueError("network path not allowed")
        fields = _label_fields(config.parent)
    else:
        fields = tuple(labels)
    if sorted(fields) != sorted(FIELDS.values()):
        raise ValueError("labels must name each of the three answer fields once")
    return _model_spec(_file_sha256(model_path), _file_sha256(tokenizer_path), fields, max_length, threads)


# --- statements ---

_FENCE = re.compile(r"^[ \t]*(```|~~~).*?(?:^[ \t]*\1[^\n]*$|\Z)", re.M | re.S)
_BREAK = re.compile(r"""[.!?]["')\]*_]*\s+(?![a-z\s])|;\s+|\n[ \t\r]*(?=\n)|\n(?=[ \t>]*(?:[-*+•|#]|\d+[.)]\s|\([a-z0-9]{1,4}\)\s))"""
                    r"""|(?P<own>^[ \t]*(?:\#[^\n]*|[^\n]*\n[ \t]*(?:={3,}|-{3,})[ \t]*|\w[\w -]{0,30}:[ \t][^\n.!?;]{1,80})(?:\n|\Z))""",
                    re.M)  # `own`: a heading or a `Name: value` line, which is a piece by itself
# A footer's page number: alone on its line, or set apart from what is before it. In "Sign on page 1 of 5" it is neither.
_PAGE = re.compile(r"(?:(?:\A|\r?\n[ \t]*\r?\n))[ \t]*page[ \t]+\d+(?:[ \t]*(?:of|/)[ \t]*\d+)?[ \t\r]*(?=\r?\n[ \t]*\r?\n|\r?\n?\Z)"
                   r"|(?<= {4})page[ \t]+\d+(?:[ \t]*(?:of|/)[ \t]*\d+)?[ \t\r]*$"
                   r"|[ \t]*[-–—|•][ \t]*page[ \t]+\d+[ \t]*(?:of|/)[ \t]*\d+[ \t\r]*$", re.I | re.M)
_OWN_ID = re.compile(r"(?:^|(?<=\s))(?:(?:document|doc|circular|advisory|bulletin|memo|policy)"
                     r"(?P<label>[ \t]+(?:id|identifier|code|number|no\.?))|circular|advisory|bulletin|memo):?[ \t]+(?P<id>[^\s.!?;]*[\d/](?:\S*[^\s.!?;])?)$", re.I)
# A header line about the document itself, set in two columns: `Effective date    4 May 2026`.
_FIELD = re.compile(r"(?:(?:document|doc)[ \t]+)?(?:title|subject|version|revision|owner|author|classification|review cycle|issuing institution"
                    r"|(?:issued|approved|prepared) by|(?:(?:effective|issue|review|revision|approval)[ \t]+)?date)(?:[ \t]{2,}|\t|[ \t]*$)", re.I)
_BRIEF = re.compile(r"version|revision|(?:[a-z]+[ \t]+)?date", re.I)  # labels of a number or a date, which is short
_CLAUSE = frozenset("is are was were be been being has have had do does did must shall should will would can cannot could may might "
                    "allow allows apply applies get gets mandate mandates need needs permit permits receive receives require requires".split())
# How the word before "advisory 003" ends when it is part of a name; in "Vendors track advisory 12" it is a verb.
_NAMING = re.compile(r"\w{4,}ing|\w+(?:[ts]ion|ty|cy|ment|[ae]nce)|branch|credit|health|travel")
_CITES = re.compile(r"\b(?:accept|adopt|amend|appl[yi]|approv|breach|check|cit|compl[yi]|consult|enforc|follow|honou?r|implement|mandat|meet|need|obey|observ|read|refer"
                    r"|repeal|replac|requir|respect|revok|satisf|see|sign|supersed|us|violat)(?:e|s|es|ed|d|ing|cable)?\b", re.I)
_HEADING = re.compile(r"[ \t>]*\#|[^\n]*\n[ \t]*(?:={3,}|-{3,})\s*\Z")
_MARKS = re.compile(r"(?:[\s>*_•|]|[-+](?=\s)|\d+[.)](?=\s))+(?=\S)")
_WORD = re.compile(r"\w+(?:[-.,:/'’]\w+)*%?")
_STOP = frozenset("a an the and or but if of in on at to for from by with as is are was were be been being it its this that these "
                  "those there which who whom whose shall should will would must may might can could do does did has have had "
                  "not no nor never neither none cannot without than then so such any all each every also".split())
_NEGATION = frozenset("not no nor never neither none nothing cannot without".split())


class Clause(NamedTuple):
    start: int  # characters of the text it was cut from
    end: int
    text: str  # on one line


def split_clauses(text: str) -> list[Clause]:
    """The statements of `text`: sentences, list items and table rows. Headings, code blocks, lead-ins that end with a colon
    and scraps of fewer than four words state nothing by themselves and are left out, as is the page number of a footer."""
    for rule in (_FENCE, _PAGE):
        text = rule.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)
    cuts, out = [0], []
    for m in _BREAK.finditer(text):
        cuts += [m.start(), m.end()] if m["own"] else [m.end()]
    for a, b in zip(cuts, [*cuts[1:], len(text)]):
        piece = text[a:b]
        if _HEADING.match(piece):
            continue
        a += marks.end() if (marks := _MARKS.match(piece)) else 0
        b = min(b, a + MAX_CLAUSE_CHARS)
        line = " ".join(text[a:b].replace("|", " ").split())
        words = _WORD.findall(line)
        if len(words) < 4 or line.endswith(":") or len(_content(words)) < 2:
            continue
        out.append(Clause(a, a + len(text[a:b].rstrip()), line))
        if len(out) == MAX_CLAUSES:
            break
    return out


def _content(words: Sequence[str]) -> set[str]:
    return {w.lower() for w in words} - _STOP


def _polarity(words: Sequence[str]) -> int:
    return sum(w.lower() in _NEGATION or w.lower().replace("’", "'").endswith("n't") for w in words) % 2


def _numbers(words: Sequence[str]) -> set[str]:
    return {w for w in words if w[0].isdigit()}


def _overlap(a: set[str], b: set[str]) -> float:
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


def _is_field(line: str) -> bool:
    """Is `line` a label and its value? "Version   3.8 is required" is a statement, however wide the gap in it."""
    if not (m := _FIELD.match(line)):
        return False
    words = _WORD.findall(line[m.end():])
    low = [w.lower() for w in words if w != "May"]  # the month is metadata; every other spelling is case-insensitive
    return _CLAUSE.isdisjoint(low) and not (_BRIEF.match(m[0]) and (len(words) > 4 or not _STOP.isdisjoint(low)))


class _Header(NamedTuple):
    name: str  # the identifier of the document
    title: str  # what a one-line title says before it; "" for a block
    others: frozenset[str]  # its lines that are not about the document itself
    bare: bool  # several lines, all of them about the document


def _header(raw: str) -> _Header | None:
    """What `raw` says when it is the header of a document: a title such as "Safety advisory 003", or a block with a line
    `Document code X-1`."""
    rows = map(str.strip, re.sub(r"\n[ \t]{12,}(?=\S)", " ", raw).strip().splitlines())  # a far indent goes on with the line above
    lines = ["" if _is_field(s) else " ".join(s.split()) for s in rows]
    found = [m for s in lines if (m := _OWN_ID.search(s))]
    if own := next((m for m in found if m["label"] and not m.start()), None):
        others = frozenset(s.lower() for s in lines if s and s != own.string)
        return _Header(own["id"].lower(), "", others, len(lines) > 1 and not others)
    if len(lines) != 1 or not found:
        return None
    title = lines[0][:found[0].start("id")].lower()  # a name: no verb, no "must", no "under policy 12", no number of its own
    words = _WORD.findall(lines[0][:found[0].start()].lower())
    sentence = (not words or len(words) > 6 or any(map(str.isdigit, title)) or not _NAMING.fullmatch(words[-1]) or _CITES.search(lines[0])
                or set(words) & (_CLAUSE | _STOP - {"and", "of", "for"}) or any(re.search(r"[^s]s$", w) for w in words[:-1]))
    return None if sentence else _Header(found[0]["id"].lower(), title, frozenset(), False)


def _only_names_differ(a: _Header | None, b: _Header | None) -> bool:
    """Is there nothing to compare but the names of two documents? "Advisory 003" does not contradict "Advisory 033", and a
    header with nothing else in it does not contradict a statement. Two titles must be the same up to the name."""
    if a and b:
        return a.name != b.name and (not (a.title and b.title) or a.title == b.title) and (a.others <= b.others or b.others <= a.others)
    return bool(a and a.bare or b and b.bare)


def aligned_clause_pairs(text_a: str, text_b: str, *, limit: int = MAX_CLAUSE_PAIRS,
                         agreeing: float = AGREEING_OVERLAP) -> list[tuple[Clause, Clause]]:
    """Up to `limit` pairs of statements about the same thing, the most alike first, each statement used once.

    A statement with an agreeing counterpart in the other text is not compared with anything: it is not in dispute, and
    beside some other statement it would only look like a contradiction. Counterparts agree when they share at least
    `agreeing` of their words, name the same numbers, are both negated or both not, and one of them adds or drops words but
    does not swap one for another: "is open" and "is closed" share most words and still need the model. Headers that
    only name two documents are not compared, and keep nothing else from being compared."""
    parsed = [[(c, w := _WORD.findall(c.text), {x.lower() for x in w}, _content(w)) for c in split_clauses(t)] for t in (text_a, text_b)]
    names = [[_header(t[row[0].start:row[0].end]) for row in rows] for t, rows in zip((text_a, text_b), parsed)]
    settled: tuple[set[int], set[int]] = set(), set()
    ranked = []
    for i, (_, wa, all_a, a) in enumerate(parsed[0]):
        for j, (_, wb, all_b, b) in enumerate(parsed[1]):
            if _only_names_differ(names[0][i], names[1][j]):
                continue
            shared = _overlap(all_a, all_b)
            if shared >= agreeing and _numbers(wa) == _numbers(wb) and _polarity(wa) == _polarity(wb) and (a <= b or b <= a):
                settled[0].add(i)
                settled[1].add(j)
            elif len(a & b) >= 2 and _overlap(a, b) >= 0.3:
                ranked.append((-len(a & b) / len(a | b), -shared, i, j))
    pairs = []
    for *_, i, j in sorted(ranked):
        if len(pairs) < limit and i not in settled[0] and j not in settled[1]:
            settled[0].add(i)
            settled[1].add(j)
            pairs.append((parsed[0][i][0], parsed[1][j][0]))
    return pairs


Scorer = Callable[[Sequence[tuple[str, str]]], Sequence[Mapping[str, Any]]]


def score_clause_pairs(text_a: str, text_b: str, scorer: Scorer, *, limit: int = MAX_CLAUSE_PAIRS) -> dict[str, Any] | None:
    """The scores of the most contradictory of the `aligned_clause_pairs`, with where its two statements are; None when
    there is nothing to compare. `scorer` maps `(premise, hypothesis)` pairs to rows of scores: see `load_scorer`."""
    if not (pairs := aligned_clause_pairs(text_a, text_b, limit=limit)):
        return None
    rows = scorer([(a.text, b.text) for a, b in pairs])
    best = max(range(len(pairs)), key=lambda n: (rows[n]["nli_contra"], rows[n]["nli_entail"], -n))
    a, b = pairs[best]
    return {**rows[best], "clause_pairs": len(pairs), "premise_span": [a.start, a.end], "hypothesis_span": [b.start, b.end]}


# --- requests ---

def parse_request(raw: bytes) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """`(custody, pairs, clauses)`, or ValueError. Too many pairs is an error: a pair is never dropped without saying so."""
    if len(raw) > MAX_BYTES:
        raise ValueError(f"the request is over {MAX_BYTES} bytes")
    request = json.loads(raw)
    if not isinstance(request, dict) or not isinstance(request.get("custody"), dict):
        raise ValueError("the request must be an object with a `custody` object")
    pairs, cap, clauses = request.get("pairs"), request.get("max_pairs", MAX_PAIRS), request.get("clauses", False)
    if type(clauses) is not bool:
        raise ValueError("clauses must be true or false")
    if type(cap) is not int or not 1 <= cap <= MAX_PAIRS:
        raise ValueError(f"max_pairs must be an integer from 1 to {MAX_PAIRS}")
    if not isinstance(pairs, list) or len(pairs) > cap:
        raise ValueError(f"pairs must be a list of at most {cap}")
    for pair in pairs:
        if not (isinstance(pair, dict) and type(pair.get("edge_id")) in (str, int)
                and all(isinstance(pair.get(k), str) and pair[k].strip() for k in ("premise", "hypothesis"))):
            raise ValueError("each pair needs an edge_id and a non-empty premise and hypothesis")
    return request["custody"], pairs, clauses


def load_scorer(model: Model) -> tuple[dict[str, Any], Scorer]:
    """`(model_spec, scorer)`. One pair per run: INT8 scales are set per batch, so neighbours would change a score."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # unused here, and each extra thread commits tens of MiB
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    model_bytes, tokenizer_bytes = model.onnx.read_bytes(), model.tokenizer.read_bytes()  # hash exactly what runs
    spec = _model_spec(*(hashlib.sha256(b).hexdigest() for b in (model_bytes, tokenizer_bytes)), model.fields, MAX_TOKENS, THREADS)
    tokenizer = Tokenizer.from_buffer(tokenizer_bytes)
    tokenizer.no_padding()
    tokenizer.enable_truncation(spec["max_length"], strategy="longest_first")
    options = ort.SessionOptions()
    options.enable_cpu_mem_arena, options.enable_mem_pattern = spec["enable_cpu_mem_arena"], spec["enable_mem_pattern"]
    options.intra_op_num_threads, options.inter_op_num_threads = spec["threads"], 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(model_bytes, sess_options=options, providers=["CPUExecutionProvider"])
    inputs = {i.name for i in session.get_inputs()}

    def scorer(pairs: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
        rows = []
        for premise, hypothesis in pairs:
            text = tokenizer.encode(premise, hypothesis)
            feed = {"input_ids": text.ids, "attention_mask": text.attention_mask, "token_type_ids": text.type_ids}
            feed = {k: np.asarray([v], np.int64) for k, v in feed.items() if k in inputs}
            logits = np.asarray(session.run(None, feed)[0], np.float64)
            if logits.shape != (1, len(model.fields)) or not np.isfinite(logits).all():
                raise RuntimeError(f"unusable model output of shape {logits.shape}")
            odds = np.exp(logits[0] - logits[0].max())
            rows.append({"truncated": bool(text.overflowing),
                         **{k: round(float(p), 6) for k, p in zip(model.fields, odds / odds.sum())}})
        return rows

    return spec, scorer


def score(model: Model, pairs: list[dict[str, Any]], clauses: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]], list[Any]]:
    """`(model_spec, results, unscored)`; the last holds the edge ids of pairs without comparable statements."""
    spec, scorer = load_scorer(model)
    results, unscored = [], []
    for pair in pairs:
        texts = pair["premise"], pair["hypothesis"]
        row = score_clause_pairs(*texts, scorer) if clauses else scorer([texts])[0]
        if row is None:
            unscored.append(pair["edge_id"])
        else:
            results.append({"edge_id": pair["edge_id"], **row})
    return spec, results, unscored


def answer(raw: bytes) -> dict[str, Any]:
    custody, status = None, "invalid_request"
    try:
        custody, pairs, clauses = parse_request(raw)
        status, spec, results, unscored = "failed", None, [], []
        if (model := find_model()) is None:
            status = "unavailable"
        else:
            try:
                spec, results, unscored = score(model, pairs, clauses)
                status = "ok"
            except ImportError:  # onnxruntime or tokenizers is not installed
                status = "unavailable"
        return {"ok": True, "status": status, "model_spec": spec, "custody": custody, "results": results, "unscored": unscored}
    except Exception as exc:  # noqa: BLE001 - the caller gets a reason, not a traceback
        return {"ok": False, "status": status, "model_spec": None, "custody": custody, "results": [], "unscored": [],
                "error": f"{type(exc).__name__}: {exc}"[:500]}


def main() -> int:
    wire = os.dup(1)  # the answer owns the real stdout; anything a library prints goes to stderr
    os.dup2(2, 1)
    with os.fdopen(wire, "wb") as out:
        reply = answer(sys.stdin.buffer.read(MAX_BYTES + 1))
        out.write(json.dumps(reply, separators=(",", ":")).encode("ascii") + b"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
