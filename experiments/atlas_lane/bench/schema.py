"""Shared, label-free retrieval inputs and curator-only task annotations."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import os
import re


FORBIDDEN = re.compile(
    r"confirm|holdout|sealed|(?<![a-z])(?:secrets?|credentials?|id_rsa|id_ed25519)(?![a-z])",
    re.I,
)
PRIVATE_NAMES = {".git", ".env", ".claude", ".irys", ".mcp.json", "__pycache__",
                 "internal_agenda.md", "node_modules", ".venv"}
KEY_MATERIAL = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|"
    r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}|AIza[A-Za-z0-9_-]{35}|"
    r"AKIA[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{32,}|github_pat_[A-Za-z0-9_]{30,})\b"
)


def allowed(path: Path) -> bool:
    return all(not FORBIDDEN.search(piece) and piece.casefold() not in PRIVATE_NAMES
               and not piece.casefold().startswith(".env.")
               and Path(piece).suffix.casefold() not in {".pem", ".pfx", ".key", ".kdbx"}
               for piece in path.parts)


def checked(path: Path, root: Path | None = None) -> Path:
    if not allowed(path):
        raise ValueError(f"Excluded path: {path.name}")
    resolved = path.resolve(strict=True)
    if not allowed(resolved) or (root is not None and not resolved.is_relative_to(root.resolve())):
        raise ValueError(f"Excluded resolved source: {path.name}")
    return resolved


def walk(root: Path, exts: set[str]):
    root = checked(root)
    for directory, dirs, names in os.walk(root, followlinks=False):
        parent = Path(directory)
        dirs[:] = sorted(name for name in dirs if allowed(parent / name)
                         and not is_link(parent / name))
        yield from (parent / name for name in sorted(names)
                    if Path(name).suffix.lower() in exts and allowed(parent / name)
                    and not is_link(parent / name))


def is_link(path: Path) -> bool:
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def read(path: Path, root: Path | None = None) -> str:
    return checked(path, root).read_text(encoding="utf-8-sig")


def digest(value) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    source: str
    title: str = ""
    turn_spans: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class Evidence:
    label: str
    ids: tuple[str, ...]
    # "any" is used for a curated group of equivalent or representative sources.
    mode: str = "all"


@dataclass(frozen=True)
class Task:
    id: str
    question: str
    evidence: tuple[Evidence, ...]
    rubric: str = ""
    gold: object = None
    exact: str | None = None
    external_judge_ok: bool = False
    tags: tuple[str, ...] = ()


@dataclass
class Corpus:
    id: str
    documents: dict[str, Document]
    tasks: list[Task]

    def validate(self) -> None:
        if not self.documents or not self.tasks:
            raise ValueError(f"{self.id}: empty corpus or task list")
        if len({t.id for t in self.tasks}) != len(self.tasks):
            raise ValueError(f"{self.id}: duplicate tasks")
        for key, doc in self.documents.items():
            if key != doc.id or not doc.text.strip():
                raise ValueError(f"{self.id}: invalid document {key}")
        for task in self.tasks:
            if not task.question.strip() or not (task.rubric or task.exact):
                raise ValueError(f"{task.id}: missing question or grading contract")
            for group in task.evidence:
                if (not group.ids or any(not uid for uid in group.ids) or group.mode not in {"any", "all"} or len(set(group.ids)) != len(group.ids)
                        or not set(group.ids) <= self.documents.keys()):
                    raise ValueError(f"{task.id}: invalid evidence group {group.label}")



@dataclass(frozen=True)
class Unit:
    """A half-open Unicode span in the decoded source object."""

    id: str
    document_id: str
    source: str
    start: int
    end: int
    text: str


# Newlines also preserve independent source rows in tables and bibliographies.
_UNIT_BOUNDARY = re.compile(r"\r\n?|\n|(?<=[.!?。！？])(?:(?<=。)|(?<=！)|(?<=？)|[ \t]+(?=[A-Z0-9“\"(]))")


def evidence_units(document: Document, *, turn=False):
    text = document.text
    if turn and document.turn_spans:
        ranges = document.turn_spans
    else:
        cuts = list(_UNIT_BOUNDARY.finditer(text))
        ranges = zip([0, *(m.end() for m in cuts)], [*(m.start() for m in cuts), len(text)])
    for left, right in ranges:
        body = text[left:right]
        start = left + len(body) - len(body.lstrip())
        end = left + len(body.rstrip())
        if start < end and any(c.isalnum() for c in text[start:end]):
            yield Unit(f"{document.id}:{start}:{end}", document.id, document.source,
                       start, end, text[start:end])

