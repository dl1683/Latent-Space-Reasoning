"""Path-free behaviour logs for one task run several ways (without Atlas, with Atlas, and in rounds that still run it,
with Atlas plus the guide's instruction), from Claude Code stream-json or OpenCode json event files.

Nothing here prints a path, code, search term or task text: files become labels F1, F2, ... in order of first
appearance (the same label is the same file in every round), and ★ marks a file the real fix changed.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from leakcheck import EXTENSIONS

# What a step shows for a file that is none of the task's files. Each starts with a NUL, which no file name can hold,
# so a real file can never pass for one of these and be shown under its own name.
OUTSIDE, SAVED, NEW = "\0outside", "\0saved", "\0new"
PLACEHOLDERS = {OUTSIDE: "(file outside the task)", SAVED: "(saved tool output)", NEW: "(new file)"}
ARM_TITLES = {"without": "without Atlas", "with": "with Atlas, not told to use it",
              "told": "with Atlas and the setup guide's instruction"}
P_WRITE, P_READ = 8e-6, 0.2e-6  # Opus 5.5 list prices per token; Sonnet is half
SEARCH_TOOLS = ("Search", "Find files", "List")
ATLAS_TOOLS = ("Atlas map", "Atlas open", "Atlas changes", "Atlas trace", "Atlas")


def tool_kind(name: str) -> str:
    n = name.lower()
    for pre in ("mcp__atlas__", "atlas_atlas_", "atlas_"):
        if n.startswith(pre):
            n = "atlas_" + n[len(pre):].removeprefix("atlas_")
            break
    return {"read": "Read", "grep": "Search", "glob": "Find files", "list": "List", "ls": "List", "edit": "Edit",
            "multiedit": "Edit", "patch": "Edit", "write": "Write", "atlas_map": "Atlas map", "atlas_open": "Atlas open",
            "atlas_changes": "Atlas changes", "atlas_trace": "Atlas trace", "atlas_orient": "Atlas", "task": "Subagent",
            "todowrite": "Todo list", "todoread": "Todo list", "invalid": "Invalid tool call", "websearch": "Web search",
            "webfetch": "Web search", "skill": "Skill"}.get(n, "Other")


ATLAS_ERRORS = ("stale_generation", "stale_source", "secret_refused", "source_unavailable", "verification_failed",
                "internal_error", "invalid_unit_count", "invalid_summary", "unverified", "busy", "reply_too_large",
                "text_too_long", "invalid_arguments", "invalid_pointer", "index_not_ready", "indexing",
                "history_unavailable", "refresh_incomplete", "stale_cursor", "stale_media_pointer", "media_changed",
                "media_not_indexed", "visual_input_malformed", "visual_input_too_large", "visual_payload_too_large",
                "visual_busy", "visual_uninspected_pixels", "visual_unsupported_type", "semantic_unsupported_type",
                "semantic_not_read", "unsupported_file_name")  # the codes atlas/mcp_living.py raises
MEDIA_KINDS = {"video": "video", "audio": "audio", "pdf": "pdf page", "image": "image"}


def media_kind(ptr_id: str, modality=None) -> str | None:
    """'video', 'audio', 'pdf page', 'image' or 'media' for an Atlas media pointer (mptr:...), None for a text one.
    The kind is the pointer's fragment (#video:t=4.000), or the modality Atlas gave for it when it has none."""
    if not ptr_id.startswith("mptr:"):
        return None
    frag = ptr_id.split("#", 1)[1].split(":", 1)[0] if "#" in ptr_id else str(modality or "")
    return MEDIA_KINDS.get(frag, "media")
KNOWN_TOOL_NAMES = {"atlas_map", "atlas_open", "atlas_changes", "atlas_trace", "atlas_orient", "read", "grep", "glob",
                    "edit", "write", "list", "bash", "task", "todowrite", "webfetch", "websearch"}


def atlas_error(out: str) -> str | None:
    try:
        j = json.loads(out)
    except (json.JSONDecodeError, TypeError):
        return None
    if isinstance(j, dict) and j.get("error"):
        e = str(j["error"])
        return e if e in ATLAS_ERRORS else "other"
    return None


def file_ext(rel: str) -> str:
    """A file's extension, lower-case, when it is a known public one (py, pdf, mp4, ...), "other" when it is not (a
    suffix such as config.tenant123 can be a name of its own), "" when there is none."""
    ext = os.path.splitext(rel)[1].lstrip(".").lower()
    return ext if ext in EXTENSIONS else "other" if ext else ""


class Labels:
    """F1, F2, ... in order of first appearance, with ★ for a file the answer or fix needs and the file's extension
    when it is a known public one; never a file's own name or suffix."""

    def __init__(self, fix_files: set[str]):
        self.ids: dict[str, str] = {}
        self.fix = fix_files

    def __call__(self, rel: str) -> str:
        if rel in PLACEHOLDERS:
            return PLACEHOLDERS[rel]
        if rel not in self.ids:
            self.ids[rel] = f"F{len(self.ids) + 1}"
        ext = file_ext(rel)
        return f"{self.ids[rel]}{'★' if rel in self.fix else ''} ({'other ext' if ext == 'other' else ext or 'no ext'})"


def rel_path(p, work: Path, known: set[str]) -> str | None:
    p = str(p or "").strip().replace("\\", "/")  # Windows paths compare with forward slashes
    if not p:
        return None
    for prefix in (str(work).replace("\\", "/") + "/", str(work.resolve()).replace("\\", "/") + "/"):
        if p.startswith(prefix) or (os.name == "nt" and p.lower().startswith(prefix.lower())):
            p = p[len(prefix):]
    p = p[2:] if p.startswith("./") else p
    return p if p in known else None


def files_in(text: str, work: Path, known: set[str]) -> list[str]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        for cand in (line, line.rstrip(":"), line.split(":", 1)[0]):
            r = rel_path(cand, work, known)
            if r:
                if r not in out:
                    out.append(r)
                break
    return out


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(x.get("text", "") for x in content if isinstance(x, dict))
    return ""


def new_step(kind: str, inp: dict, ctx: int, work: Path, known: set[str], label: Labels, ptr_map: dict) -> dict:
    s = {"tool": kind, "ctx": ctx, "files": [], "detail": "", "input": inp}
    fp = inp.get("file_path") or inp.get("filePath") or ""
    if kind in ("Read", "Edit", "Write"):
        r = rel_path(fp, work, known)
        if r is None and kind == "Read" and str(fp).rstrip("/") in (str(work), str(work.resolve())):
            s["tool"], kind = "List", "List"
        else:
            s["files"] = [r or (SAVED if "tool-results" in str(fp) else NEW if kind == "Write" else OUTSIDE)]
        if kind == "Read" and (inp.get("offset") or inp.get("limit")):
            s["detail"] = f"from line {inp.get('offset') or 1}"
        if kind == "Edit":
            old = inp.get("old_string", inp.get("oldString", ""))
            new = inp.get("new_string", inp.get("newString", ""))
            s["detail"] = f"{len(str(old).splitlines())} lines -> {len(str(new).splitlines())} lines"
        if kind == "Write":
            s["detail"] = f"{len(str(inp.get('content', '')).splitlines())} lines written"
    if kind in ("Search", "Find files", "List"):
        scope = inp.get("path")
        r = rel_path(scope, work, known) if scope else None
        s["scope"] = (f"in {label(r)}" if r else "in a folder" if scope and str(scope).rstrip("/") not in
                      (str(work), str(work.resolve()), ".") else "whole repo")
    if kind == "Atlas map":
        q = str(inp.get("query") or "")
        view = inp.get("view")
        s["detail"] = (f"query of {len(q.split())} words" if q else "overview, no query") + (f", view {view}" if view in
                                                                                         ("conflicts", "notes") else "")
    if kind == "Atlas open":
        pid = str(inp.get("ptr_id", ""))
        src = ptr_map.get(pid)
        media = media_kind(pid, src[3] if src else None)
        if src:
            s["files"] = [src[0]]
        if media:  # what kind, whether a map in this session listed it, and whether an image was asked for
            s["detail"] = f"{media} pointer {'from a map' if src else 'not seen in this session'}" + \
                          ("; asked for an image" if inp.get("render") else "")
        elif src:
            s["detail"] = f"lines {src[1]}-{src[2]}" if src[1] is not None else "one passage"
        else:
            s["detail"] = "a pointer not seen in this session"
    if kind == "Atlas trace":
        k = str(inp.get("kind", ""))
        s["detail"] = f"kind {k if k in ('confirmed', 'dead_end', 'note', 'conflict') else 'other'}, " \
                      f"{len(inp.get('pointers') or [])} pointers"
    if kind == "Invalid tool call":
        name = str(inp.get("tool", "")).lower()
        s["detail"] = f"tried {name}" if name in KNOWN_TOOL_NAMES else "tried an unknown name"
    if kind == "Atlas":
        q = str(inp.get("query", ""))
        s["detail"] = f"query of {len(q.split())} words, {len(inp.get('subqueries') or [])} subqueries"
    return s


def finish_step(s: dict, out: str, is_error: bool, work: Path, known: set[str], ptr_map: dict) -> None:
    s["error"] = bool(is_error)
    kind = s["tool"]
    if kind.startswith("Atlas"):
        code = atlas_error(out)
        if code:
            s["error"], s["error_code"] = True, code
    if kind == "Read":
        s["lines"] = sum(1 for x in out.splitlines() if re.match(r"\s*\d+(\t|: )", x))
    elif kind in ("Search", "Find files", "List"):
        s["found"] = files_in(out, work, known)
    elif kind in ("Atlas map", "Atlas"):
        ptrs, media = [], []
        try:
            j = json.loads(out)
        except (json.JSONDecodeError, TypeError):
            j = None
        if isinstance(j, dict) and "hits" in j:
            for h in j.get("hits") or []:
                src = rel_path(h.get("source_id", ""), work, known) or OUTSIDE
                spans = h.get("spans") or [{}]
                for sp in spans:
                    m = re.search(r":L(\d+)-L(\d+)$", str(sp.get("locator", "")))
                    a, b = (int(m[1]), int(m[2])) if m else (None, None)
                    if sp.get("ptr_id"):
                        ptr_map[str(sp["ptr_id"])] = (src, a, b, None)
                    ptrs.append((src, a, b))
            if j.get("error") or j.get("state") == "indexing":
                s["error"] = True
        elif isinstance(j, dict):
            for p in j.get("pointers") or []:
                ptrs.append((rel_path(p.get("source_id", ""), work, known) or OUTSIDE, p.get("line_start"),
                             p.get("line_end")))
        # Atlas lists media (audio, video, images, PDF pages) apart from the text hits, under media.found
        for m in ((j.get("media") or {}).get("found") or []) if isinstance(j, dict) and isinstance(
                j.get("media"), dict) else []:
            if isinstance(m, dict):
                src = rel_path(m.get("source_id", ""), work, known) or OUTSIDE
                kind_ = media_kind(str(m.get("ptr_id") or "mptr:"), m.get("modality"))
                if m.get("ptr_id"):
                    ptr_map[str(m["ptr_id"])] = (src, None, None, kind_)
                media.append((src, kind_))
        s["pointers"], s["media_pointers"] = ptrs, media
    elif kind == "Atlas open":
        try:
            j = json.loads(out)
        except (json.JSONDecodeError, TypeError):
            j = None
        if isinstance(j, dict):
            if j.get("error"):
                s["error"] = True
            if not s["files"] and j.get("source_id"):  # a pointer no map listed: the reply still names its file
                r = rel_path(j["source_id"], work, known)
                s["files"] = [r] if r else []
            if s["detail"].startswith("media pointer") and j.get("modality"):
                s["detail"] = media_kind("mptr:", j["modality"]) + s["detail"][len("media"):]
            if media_kind(str(s["input"].get("ptr_id", ""))) and not j.get("error"):
                obs = j.get("observations") if isinstance(j.get("observations"), list) else []
                got = (["image returned"] if j.get("render") else []) + \
                      (["file verified"] if j.get("verified") is True else []) + \
                      ([("transcript verified" if j.get("transcript_verified") is True else "transcript, not verified")]
                       if j.get("transcription") else []) + \
                      ([f"{len(obs)} observation{'s' if len(obs) != 1 else ''}"] if obs else [])
                s["detail"] += "".join(f"; {g}" for g in got)
    elif kind == "Atlas changes":
        try:
            j = json.loads(out)
            n = sum(len(j.get(k) or []) for k in ("added", "modified", "removed")) if isinstance(j, dict) else 0
            s["detail"] = f"{n} changed files listed"
        except (json.JSONDecodeError, TypeError):
            s["detail"] = "reply not readable"


def parse_claude(stream: Path, work: Path, known: set[str], label: Labels, price_scale: float = 1.0) -> dict:
    steps, pending, ptr_map, first_usage, result, seen = [], {}, {}, None, None, set()
    requests, out_tokens = 0, 0
    for line in open(stream, errors="replace"):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") == "result":
            result = e
        msg = e.get("message") if isinstance(e.get("message"), dict) else {}
        content = msg.get("content") if isinstance(msg.get("content"), list) else []
        if e.get("type") == "assistant":
            u = msg.get("usage", {})
            if msg.get("id") not in seen:
                seen.add(msg.get("id"))
                requests += 1
                first_usage = first_usage or u
            ctx = sum(u.get(k, 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
            for c in content:
                if c.get("type") == "tool_use":
                    s = new_step(tool_kind(c.get("name", "")), c.get("input") or {}, ctx, work, known, label, ptr_map)
                    steps.append(s)
                    pending[c.get("id")] = s
        elif e.get("type") == "user":
            for c in content:
                if c.get("type") == "tool_result" and c.get("tool_use_id") in pending:
                    finish_step(pending.pop(c["tool_use_id"]), text_of(c.get("content")), c.get("is_error"), work,
                                known, ptr_map)
    r = result or {}
    cost = r.get("total_cost_usd", 0.0) + (first_usage or {}).get("cache_read_input_tokens", 0) * (P_WRITE - P_READ) * price_scale
    u = r.get("usage", {})
    tokens = sum(u.get(k, 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"))
    return {"steps": steps, "requests": requests, "cost": cost, "tokens": tokens, "out_tokens": u.get("output_tokens", 0),
            "secs": r.get("duration_ms", 0) / 1000, "ok": r.get("subtype") == "success"}


def opencode_usage(export) -> dict | None:
    """Model requests, tokens, the final model and how the session ended, from `opencode export` JSON. The json event
    stream of `opencode run` has a step_finish for each turn that called tools but none for the final answer (finish
    "stop"), so counting from the stream misses that turn, and a session that only answered looks as if it made no
    request. None when the export has no message list."""
    msgs = export.get("messages") if isinstance(export, dict) else None
    if not isinstance(msgs, list):
        return None
    turns = [m["info"] for m in msgs if isinstance(m, dict) and isinstance(m.get("info"), dict)
             and m["info"].get("role") == "assistant"]
    requests, tokens, out_tokens = 0, 0, 0
    for i in turns:
        t = i.get("tokens") if isinstance(i.get("tokens"), dict) else {}
        cache = t.get("cache") if isinstance(t.get("cache"), dict) else {}
        ctx = (t.get("input") or 0) + (cache.get("read") or 0) + (cache.get("write") or 0)
        gen = (t.get("output") or 0) + (t.get("reasoning") or 0)
        requests += bool(i.get("finish") or ctx or gen)  # a session stopped mid-turn leaves an empty last message
        tokens += ctx + gen
        out_tokens += gen
    last = turns[-1] if turns else {}
    model = f"{last['providerID']}/{last['modelID']}" if last.get("providerID") and last.get("modelID") else None
    return {"requests": requests, "tokens": tokens, "out_tokens": out_tokens, "model": model,
            "finish": last.get("finish"), "ok": last.get("finish") == "stop" and not last.get("error")}


def parse_opencode(stream: Path, work: Path, known: set[str], label: Labels, usage: dict | None = None) -> dict:
    """usage: opencode_usage() of the session's export; without it, requests and tokens are counted from the
    stream's step_finish events, which miss the final answer turn."""
    steps, ptr_map, current = [], {}, []
    requests, tokens, out_tokens, finished_ok = 0, 0, 0, False
    for line in open(stream, errors="replace"):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        p = e.get("part") if isinstance(e.get("part"), dict) else {}
        if e.get("type") == "tool_use":
            st = p.get("state") or {}
            s = new_step(tool_kind(p.get("tool", "")), st.get("input") or {}, 0, work, known, label, ptr_map)
            finish_step(s, str(st.get("output") or st.get("error") or ""), st.get("status") == "error", work, known,
                        ptr_map)
            steps.append(s)
            current.append(s)
        elif e.get("type") == "step_finish":
            t = p.get("tokens") or {}
            cache = t.get("cache") or {}
            ctx = t.get("input", 0) + cache.get("read", 0) + cache.get("write", 0)
            for s in current:
                s["ctx"] = ctx
            current = []
            requests += 1
            out_tokens += t.get("output", 0) + t.get("reasoning", 0)
            tokens += ctx + t.get("output", 0) + t.get("reasoning", 0)
            finished_ok = p.get("reason") == "stop" or finished_ok
    if usage:
        requests, tokens, out_tokens, finished_ok = usage["requests"], usage["tokens"], usage["out_tokens"], usage["ok"]
    return {"steps": steps, "requests": requests, "cost": 0.0, "tokens": tokens, "out_tokens": out_tokens,
            "secs": 0.0, "ok": finished_ok}


def render_task(public_id: str, task: dict, arms: dict, metas: dict, label: Labels, snapshot_files: int,
                agent: str) -> tuple[str, dict]:
    """arms: {arm: parsed}; metas: {arm: meta dict with wall_secs, diff}. Returns (markdown block, summary).
    task["kind"] is "fix" (★ = a file the real fix changed) or "question" (★ = a file the answer key cites)."""
    kind = task.get("kind", "fix")
    fix = set(task.get("star", task.get("fix_files", [])))
    lang = "/".join(sorted({file_ext(f) for f in fix} - {""}))
    size = next((f"{lo:,}-{hi:,} files" if hi else f"{lo:,}+ files") for lo, hi in
                [(0, 500), (500, 1000), (1000, 2000), (2000, 5000), (5000, 0)]
                if lo <= snapshot_files and (not hi or snapshot_files < hi))
    summary = {"id": public_id, "kind": kind, "stars": len(fix), "lang": lang, "difficulty": task["difficulty"],
               "wording": task["wording"], "arms": {}}
    body, read_sets = [], {}
    for arm, r in arms.items():
        later = set()
        for s in r["steps"]:  # a step that failed did not open or change its file
            if s["tool"] in ("Read", "Edit", "Write", "Atlas open") and not s.get("error"):
                later |= set(s["files"])
        meta = metas.get(arm, {})
        secs = r["secs"] or meta.get("wall_secs", 0)
        money = f", cold-start cost ${r['cost']:.3f}" if agent == "claude" else ""
        body.append(f"\n**Round {ARM_TITLES[arm]}**\n")
        body.append(f"{len(r['steps'])} tool calls, {r['requests']} model requests, {r['tokens']:,} tokens, "
                    f"{secs:.0f} s{money}\n")
        body.append("| step | tool | files | detail | context tokens |\n|---|---|---|---|---|")
        first_fix, read, counts, errors = None, [], {k: 0 for k in ATLAS_TOOLS}, {}
        for n, s in enumerate(r["steps"], 1):
            files = ", ".join(label(f) for f in s["files"])
            detail = s.get("detail", "")
            if s["tool"] in counts:
                counts[s["tool"]] += 1
            if s["tool"] in ("Read", "Atlas open"):
                if s["tool"] == "Read":
                    detail = f"{s.get('lines', 0)} lines" + (f", {detail}" if detail else "")
                read += [f for f in s["files"] if f not in PLACEHOLDERS and not s.get("error")]
            if s["tool"] in SEARCH_TOOLS:
                found = s.get("found", [])
                opened = [f for f in found if f in later]
                detail = (f"{s.get('scope')}; " if s.get("scope") else "") + \
                         f"{len(found)} file{'s' if len(found) != 1 else ''} found" + \
                         (f"; later opened: {', '.join(label(f) for f in opened)}" if opened else "") + \
                         ("; ★ file among results" if any(f in fix for f in found) else "")
            if s["tool"] in ("Atlas map", "Atlas"):
                ptrs = s.get("pointers", [])
                srcs = list(dict.fromkeys(p[0] for p in ptrs))
                shown = []
                for rank, src in enumerate(srcs, 1):
                    if src in fix or src in later or rank <= 5:
                        span = next((f"lines {a}-{b}" for x, a, b in ptrs if x == src and a is not None), "")
                        shown.append(f"#{rank} {label(src)}{' ' + span if span else ''}" +
                                     (" (opened later)" if src in later else ""))
                fix_ranks = [k for k, src in enumerate(srcs, 1) if src in fix]
                detail += f"; {len(ptrs)} pointers in {len(srcs)} files; first ★ file at rank " \
                          f"{fix_ranks[0] if fix_ranks else '(not returned)'}" + (f"; {'; '.join(shown)}" if shown else "")
                media = s.get("media_pointers", [])
                if media:  # Atlas's separate list of audio, video, image and PDF page pointers
                    msrcs = list(dict.fromkeys(p[0] for p in media))
                    mranks = [k for k, src in enumerate(msrcs, 1) if src in fix]
                    mshown = [f"#{rank} {label(src)} {', '.join(dict.fromkeys(k for x, k in media if x == src))}" +
                              (" (opened later)" if src in later else "")
                              for rank, src in enumerate(msrcs, 1) if src in fix or src in later or rank <= 5]
                    detail += f"; media: {len(media)} pointers in {len(msrcs)} files; first ★ file at rank " \
                              f"{mranks[0] if mranks else '(not returned)'}; {'; '.join(mshown)}"
                if "atlas_rank" not in summary["arms"].get(arm, {}):
                    summary["arms"].setdefault(arm, {})["atlas_rank"] = fix_ranks[0] if fix_ranks else None
                    summary["arms"][arm]["atlas_opened"] = sum(1 for src in srcs if src in later)
            if s.get("error"):
                detail += f" (error {s['error_code']})" if s.get("error_code") not in (None, "other") else " (tool error)"
                if s["tool"] in ATLAS_TOOLS:
                    what = f"{s['tool'].split(' ', 1)[1] if ' ' in s['tool'] else 'orient'} {s.get('error_code') or 'other'}"
                    errors[what] = errors.get(what, 0) + 1
            if first_fix is None and s["tool"] in ("Read", "Edit", "Atlas open") and not s.get("error") and \
                    any(f in fix for f in s["files"]):
                first_fix = n
            body.append(f"| {n} | {s['tool']} | {files} | {detail} | {s['ctx']:,} |")
        edited = sorted({f for s in r["steps"] if s["tool"] in ("Edit", "Write") and not s.get("error")
                         for f in s["files"]})
        star_opened = len(set(read) & fix)
        end = (f"Edited: {', '.join(label(f) for f in edited) or 'nothing'}." if kind == "fix" else
               f"Opened {star_opened} of {len(fix)} ★ files.")
        body.append(f"\nFirst opened a ★ file at step {first_fix or '(never)'}. Read {len(set(read))} distinct files. "
                    f"{end}\n")
        read_sets[arm] = set(read)
        diff = meta.get("diff", {})
        summary["arms"].setdefault(arm, {}).update({
            "calls": len(r["steps"]), "files_read": len(set(read)), "first_fix_step": first_fix,
            "star_opened": star_opened,
            "searches": sum(1 for s in r["steps"] if s["tool"] in SEARCH_TOOLS),
            "atlas": {k: v for k, v in counts.items() if v}, "atlas_errors": errors, "tokens": r["tokens"],
            "cost": round(r["cost"], 4),
            "secs": round(secs), "edited_fix": any(f in fix for f in edited),
            "edited_files": len(edited), "plus": diff.get("plus", 0), "minus": diff.get("minus", 0)})
    names = list(arms)
    common = set.intersection(*read_sets.values()) if read_sets else set()
    diff_lines = ["\n**Where the rounds differed**\n"]
    if names and all("parity" in metas.get(a, {}) for a in names):  # only whether they matched: no paths or digests
        summary["parity"] = all(metas[a]["parity"] for a in names)
        diff_lines.append(f"- Same frozen copy of the folder for every session: {'yes' if summary['parity'] else 'no'}")
    diff_lines.append(f"- Files every round read: {', '.join(label(f) for f in sorted(common, key=label)) or 'none'}")
    for arm in names:
        only = read_sets[arm] - set().union(*(read_sets[o] for o in names if o != arm))
        diff_lines.append(f"- Read only {ARM_TITLES[arm]}: {', '.join(label(f) for f in sorted(only, key=label)) or 'none'}")
    diff_lines.append("- First ★ file opened: " + "; ".join(
        f"step {summary['arms'][a]['first_fix_step'] or 'never'} {ARM_TITLES[a]}" for a in names))
    diff_lines.append("- Atlas calls: " + "; ".join(
        f"{fmt_atlas(summary['arms'][a]['atlas'])} {ARM_TITLES[a]}" for a in names if a != "without"))
    result = ((lambda a: f"★ edited {'yes' if summary['arms'][a]['edited_fix'] else 'no'}") if kind == "fix" else
              (lambda a: f"★ opened {summary['arms'][a]['star_opened']} of {len(fix)}"))
    head = (f"<details><summary><b>{public_id}</b> · {'bug fix' if kind == 'fix' else 'question'}, {lang or '?'}, "
            f"{task['difficulty']}, {task['wording']} wording, repo of {size} · " + " · ".join(
                f"{a}: {summary['arms'][a]['calls']} calls, first ★ step {summary['arms'][a]['first_fix_step'] or '-'}, "
                f"{result(a)}" for a in names) + "</summary>\n")
    return head + "\n".join(body) + "\n".join(diff_lines) + "\n\n</details>\n", summary


def fmt_atlas(c: dict) -> str:
    if not c:
        return "none"
    return ", ".join(f"{k.split(' ', 1)[1] if ' ' in k else 'orient'} {v}" for k, v in c.items())
