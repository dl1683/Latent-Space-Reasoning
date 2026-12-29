"""Leak check for a comment before it is posted: every word must come from the log templates.

Labels (F3★ (kt)), numbers, dollar amounts, ranks, task ids, commit ids and the model name are removed first; any
other word not in ALLOWED, and any slash outside the known places, is flagged. A flagged line could be a leaked path,
identifier, search term or task text, so the cycle refuses to post and saves the flagged lines instead.
"""
from __future__ import annotations

import re

ALLOWED = set("""
task tasks bug fix easy medium hard plain code-terms report repo of files file are labelled in order first appearance
the same label is both rounds a real changed no paths code search terms or text shown round without with atlas tool
calls model requests output tokens s cold-start cost grade not graded yet right partly wrong step search read edit
write find detail context whole found later opened among results lines from line query words subqueries pointers rank
returned error never distinct edited nothing where differed only saved new outside mode content count written folder
an kind w o fix-file behaviour summary code-change ext at changes ★ x than none open question questions opus sonnet
holding answer wording ★-file
kt kts ts tsx js jsx mjs cjs py java go swift rb php vue dart scala cs rs c cc cpp h hpp m mm svelte yaml yml json md
xml html css scss sql sh gradle properties toml txt
told use it and setup guide's instruction list map trace orient other overview view conflicts notes one passage
pointer seen this session kind confirmed dead_end note conflict listed reply readable every per each three ways fresh
copy snapshot cells hourly daily opencode claude ist stood out called when to median for edited yes glob grep left
where failed counts all sessions finished on click its step tables some were cut fit comment rounds f1 f2 lines
dec jan feb mar apr may jun jul aug sep oct nov
run what f subagent todo invalid web skill unknown name stale_generation stale_source verification_failed
unverified indexing not_ready history_unavailable secret_refused source_unavailable internal_error invalid_unit_count
invalid_summary busy reply_too_large text_too_long invalid_arguments invalid_pointer index_not_ready
keeps index works agent
type fixes that answers cites key total update updates since last totals version eval logs log runs copies fix's
parent commit ask about medians unrated needs
tried call bash todowrite webfetch websearch atlas_map atlas_open atlas_changes atlas_trace atlas_orient
errors media pdf page image audio video asked verified transcript observation observations
refresh_incomplete stale_cursor stale_media_pointer media_changed media_not_indexed visual_input_malformed
visual_input_too_large visual_payload_too_large visual_busy visual_uninspected_pixels visual_unsupported_type
semantic_unsupported_type semantic_not_read unsupported_file_name
""".split())
LABEL = re.compile(r"F\d+★? \([^)]{1,12}\)")
FILLED = re.compile(r"\$\d+(?:\.\d+)?|#\d+|\b[TQ]\d{2,3}\b|\d[\d,]*(?:\.\d+)?")


def check(text: str, strip: list[str] | None = None) -> list[str]:
    allowed = ALLOWED
    bad = []
    for n, line in enumerate(text.splitlines(), 1):
        x = line
        for w in sorted(strip or [], key=len, reverse=True):  # the model name
            x = x.replace(w, " ") if w else x
        x = re.sub(r"`[0-9a-f]{7,12}`", " ", x)  # commit ids
        x = re.sub(r"</?(details|summary|b)>", " ", x)
        x = re.sub(r"[a-z0-9/?]+, (easy|medium|hard)", r"\1", x)  # extension lists before the difficulty
        x = x.replace(" / ", " ").replace("w/o", " ")
        rest = FILLED.sub(" ", LABEL.sub(" ", x))
        unknown = sorted({w for w in re.findall(r"[A-Za-z][A-Za-z_'★-]*", rest) if w.lower() not in allowed})
        slash = "/" in rest and not line.startswith("|---")
        if unknown or slash:
            bad.append(f"{n}: {', '.join(unknown)}{' (slash)' if slash else ''} | {line[:160]}")
    return bad
