"""Public integration and controlled intervention checks for the native corpus writer.

The runtime owner supplies an already admitted reader, active additive gates,
world parameters and agreed numerical tolerances. Nothing here launches a model.
"""
import hashlib
import json
from pathlib import Path
import subprocess

import torch

from atlas.benchmarks.native_answer_loss import (
    NativeWorldParameters, answer_loss, check_answer_parity, check_reader_parity,
    prepare_world_batch, recurrent_gradients, write_world,
)
from atlas.gated_reader import GatedLatentReader
from atlas.kv_reader import (CHAT_QUERY_TAIL, CHAT_SINK_PREFIX, NativeKvReader, active_kv_mask_len,
                             serialize_exact_prefix_units)
from atlas.native_generate import generate_from_bank


@torch.no_grad()
def check_binding_transfer(reader, gated, params, worlds, *, grid, max_total_tokens, max_corpus_tokens,
                           training_worlds, trained_off=None, include_pause=False):
    """Compare a frozen writer with slot-free controls on new assignments.

    Supply all training (documents, plan) pairs for the overlap check. Reject
    reused questions, endpoint texts and candidate bytes. This does not rule
    out paraphrases, template memorization or incomplete training history.
    Require one correct pointer per case. Every indexed span competes.
    Set include_pause=True to repeat the same two donor positions with
    the final prompt embedding, sharing each prepared memory and table.
    Return table indices only. No answer decoding, source opens or updates.
    """
    from atlas.benchmarks.native_answer_loss import _binding_graph
    from atlas.benchmarks.native_session import NativeSession
    from atlas.gated_reader import LatentMemoryInput

    if type(include_pause) is not bool:
        raise ValueError("include_pause must be boolean")
    session = NativeSession(reader, gated, params, max_total_tokens=max_total_tokens,
                            slot_only_max_corpus_tokens=max_corpus_tokens)
    session._check()
    if gated.gates_all_zero() or (trained_off is not None and
                                 (trained_off is params.transition or trained_off.training)):
        raise ValueError("expected active gates and an independent eval control")

    def identities(records):
        questions, endpoints, spans = set(), set(), set()
        for docs, plan in records:
            questions.update(" ".join(q.casefold().split()) for q in plan.labels)
            endpoints.update(" ".join(doc.casefold().split()) for doc in (docs[0], docs[-1]))
            spans.update(p.sha256 for p in plan.pointers)
        return questions, endpoints, spans

    previous = identities(training_worlds)
    if not all(previous) or any(a & b for a, b in zip(previous, identities(worlds), strict=True)):
        raise ValueError("missing training history or overlap with transfer inputs")
    cases, table, labels, states, windows = _binding_graph(
        reader, gated, params, worlds, max_total_tokens, max_corpus_tokens, grid, evaluate=True)
    rows, cols = grid
    positions = {p: i for i, p in enumerate(table.pointers)}

    def predict(memory, transition, *, pause=False):
        guesses = []
        for tokens, _ in cases:
            if pause:
                top = table.readout(reader, gated, None, memory, tokens, None, 1, pause=True)["pointers"]
            else:
                top = table.rank(reader, gated, None, memory, tokens, transition, 1)
            guesses.append(positions[top[0]] if top else None)
        return guesses

    controls = {"off": predict(None, params.transition)}
    if trained_off is not None:
        controls["trained_off"] = predict(None, trained_off)
    predictions = {"matched": []}
    if include_pause:
        controls["off_pause"] = predict(None, None, pause=True)
        predictions["matched_pause"] = []
    for state in states:
        memory = gated.prepare_memory(LatentMemoryInput(global_slots=state))
        predictions["matched"].append(predict(memory, params.transition))
        if include_pause:
            predictions["matched_pause"].append(predict(memory, None, pause=True))
        del memory
    results = []
    for q in range(len(cases)):
        targets = [positions[next(iter(version[q][0]))] for version in labels]
        picks = {name: [values[q]] * len(states) for name, values in controls.items()}
        picks.update({arm: [values[q] for values in guesses] for arm, guesses in predictions.items()})
        correct = {arm: [v == t for v, t in zip(row, targets, strict=True)] for arm, row in picks.items()}
        # Compare only pairs where changing one endpoint changes the required
        # pointer. A repeated target across permutations is not a failed flip.
        flips = {}
        for side in ("first", "last"):
            pairs = [(i, j) for i in range(len(states)) for j in range(i)
                     if targets[i] != targets[j] and
                     (i % cols == j % cols if side == "first" else i // cols == j // cols)]
            flips[side] = dict(pairs=len(pairs), both_correct={
                arm: sum(bits[i] and bits[j] for i, j in pairs) for arm, bits in correct.items()})
        results.append(dict(targets=targets, picks=picks, correct={a: sum(v) for a, v in correct.items()},
                            single_endpoint_ceiling=len(states) // len(set(targets)), flips=flips))
    return dict(grid=grid, indexed_spans=len(positions), questions=results,
                prefills=windows - 2 + rows + cols, writer_calls=rows * (windows - 1 + cols),
                query_forks=(len(states) * len(predictions) + len(controls)) * len(cases))


def public_routing_middle():
    """Fixed repository distractors for the development crossover."""
    root = Path(__file__).resolve().parents[2]
    rev = "b0dc20e68619bf40a086f0c002a16005f6d5b89f"
    return [subprocess.check_output(["git", "show", rev + ":" + name + ".md"], cwd=root).decode()
            for name in ("GOAL", "README", "LESSONS", "DESIGN", "ARCHITECTURE")]


def routing_crossover(reader, middle, *, max_total_tokens, max_corpus_tokens, seed_count,
                      pack_documents=False):
    """Public diagnostic. Surround authorized distractors with two independent permutations.

    Only the first and last windows may vary. Each individual document has the
    same word inventory across variants. Neither endpoint identifies the file
    alone. The caller supplies sanitized text unrelated to these assignments.
    """
    from atlas.benchmarks.native_answer_loss import _packed_windows, _writer_windows
    from atlas.kv_reader import _CHAT_CONTROL_RE

    if isinstance(middle, str):
        raise TypeError("expected a sequence of documents")
    middle = tuple(middle)
    if any(_CHAT_CONTROL_RE.search(text) for text in middle):
        raise ValueError("remove chat controls from distractors")
    routes = ("Cedar", "Maple")
    files = ("README.md", "LESSONS.md")
    cases, endpoints = {}, {}
    reference = None
    for early in range(2):
        for late in range(2):
            first = f"Review assignments. Oriole uses {routes[early]}. Kestrel uses {routes[1 - early]}."
            last = f"Reading list. Cedar opens {files[late]}. Maple opens {files[1 - late]}."
            docs = (first, *middle, last)
            ids = reader._framed_cpu_ids(docs, max_total_tokens=max_corpus_tokens)
            capacity = max_total_tokens - seed_count
            windows = list(_packed_windows(reader, ids, docs, capacity) if pack_documents
                           else _writer_windows(ids, reader.sink_len, capacity))
            if len(windows) < 2:
                raise ValueError("need distinct first and last writer windows")
            if (first not in reader.tokenizer.decode(windows[0][0].tolist(), clean_up_tokenization_spaces=False)
                    or last not in reader.tokenizer.decode(windows[-1][0].tolist(), clean_up_tokenization_spaces=False)):
                raise ValueError("a routing document straddles a writer boundary")
            if reference is None:
                reference = windows
                for w in windows:
                    reader._check_seq_limit(w.shape[1] + seed_count, max_total_tokens)
            if ([w.shape for w in windows] != [w.shape for w in reference]
                    or any(not torch.equal(a, b) for a, b in zip(reference[1:-1], windows[1:-1]))):
                raise ValueError("misaligned intervening tokens or window lengths")
            for side, key, window in (("first", early, windows[0]), ("last", late, windows[-1])):
                if not torch.equal(endpoints.setdefault((side, key), window), window):
                    raise ValueError("endpoint depends on the opposite assignment")
            cases[early, late] = docs
    if any(torch.equal(endpoints[side, 0], endpoints[side, 1]) for side in ("first", "last")):
        raise ValueError("missing endpoint intervention")
    questions = tuple(f"Which file should the {bird} review open? Return only the filename."
                      for bird in ("Oriole", "Kestrel"))
    return cases, questions, files, endpoints


@torch.no_grad()
def check_pointer_crossover(reader, gated, params, *, max_total_tokens=8192, max_corpus_tokens=50000,
                            compare_packing=False):
    """Offline public intervention for an already admitted frozen recurrent reader.

    Within a table change only G at read time. Build the index from the invariant inner
    windows. Both target files must fit entirely there. Grade the top pointer's
    file among all covered files. This probes assignment binding, not general QA.
    Do not train or select a checkpoint on these development questions.

    compare_packing crosses fixed and document-packed writer states with
    both local value tables. Restrict both tables to the same invariant
    spans before centering. Each query fork scores both tables. Window
    counts and endpoint contexts may differ between writer layouts.
    """
    from atlas.benchmarks.native_answer_loss import _packed_windows, _question_suffix, _writer_windows
    from atlas.benchmarks.native_session import NativeSession
    from atlas.benchmarks.native_value_index import ValueBuilder
    from atlas.chunk import redact_source_bytes_v3
    from atlas.engine import Atlas
    from atlas.gated_reader import LatentMemoryInput

    session = NativeSession(reader, gated, params, max_total_tokens=max_total_tokens,
                            slot_only_max_corpus_tokens=max_corpus_tokens)
    session._check()
    if gated.gates_all_zero():
        raise ValueError("expected active memory gates")
    docs = public_routing_middle()
    names = ("DESIGN.md", "GOAL.md", "README.md", "LESSONS.md", "ARCHITECTURE.md")
    middle = tuple(name + "\n" + redact_source_bytes_v3(docs[i].encode())[0].decode()
                   for name, i in zip(names, (3, 0, 1, 2, 4), strict=True))
    if any(redact_source_bytes_v3(text.encode())[1] for text in middle):
        raise ValueError("unverified public fixture")
    seeds = params.seeds.shape[1]
    if type(compare_packing) is not bool:
        raise ValueError("compare_packing must be boolean")
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=[(name, text.encode()) for name, text in zip(names, middle, strict=True)])
    pointers = atlas.snapshot.pointers
    layouts = {}
    capacity = max_total_tokens - seeds
    for packed in ((False, True) if compare_packing else (False,)):
        worlds, questions, files, endpoints = routing_crossover(
            reader, middle, max_total_tokens=max_total_tokens, max_corpus_tokens=max_corpus_tokens,
            seed_count=seeds, pack_documents=packed)
        builder = None
        for case in worlds.values():
            ids = reader._framed_cpu_ids(case, max_total_tokens=max_corpus_tokens)
            windows = list(_packed_windows(reader, ids, case, capacity) if packed
                           else _writer_windows(ids, reader.sink_len, capacity))
            coverage = (windows[0].shape[1], ids.shape[1] - windows[-1].shape[1] + reader.sink_len)
            candidate = ValueBuilder(reader, ids, case, ("first", *names, "last"), pointers, coverage=coverage)
            if builder is not None and candidate.spans != builder.spans:
                raise ValueError("pointer alignment changed across interventions")
            builder = candidate
        layouts["packed" if packed else "fixed"] = windows, endpoints, builder
    available = {label: len(b.spans) for label, (_, _, b) in layouts.items()}
    common = set.intersection(*(set(b.spans) for _, _, b in layouts.values()))
    for _, _, b in layouts.values():
        b.spans = [span for span in b.spans if span in common]
        if b.spans != layouts["fixed"][2].spans:
            raise ValueError("candidate order differs between writer layouts")
    counts = {name: sum(p.source_id == name for p, _, _ in common) for name in names}
    if not all(counts.values()) or any(counts[f] != sum(p.source_id == f for p in pointers) for f in files):
        raise ValueError("need all target spans and five candidate files inside common windows")
    prompts = []
    for question in questions:
        prompt = reader.sink_prefix + _question_suffix(question)
        tokens = reader.tokenizer(prompt, add_special_tokens=True, return_tensors="pt")["input_ids"]
        reader._check_seq_limit(tokens.shape[1] + 2, max_total_tokens)
        prompts.append(tokens.to(reader.device))

    # The bank itself never reads prior slots. Share the expensive donor
    # prefill, fork only the writer cache, and drop each bank before the next.
    def write(bank, prior=None):
        return write_world(reader, gated, bank, params.seeds, params.project, prior=prior)

    tables, histories, schedules = {}, {}, {}
    for label, (windows, endpoints, builder) in layouts.items():
        schedules[label] = [w.shape[1] for w in windows]
        early = [write(reader._prefill_cpu_ids(endpoints["first", i])) for i in range(2)]
        states = early
        for window in windows[1:-1]:
            bank = reader._prefill_cpu_ids(window)
            builder.append(bank)
            states = [write(bank, prior) for prior in states]
            del bank
        tables[label] = builder.finish()
        late, full = [], {}
        for j in range(2):
            bank = reader._prefill_cpu_ids(endpoints["last", j])
            late.append(write(bank))
            for i in range(2):
                full[i, j] = write(bank, states[i])
            del bank
        histories[label] = early, late, full

    def predict(slots):
        memory = None if slots is None else gated.prepare_memory(LatentMemoryInput(global_slots=slots))
        guesses = {key: [] for key in tables}
        index = tables["fixed"]
        for tokens in prompts:
            if compare_packing:
                tops = index.rank_pair(tables["packed"], reader, gated, memory, tokens, params.transition, 1)
            else:
                tops = (index.rank(reader, gated, None, memory, tokens, params.transition, 1),)
            for label, top in zip(tables, tops, strict=True):
                guesses[label].append(top[0].source_id if top else None)
        return guesses

    off = predict(None)
    comparisons = {}
    for writer, (early, late, full) in histories.items():
        first, last = [predict(s) for s in early], [predict(s) for s in late]
        predictions = {key: predict(s) for key, s in full.items()}
        comparisons[writer] = {}
        for table in tables:
            rows = []
            for (i, j), answers in predictions.items():
                arms = dict(matched=answers, swap_first=predictions[1-i, j], swap_last=predictions[i, 1-j],
                            first=first[i], last=last[j], off=off)
                for q, question in enumerate(questions):
                    target = files[i ^ j ^ q]
                    picks = {name: guesses[table][q] for name, guesses in arms.items()}
                    rows.append(dict(early=i, late=j, question=question, target=target, picks=picks,
                                     correct={name: guess == target for name, guess in picks.items()}))
            comparisons[writer][table] = dict(rows=rows, all_four={
                q: {name: all(r["correct"][name] for r in rows if r["question"] == q)
                    for name in arms} for q in questions})
    report = dict(indexed_spans=counts, corpus_tokens=ids.shape[1],
                  prefills=sum(len(w) + 2 for w in schedules.values()),
                  writer_calls=sum(2 * len(w) + 4 for w in schedules.values()),
                  query_forks=(1 + 8 * len(histories)) * len(prompts))
    if compare_packing:
        # Two variants of each endpoint and one copy of each invariant window.
        prefill_tokens = {name: sum(w) + w[0] + w[-1] for name, w in schedules.items()}
        return dict(report, window_tokens=schedules, prefill_tokens=prefill_tokens,
                    available_before_intersection=available, by_writer_then_table=comparisons)
    return dict(report, shared_windows=len(windows) - 2, **comparisons["fixed"]["fixed"])


@torch.no_grad()
def check_routing_crossover(reader, gated, params, middle, *, max_total_tokens=8192,
                            max_corpus_tokens=500000, max_new_tokens=16, compare_maintenance=False):
    """Run a frozen reader on the four worlds. No fitting or model loading.

    Reuse deterministic control answers for worlds with identical inputs.
    Require all four correct for each question. A swapped early history is
    exactly the opposite row in the same column. This tests binding only,
    not benefit versus search. Never train or select checkpoints on this probe.

    Optionally replay the worlds with prefix reuse, changing one endpoint per
    edit. Compare visible answers and stop reasons to fresh compilation. Equal
    outputs can still be wrong, and need not imply equal hidden states.
    """
    from atlas.benchmarks.native_session import NativeSession
    from atlas.gated_reader import LatentMemoryInput

    cases, questions, files, endpoints = routing_crossover(
        reader, middle, max_total_tokens=max_total_tokens, max_corpus_tokens=max_corpus_tokens,
        seed_count=params.seeds.shape[1])
    session = NativeSession(reader, gated, params, max_total_tokens=max_total_tokens,
                            slot_only_max_corpus_tokens=max_corpus_tokens)
    raw_prompts = {}
    for key, docs in cases.items():
        base = CHAT_SINK_PREFIX + serialize_exact_prefix_units([docs[0], docs[-1]])
        raw_prompts[key] = [base + f"Question: {q}\n" + CHAT_QUERY_TAIL for q in questions]
        for prompt in raw_prompts[key]:
            length = len(reader.tokenizer(prompt, add_special_tokens=True)["input_ids"])
            reader._check_seq_limit(length + 2 + max_new_tokens, max_total_tokens)
    answers = {}
    try:
        for key, docs in cases.items():
            version = session.load(docs)
            answers[key] = [session.ask(q, version=version, max_new_tokens=max_new_tokens) for q in questions]
        off = [session.ask(q, version=None, max_new_tokens=max_new_tokens) for q in questions]
    finally:
        session.invalidate()

    maintenance = []
    if compare_maintenance:
        maintained = NativeSession(reader, gated, params, max_total_tokens=max_total_tokens,
                                   slot_only_max_corpus_tokens=max_corpus_tokens, reuse_writer_prefix=True)
        try:
            for key in ((0, 0), (0, 1), (1, 1), (1, 0)):
                version = maintained.load(cases[key])
                edited = [maintained.ask(q, version=version, max_new_tokens=max_new_tokens) for q in questions]
                cold = answers[key]
                warm_cost = edited[0]["compilation"]
                cold_cost = cold[0]["compilation"]
                if warm_cost["prefill_tokens"] + warm_cost["skipped_prefill_tokens"] != cold_cost["prefill_tokens"]:
                    raise RuntimeError("maintained and fresh window accounting differ")
                maintenance.append(dict(early=key[0], late=key[1], reused_windows=edited[0]["reused_windows"],
                                        fresh=cold_cost, maintained=warm_cost,
                                        differences=[q for q, a, b in zip(questions, cold, edited, strict=True)
                                                     if (a["text"], a["stop_reason"]) != (b["text"], b["stop_reason"])]))
        finally:
            maintained.invalidate()

    isolated = {}
    for key, window in endpoints.items():
        slots = write_world(reader, gated, reader._prefill_cpu_ids(window), params.seeds, params.project)
        memory = gated.prepare_memory(LatentMemoryInput(global_slots=slots))
        isolated[key] = [generate_from_bank(
            reader, None, CHAT_SINK_PREFIX + f"Question: {q}\n" + CHAT_QUERY_TAIL,
            gated=gated, memory=memory, transition=params.transition, latent_steps=2,
            max_new_tokens=max_new_tokens) for q in questions]

    rows = []
    for (i, j), full in answers.items():
        # Oracle evidence isolates failure to follow the task even with both sources.
        raw = [generate_from_bank(reader, None, prompt, gated=gated, memory=None,
                                  transition=params.transition, latent_steps=2, max_new_tokens=max_new_tokens)
               for prompt in raw_prompts[i, j]]
        arms = dict(full=full, swapped=answers[1 - i, j], first=isolated["first", i],
                    last=isolated["last", j], off=off, raw=raw)
        for k, question in enumerate(questions):
            target = files[i ^ j ^ k]
            correct = {name: arm[k]["stop_reason"] != "token_limit" and arm[k]["text"].strip() == target
                       for name, arm in arms.items()}
            rows.append(dict(early=i, late=j, question=question, target=target, correct=correct,
                             corpus_tokens=full[k]["corpus_tokens"], writer_passes=full[k]["writer_passes"],
                             stops={name: arm[k]["stop_reason"] for name, arm in arms.items()},
                             responses={name: arm[k]["text"] for name, arm in arms.items()}))
    return {"rows": rows, "maintenance": maintenance, "all_four": {
        q: {name: all(r["correct"][name] for r in rows if r["question"] == q) for name in arms}
        for q in questions}}


@torch.no_grad()
def generate_reader_baselines(reader: NativeKvReader, documents: list[str], prompts: dict[str, str], *,
                              version: str, max_total_tokens: int, max_new_tokens: int,
                              transition: torch.nn.Module | None = None, checkpoint_fn=None) -> dict:
    """Compare query only, raw replay and one reused exact corpus on late questions.

    Pass no transition for the frozen donor, or the same qualified reader-only
    transition for two steps in all three arms. No learned slots, answer labels
    or newline shortcuts. Caller owns authorization, input sanitization and
    cost accounting. Report raw and cached answers separately even on ties.
    """
    if reader.model.training or (transition is not None and transition.training):
        raise ValueError("generation requires eval mode")
    if active_kv_mask_len() is not None or not documents or not prompts:
        raise ValueError("expected unmasked documents and late questions")
    if not all(isinstance(s, str) and s.strip() for s in (version, *prompts, *prompts.values())):
        raise ValueError("expected nonempty version, case IDs and suffixes")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 512:
        raise ValueError("invalid generation budget")
    steps = 0 if transition is None else 2
    prefix = reader.strict_exact_prefix_ids(documents, max_total_tokens=max_total_tokens)
    base = reader.sink_prefix + serialize_exact_prefix_units(documents)

    def ids(text, special):
        return reader.tokenizer(text, add_special_tokens=special, truncation=False,
                                return_tensors="pt")["input_ids"]

    sink = ids(reader.sink_prefix, True)
    for suffix in prompts.values():
        query = ids(suffix, False)
        if (not query.numel() or not torch.equal(torch.cat((prefix, query), 1), ids(base + suffix, True))
                or not torch.equal(torch.cat((sink, query), 1), ids(reader.sink_prefix + suffix, True))):
            raise ValueError("baseline token boundary mismatch")
        reader._check_seq_limit(prefix.shape[1] + query.shape[1] + steps + max_new_tokens, max_total_tokens)

    bank = reader._prefill_cpu_ids(prefix)
    rows = {"query_only": [], "raw": [], "cached": []}
    differences = {}
    for case, suffix in prompts.items():
        for arm, cache, prompt in (("query_only", None, reader.sink_prefix + suffix),
                                   ("raw", None, base + suffix), ("cached", bank, suffix)):
            result = generate_from_bank(reader, cache, prompt, max_new_tokens=max_new_tokens,
                                        latent_steps=steps, transition=transition,
                                        return_decision_ids=True, checkpoint_fn=checkpoint_fn)
            sequence = result.pop("decision_ids")
            if arm == "raw":
                replay = sequence
            elif arm == "cached" and sequence != replay:
                differences[case] = next((i for i, (a, b) in enumerate(zip(replay, sequence)) if a != b),
                                         min(len(replay), len(sequence)))
            rows[arm].append(dict(result, case=case, version=version, status="generated"))
    return {**rows, "first_different_decision": differences}


def public_inputs(tokenizer):
    """Read two fixed public excerpts from Git, independent of local edits."""
    root = Path(__file__).resolve().parents[2]

    def excerpt(path, heading):
        data = subprocess.check_output(["git", "show", "d9b8e95fafabf02e51c313508f716a7c3ce79394:" + path],
                                       cwd=root)
        return data.decode("utf-8").split(heading)[0].rstrip()

    docs = [excerpt("GOAL.md", "## Immediate Focus"), excerpt("README.md", "## Current evidence")]
    pairs = [
        ("Question: Which call returns the pointers needed to verify a citation?\n" + CHAT_QUERY_TAIL,
         "orient()"),
        ("Question: Which command reconciles the corpus after a withdrawal?\n" + CHAT_QUERY_TAIL,
         "maintain --sync"),
    ]
    data = json.dumps([docs, pairs], ensure_ascii=False, separators=(",", ":")).encode()
    digest = hashlib.sha256(data).hexdigest()
    if digest != "48b54197040f5417fce556f8e074a4dd14c3491e3d5d15444c993eac5a2ee250":
        raise ValueError("public integration inputs changed")
    body = serialize_exact_prefix_units(docs)
    for suffix, _ in pairs:
        messages = [{"role": "user", "content": body + suffix.removesuffix(CHAT_QUERY_TAIL)}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        if prompt != CHAT_SINK_PREFIX + body + suffix:
            raise ValueError("reader chat template does not match the public integration prompts")
    return docs, pairs, digest


def check_recurrent_parity(reader: NativeKvReader, gated: GatedLatentReader, p: NativeWorldParameters, *,
                           loss_tol: tuple[float, float], grad_tol: tuple[float, float],
                           replay_bytes: int = 0) -> dict:
    """Compare the complete two-window graph with sequential answer backward and replay.

    Use a private deterministic eval reader with no outstanding gradients. The
    reference holds both writer graphs and both questions simultaneously. Caller
    admits that peak separately and supplies tolerances before execution.
    Positive replay_bytes requires actual CPU bank reuse in the candidate.
    """
    from atlas.benchmarks.native_answer_loss import _aligned_cases, _writer_windows

    if type(replay_bytes) is not int or replay_bytes < 0 or (replay_bytes and torch.device(reader.device).type != "cpu"):
        raise ValueError("expected a nonnegative replay budget and CPU for retention")
    if (reader.model.training or gated.training or p.training or not torch.is_grad_enabled()
            or torch.is_inference_mode_enabled() or gated.gates_all_zero()
            or reader.sink_prefix != CHAT_SINK_PREFIX or gated.base_model is not reader.model
            or gated.attachment_mode != "additive" or active_kv_mask_len() is not None):
        raise ValueError("expected active unmasked additive chat reader in eval mode with gradients")
    if any(t.requires_grad for t in reader.model.parameters()):
        raise ValueError("freeze the donor before parity")
    params = {name: t for name, t in p.named_parameters() if t.requires_grad}
    params.update({"adapter." + name: t for name, t in gated.adapters.named_parameters() if t.requires_grad})
    groups = ("seeds", "project.", "transition.", "adapter.")
    if any(not any(name.startswith(group) for name in params) for group in groups):
        raise ValueError("require trainable seeds, projection, transition and adapters")
    if any(t.grad is not None for t in params.values()):
        raise ValueError("refusing to overwrite outstanding gradients")
    docs, pairs, digest = public_inputs(reader.tokenizer)
    eos = reader.tokenizer.eos_token_id
    ids = reader._framed_cpu_ids(docs, max_total_tokens=512)
    limit = reader.sink_len + p.seeds.shape[1] + (ids.shape[1] - reader.sink_len + 1) // 2
    windows = list(_writer_windows(ids, reader.sink_len, limit - p.seeds.shape[1]))
    if len(windows) != 2 or eos not in reader.stop_ids:
        raise ValueError("expected two windows and a configured EOS")
    reader._check_seq_limit(limit)
    cases = _aligned_cases(reader, pairs, CHAT_SINK_PREFIX, ids[:, :reader.sink_len], eos, limit, raw=True)
    examples = [(s.removeprefix("Question: ").removesuffix("\n" + CHAT_QUERY_TAIL), a) for s, a in pairs]

    def reference():
        first = write_world(reader, gated, reader._prefill_cpu_ids(windows[0]), p.seeds, p.project)
        last = write_world(reader, gated, reader._prefill_cpu_ids(windows[1]), p.seeds, p.project, prior=first)
        loss = torch.stack([answer_loss(reader, gated, None, last, q.to(reader.device), y.to(reader.device),
                                        p.transition).loss for q, y in cases]).mean()
        early, *grads = torch.autograd.grad(loss, (first, *params.values()))
        if not torch.isfinite(early).all() or not torch.any(early):
            raise FloatingPointError("no finite nonzero gradient to first window")
        return loss.detach().cpu(), float(early.abs().max()), [g.detach().cpu() for g in grads]

    try:
        expected, early_peak, grads = reference()
        cost = {} if replay_bytes else None
        actual = recurrent_gradients(reader, gated, p, docs, examples, eos_id=eos,
                                     max_total_tokens=limit, max_corpus_tokens=512,
                                     replay_bytes=replay_bytes, replay_cost=cost)
        if cost is not None and not cost["reused_windows"]:
            raise RuntimeError("requested replay parity did not reuse any CPU banks")
        if not torch.isfinite(expected) or not torch.isfinite(expected.new_tensor(actual)):
            raise FloatingPointError("nonfinite recurrent loss")
        torch.testing.assert_close(expected.new_tensor(actual), expected, atol=loss_tol[0], rtol=loss_tol[1])
        errors = {}
        for (name, t), ref in zip(params.items(), grads, strict=True):
            if t.grad is None or not torch.isfinite(t.grad).all() or not torch.isfinite(ref).all():
                raise FloatingPointError(f"missing or nonfinite gradient for {name}")
            got = t.grad.detach().cpu()
            torch.testing.assert_close(got, ref, atol=grad_tol[0], rtol=grad_tol[1],
                                       msg=lambda msg: f"{name}: {msg}")
            errors[name] = float((got - ref).abs().max())
        for group in groups:
            if not any(torch.any(t.grad) and torch.any(ref)
                       for (name, t), ref in zip(params.items(), grads) if name.startswith(group)):
                raise RuntimeError(f"no shared gradient signal for {group}")
        return dict(input_sha256=digest, window_tokens=[w.shape[1] for w in windows],
                    first_slot_grad_max=early_peak, loss=actual, loss_abs=abs(actual - float(expected)),
                    gradient_max_abs=errors, **({"writer_prefill": cost} if cost is not None else {}))
    finally:
        for t in params.values():
            t.grad = None


def check_public_world(reader: NativeKvReader, gated: GatedLatentReader, p: NativeWorldParameters, *,
                       logits_tol: tuple[float, float], grad_tol: tuple[float, float]) -> dict:
    """Check a single public corpus with two later questions and no parameter updates.

    Run in eval mode with autograd enabled. Use private parameters, never a
    published snapshot. Caller owns device admission and records run identity.
    """
    if reader.sink_prefix != CHAT_SINK_PREFIX or gated.base_model is not reader.model:
        raise ValueError("expected one shared donor with the chat prefix")
    if (gated.training or reader.model.training or p.training or not torch.is_grad_enabled()
            or torch.is_inference_mode_enabled()):
        raise ValueError("use eval mode with gradients enabled")
    if gated.attachment_mode != "additive" or gated.gates_all_zero():
        raise ValueError("active additive gates required to check writer gradients")
    docs, pairs, digest = public_inputs(reader.tokenizer)
    opts = dict(eos_id=reader.tokenizer.eos_token_id, max_total_tokens=512)
    prefix = reader.strict_exact_prefix_ids(docs, max_total_tokens=512)
    reader._check_seq_limit(prefix.shape[1] + p.seeds.shape[1], 512)
    raw = prepare_world_batch(reader, docs, pairs, raw=True, **opts)
    cached = prepare_world_batch(reader, docs, pairs, **opts)
    tolerances = dict(logits_tol=logits_tol, grad_tol=grad_tol)
    baseline = check_reader_parity(reader, gated, raw, cached, p.transition, **tolerances)
    slots = write_world(reader, gated, cached.bank, p.seeds, p.project)
    # Follow a real answer back to the writer before releasing its graph.
    query, target = cached.cases[0]
    loss = answer_loss(reader, gated, cached.bank, slots, query, target, p.transition).loss
    grads = torch.autograd.grad(loss, (p.seeds, p.project.weight))
    peaks = [float(g.abs().max()) for g in grads]
    if not torch.isfinite(loss) or not all(torch.isfinite(g).all() and peak > 0
                                           for g, peak in zip(grads, peaks)):
        raise FloatingPointError("nonfinite loss or missing finite nonzero writer signal")
    slots = slots.detach()
    del grads, loss
    active = check_answer_parity(reader, gated, cached, slots, p.transition, **tolerances)
    return {"input_sha256": digest, "prefix_tokens": cached.bank[2], "slot_shape": list(slots.shape),
            "seed_grad_max": peaks[0], "projection_grad_max": peaks[1],
            "raw_cached": baseline, "serial_chunked": active}
