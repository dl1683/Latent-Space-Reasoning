"""One bounded paired optimizer step on public MuSiQue TRAIN. No model launcher."""
from hashlib import file_digest, sha256
import json
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

from atlas.benchmarks.native_answer_loss import MatchedWorldFit, NativeWorldParameters
from atlas.benchmarks.native_musique_navigation import TRAIN, _development_split, _separate_records, _source
from atlas.benchmarks.native_nf4 import NativeNF4Reader
from atlas.benchmarks.native_shared_lead import build_bank
from atlas.benchmarks.native_value_index import EvidencePlan
from atlas.benchmarks.verified_opens import OpenLedger, follow_prompt, read_ranked
from atlas.gated_reader import GatedLatentReader


INPUTS = "8e59616302a9558260a26c10e3c76b384fcf30b8aeb9dd4b0f901a4a7f014b2c"
CUTOFF = "eff62513fe02e05d2ffaaf9c3df04a58047e8e3bade5a2859e966bf73340190b"


class PairedReader(NativeNF4Reader):
    """One private CPU process, immutable donor, one corpus and fixed numerical settings.

    Only share prefill from the frozen model between training and paired
    readouts. Recompute every write, adapter projection and feedback step.
    Dispose of this reader after comparison. No persistent cache.
    """
    def __init__(self, snapshot_path, *, device):
        self.saved = {}
        self.used = self.hits = 0
        super().__init__(snapshot_path, device=device)

    def _prefill_cpu_ids(self, ids):
        from atlas.kv_reader import active_kv_mask_len

        if (ids.ndim != 2 or ids.shape[0] != 1 or ids.dtype != torch.long or ids.device.type != "cpu"
                or self.model.training or active_kv_mask_len() is not None
                or any(t.requires_grad for t in self.model.parameters())):
            raise ValueError("expected a single unmasked CPU sequence on a frozen donor")
        key = tuple(ids[0].tolist())
        if key in self.saved:
            self.hits += 1
            return self.saved[key]
        bank = super()._prefill_cpu_ids(ids)
        size = sum(t.untyped_storage().nbytes() for t in bank[:2])
        if self.used + size > 512*2**20:
            raise RuntimeError("paired prefill budget exceeded")
        self.used += size
        self.saved[key] = bank
        return bank

    def close(self):
        self.saved.clear()
        self.used = self.hits = 0
        super().close()


def _fit_records(path):
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != TRAIN:
            raise ValueError("expected pinned MuSiQue TRAIN")
        f.seek(0)
        ordered = sorted(map(json.loads, f), key=lambda r: sha256(r["id"].encode()).digest())
    fit, _ = _development_split(list(_separate_records(ordered[512:], ordered[:512])))
    return fit[48], fit[118]


def _bank(path):
    data, cases = {}, []
    for r in _fit_records(path):
        items = [_source(p, False) for p in r["paragraphs"]]
        docs = {k: raw for k, raw, changed in items if not changed}
        support = {p["idx"]: item[0] for p, item in zip(r["paragraphs"], items, strict=True)
                   if p["is_supporting"]}
        lead, target = [support[s["paragraph_support_idx"]] for s in r["question_decomposition"]]
        if len(docs) != 20 or len(support) != 2 or lead == target or docs.keys() & data.keys():
            raise ValueError("unexpected source inventory")
        data.update(docs)
        cases.append((r["question"], lead, target, sorted(docs.keys() - {lead, target})))
    names = tuple(sorted(data))
    pin = sha256(json.dumps([names, cases]).encode()).hexdigest()
    if pin != INPUTS:
        raise ValueError("training inventory changed")
    return data, cases


def training_inputs(path, *, one_read=False):
    """Two shortest eligible two-hop inventories by 8B framed length, fixed before training."""
    data, cases = _bank(path)
    names = tuple(sorted(data))
    labels, limits = {}, {}
    with TemporaryDirectory() as folder:
        _, _, paths, pointers = build_bank(data, folder)
        for question, lead, target, negatives in cases:
            ledger = OpenLedger(paths, 1, 4096)
            ((_, passage),) = read_ranked(ledger, question, lambda _: (pointers[lead],))
            prompt = follow_prompt(question, passage)
            labels[prompt] = ([pointers[target]], [pointers[n] for n in negatives])
            if one_read:
                if any(len(passage) + len(data[n]) > 4096 for n in names if n != lead):
                    raise ValueError("full-table cutoff assumes every continuation fits")
                limits[prompt] = (1, pointers[lead])
    if len(labels) != 2:
        raise ValueError("duplicate prompts")
    plan = EvidencePlan(names, tuple(pointers[n] for n in names), labels, temperature=.07, weight=1.,
                        read_limits=limits if one_read else None)
    return tuple(data[n].decode() for n in names), plan, INPUTS


def prefill_visibility(header, lengths, *, isolate):
    """CPU plan for corpus prefill only. True permits attention, including the diagonal."""
    if (type(header) is not int or header < 1 or not lengths or type(isolate) is not bool
            or any(type(n) is not int or n < 1 for n in lengths)
            or header + sum(lengths) > 4096):
        raise ValueError("expected positive frame lengths within the 4096-token fit budget")
    groups = torch.repeat_interleave(torch.arange(len(lengths)+1), torch.tensor([header, *lengths]))
    allowed = torch.ones((len(groups), len(groups)), dtype=torch.bool).tril_()
    if isolate:
        allowed[:, header:] &= groups[:, None] == groups[None, header:]
    return allowed[None, None]


class FitVisibilityReader(NativeNF4Reader):
    """One fixed corpus prefill per private reader. No ID-only cache across arms."""

    def __init__(self, snapshot_path, *, device, receipt, isolate):
        lengths = tuple(receipt["frame_lengths"])
        if (receipt["inputs"] != INPUTS or receipt["header"] != 3
                or sha256(json.dumps(lengths).encode()).hexdigest()
                != "30f1cc142906bac555fc9242781fe74b79e5f941b3999f63d2cce2be8bbd965a"
                or snapshot_path.name != "b968826d9c46dd6066d109eabc6255188de91218"):
            raise ValueError("expected the pinned 40-frame preflight")
        self._visibility = prefill_visibility(3, lengths, isolate=isolate)
        self.isolate = isolate
        self._first_end = receipt["header"] + lengths[0]
        self._consumed = False
        super().__init__(snapshot_path, device=device)

    def _prefill_cpu_ids(self, cpu_ids):
        from contextlib import ExitStack
        from atlas.kv_reader import active_kv_mask_len

        if (self._consumed or cpu_ids.device.type != "cpu" or cpu_ids.dtype != torch.long
                or cpu_ids.shape != (1, 2941) or active_kv_mask_len() is not None
                or sha256(cpu_ids.numpy().tobytes()).hexdigest()
                != "ff3920e875208bf446f23e2fe56b0c927a62220890526bdca50b4aff7ff68077"):
            raise ValueError("expected a fresh exact fit prefill")
        self._consumed = True
        decoder = self.model.model
        expected = self._visibility
        seen = []

        def inject(module, args, kwargs):
            if kwargs.get("attention_mask") is not None or kwargs.get("past_key_values") is not None:
                raise RuntimeError("unexpected prefill context")
            return args, dict(kwargs, attention_mask=expected.clone())

        def check(module, args, kwargs):
            mask = kwargs.get("attention_mask")
            if (module.layer_idx != len(seen) or mask is None or mask.dtype != torch.bool
                    or not torch.equal(mask, expected)):
                raise RuntimeError("unexpected prefill layer or visibility")
            seen.append(module.layer_idx)

        with ExitStack() as stack:
            stack.callback(decoder.register_forward_pre_hook(inject, with_kwargs=True).remove)
            for layer in decoder.layers:
                stack.callback(layer.self_attn.register_forward_pre_hook(check, with_kwargs=True).remove)
            bank = super()._prefill_cpu_ids(cpu_ids)
        if seen != list(range(36)):
            raise RuntimeError("incomplete prefill visibility audit")
        return bank


def bank_checks(bank, first_end):
    """Hash unchanged and potentially affected K/V regions without copying the whole bank."""
    key, value, length = bank
    if (length != 2941 or first_end != 70 or any(
            t.device.type != "cpu" or t.dtype != torch.bfloat16 or t.shape != (36, 8, length, 128)
            for t in (key, value))):
        raise ValueError("unexpected fit bank layout")
    stable, later = sha256(), sha256()
    for tensor in (key, value):
        for i, layer in enumerate(tensor):
            if not torch.isfinite(layer).all():
                raise ValueError("nonfinite fit bank")
            # Before layer zero attention all K/V rows are context-independent.
            cut = first_end if i else length
            stable.update(layer[:, :cut].contiguous().view(torch.uint8).numpy().tobytes())
            later.update(layer[:, cut:].contiguous().view(torch.uint8).numpy().tobytes())
    return dict(stable=stable.hexdigest(), later=later.hexdigest())


def exact_preflight(path, snapshot, *, limit=4096, answer_tokens=32):
    """Tokenizer only. Compare exact and isolated framing before donor admission."""
    from types import SimpleNamespace
    from transformers import AutoConfig, AutoTokenizer
    from transformers.masking_utils import create_causal_mask
    from atlas.benchmarks.native_answer_loss import _question_suffix, _writer_windows
    from atlas.kv_reader import CHAT_SINK_PREFIX, NativeKvReader, register_masked_sdpa

    if snapshot.name != "b968826d9c46dd6066d109eabc6255188de91218":
        raise ValueError("expected pinned Qwen3-8B")
    if type(answer_tokens) is not int or not 1 <= answer_tokens <= 512:
        raise ValueError("invalid answer budget")
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    config._attn_implementation = register_masked_sdpa()
    if set(config.layer_types) != {"full_attention"}:
        raise ValueError("expected full attention at every layer")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    header = tokenizer(CHAT_SINK_PREFIX, add_special_tokens=True, return_tensors="pt").input_ids
    reader = SimpleNamespace(sink_prefix=CHAT_SINK_PREFIX, sink_ids=header,
                             sink_len=header.shape[1], tokenizer=tokenizer,
                             model=SimpleNamespace(config=config))
    reader._framed_cpu_ids = NativeKvReader._framed_cpu_ids.__get__(reader)
    docs, plan, pin = training_inputs(path, one_read=True)
    ids = NativeKvReader.strict_exact_prefix_ids(reader, docs, max_total_tokens=limit)
    builder, _ = plan.prepare(reader, ids, docs, tuple(plan.labels))
    if len(builder.spans) != len(docs):
        raise ValueError("missing pointer coverage")
    pieces = [reader._framed_cpu_ids((doc,), max_total_tokens=limit)[:, reader.sink_len:]
              for doc in docs]
    if not torch.equal(torch.cat([header, *pieces], dim=1), ids):
        raise ValueError("isolated frame tokens differ from the exact stream")
    lengths = [piece.shape[1] for piece in pieces]
    boundaries = {}
    start = reader.sink_len
    for name, length in zip(plan.names, lengths, strict=True):
        boundaries[name] = (start, start+length)
        start += length
    for pointer, left, right in builder.spans:
        begin, end = boundaries[pointer.source_id]
        if not begin <= left < right <= end:
            raise ValueError("pointer crosses a frame boundary")
    n = ids.shape[1]
    visible = []
    for isolate in (False, True):
        mask = prefill_visibility(reader.sink_len, lengths, isolate=isolate)
        prepared = create_causal_mask(
            config=config, inputs_embeds=torch.empty((1, n, config.hidden_size), dtype=torch.bfloat16),
            attention_mask=mask, past_key_values=None, position_ids=torch.arange(n)[None])
        if prepared is None or prepared.dtype != torch.bool or not torch.equal(prepared, mask):
            raise ValueError("prefill visibility changed during mask construction")
        visible.append(int(mask.sum()))
    windows = list(_writer_windows(ids, reader.sink_len, 512-8))
    suffixes = [tokenizer(_question_suffix(prompt), add_special_tokens=False,
                          truncation=False).input_ids for prompt in plan.labels]
    longest = n + max(8, max(map(len, suffixes)) + 2 + answer_tokens)
    if longest > min(limit, config.max_position_embeddings):
        raise ValueError("insufficient room for exact writer or query")
    width = config.num_key_value_heads * config.head_dim
    positions = {p: (start, end) for p, start, end in builder.spans}
    return dict(inputs=pin, prefix_sha256=sha256(ids.numpy().tobytes()).hexdigest(),
                sources=len(docs), header=reader.sink_len, prefix=n,
                isolated_total=n + (len(docs)-1)*reader.sink_len,
                windows=[w.shape[1] for w in windows], visible_pairs=visible, frame_lengths=lengths,
                kv_bytes=n * 2 * config.num_hidden_layers * width * 2,
                follow_suffixes=list(map(len, suffixes)), answer_tokens=answer_tokens,
                longest=longest, lead_target_ranges=[
                    (positions[plan.read_limits[q][1]], positions[positive[0]])
                    for q, (positive, _) in plan.labels.items()])


def components(reader):
    """A fresh private writer and independent transition-only control."""
    gated = GatedLatentReader(reader.model, 1024, attach_layers=(8, 17, 26, 34)).eval()
    with torch.no_grad():
        for adapter in gated.adapters.values():
            adapter.gate.fill_(.1)
    seeds = reader.model.get_input_embeddings().weight[100:108].unsqueeze(0).float()
    params = NativeWorldParameters(seeds, 1024).eval()
    return MatchedWorldFit(reader, gated, params, lambda ps: torch.optim.AdamW(
        ps, lr=1e-5, weight_decay=0., foreach=False))


def _tensors(fit):
    modules = {"writer": fit.params, "adapters": fit.gated.adapters, "control": fit.control}
    return {prefix+"."+k: v for prefix, module in modules.items() for k, v in module.state_dict().items()}


def step(fit, inputs, directory):
    """Save private weights only, never donor tensors, documents or optimizer state."""
    docs, plan, pin = inputs
    directory.mkdir(exist_ok=False)
    before = {k: t.clone() for k, t in _tensors(fit).items()}
    result = fit.pointer_step(docs, plan, max_total_tokens=512, max_corpus_tokens=4096,
                              max_grad_norm=1., replay_bytes=512*2**20)
    tensors = _tensors(fit)
    deltas = {k: float((t - before[k]).abs().max()) for k, t in tensors.items()}
    if (result["questions"] != 2 or result["writes"] < 2
            or not all(torch.isfinite(t).all() for t in tensors.values())
            or not all(deltas[k] > 0 for k in ("writer.seeds", "writer.project.weight",
                                               "writer.transition.weight", "control.weight"))
            or not all(v > 0 for k, v in deltas.items() if k.endswith((".gate", ".bridge.weight")))):
        raise RuntimeError("incomplete paired update")
    path = directory / "fit.safetensors"
    save_file(tensors, str(path))
    saved = load_file(str(path))
    if saved.keys() != tensors.keys() or any(not torch.equal(t, saved[k]) for k, t in tensors.items()):
        raise RuntimeError("checkpoint mismatch")
    with path.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    receipt = dict(result=result, changes=deltas, inputs=pin, weights=digest,
                   objective="one_read" if plan.read_limits is not None else "judged")
    (directory / "receipt.json").write_text(json.dumps(receipt, allow_nan=False), encoding="utf-8")
    return receipt


@torch.no_grad()
def restore(fit, directory, *, expected_sha256):
    """Use only a fresh private fit on the same donor. No optimizer resume."""
    from safetensors.torch import load

    if any(opt.state for opt, _ in fit._arms):
        raise ValueError("expected fresh optimizer state")
    receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
    blob = (directory / "fit.safetensors").read_bytes()
    if (receipt["inputs"] != INPUTS or receipt["weights"] != expected_sha256
            or sha256(blob).hexdigest() != expected_sha256):
        raise ValueError("unexpected weights or training inputs")
    tensors = _tensors(fit)
    saved = load(blob)
    if tensors.keys() != saved.keys() or any(
            t.shape != saved[k].shape or t.dtype != saved[k].dtype or not torch.isfinite(saved[k]).all()
            for k, t in tensors.items()):
        raise ValueError("invalid fitted tensors")
    for k, t in tensors.items():
        t.copy_(saved[k])
    if any(not torch.equal(t, saved[k]) for k, t in _tensors(fit).items()):
        raise RuntimeError("failed to restore weights")
    if isinstance(fit.reader, FitVisibilityReader):
        fit.reader._restored = (expected_sha256, _fit_versions(fit))


def _fit_versions(fit):
    return tuple((name, tensor.data_ptr(), tensor._version) for name, tensor in _tensors(fit).items())


def _read_views(rank, question, lead, paths):
    """One ranking from the verified pooled lead. Repeat both opens for each diagnostic."""
    results, row = {}, {}

    def follow(prompt):
        row.update(rank(prompt))
        return row["pointers"]

    for i, name in enumerate(("pooled", "first", "second")):
        ledger = OpenLedger(paths, 2, 4096)
        continuation = follow if not i else lambda _: row["feedback_step_rankings"][i-1]["pointers"]
        opened = read_ranked(ledger, question, lambda _: (lead,), follow=continuation)
        results[name] = (tuple(p.source_id for p, _ in opened), ledger.bytes_read)
    return row, results


def competition(row, lead, target, negatives):
    """Partition the serving order without treating unjudged passages as wrong answers."""
    order = [p.source_id for p in row["pointers"] if p.source_id != lead]
    scores = {p.source_id: s for p, s in zip(row["pointers"], row["pointer_scores"], strict=True)}
    ahead = order[:order.index(target)]
    judged = sum(n in negatives for n in ahead)
    best = next(n for n in order if n != target)
    return dict(rank=len(ahead)+1, judged_ahead=judged, unjudged_ahead=len(ahead)-judged,
                margin=scores[target]-scores[best], boundary_judged=int(best in negatives))


def _answer_suffix(prompt):
    from atlas.benchmarks.native_answer_loss import _question_suffix

    return _question_suffix(prompt + "\nGive only the short answer.")


def _ordinary_answers(reader, bank, question, lead, paths, before):
    """Private greedy outputs from the donor, without slots or latent steps."""
    from atlas.native_generate import generate_from_bank

    for supplied in (False, True):
        prompt = question
        if supplied:
            ledger = OpenLedger(paths, 1, 4096)
            ((_, passage),) = read_ranked(ledger, question, lambda _: (lead,))
            prompt = follow_prompt(question, passage)
        suffix = _answer_suffix(prompt)
        for use_bank in (False, True):
            before()
            text = suffix if use_bank else reader.sink_prefix + suffix
            result = generate_from_bank(reader, bank if use_bank else None, text,
                                        max_new_tokens=32, stop_at_newline=True,
                                        checkpoint_fn=lambda _: before())
            if (result["memory_tokens"] != (2941 if use_bank else 0) or result["latent_steps"]
                    or result["transition_mode"] != "none" or result["generated_tokens"] > 32):
                raise RuntimeError("unexpected answer conditions")
            yield dict(supplied=supplied, use_bank=use_bank, lead_bytes=len(passage) if supplied else 0,
                       **result)


def grade_answers(path, outputs):
    """Score a complete private run after generation. Never publish raw answers here."""
    from atlas.benchmarks.pilot_block_compose_musique import answer_f1_em

    records = _fit_records(path)
    expected = {(i, lead, bank) for i in range(2) for lead in (False, True) for bank in (False, True)}
    results = []
    for row in outputs:
        key = row["question"], row["supplied"], row["use_bank"]
        if key not in expected:
            raise ValueError("unexpected or repeated answer condition")
        expected.remove(key)
        record = records[key[0]]
        primary = [record["answer"]]
        aliases = primary + record["answer_aliases"]
        f1, em = answer_f1_em(row["text"], aliases)
        primary_f1, primary_em = answer_f1_em(row["text"], primary)
        results.append(dict(question=key[0], supplied=key[1], use_bank=key[2], isolate=row["isolate"],
                            f1=f1, em=em, primary_f1=primary_f1, primary_em=primary_em,
                            alias_only=bool(em and not primary_em)))
    if expected or len({r["isolate"] for r in results}) != 1:
        raise ValueError("incomplete or mixed visibility run")
    return results


def _capture_rank(project, rank, table, prompt, queries, key):
    """Capture only the final two value rows and require exact self replay."""
    steps = []

    def observe(module, args, out):
        if out.shape == (1, 1, 1024):
            steps.append(out.detach().clone())

    with project.register_forward_hook(observe):
        result = rank(prompt)
    if len(steps) != 2 or key in queries:
        raise RuntimeError("expected two private value projections per condition")
    values = torch.cat(steps, 1).reshape(1, 2, 8, 128).transpose(1, 2).contiguous()
    pointers, scores = table.score({35: (None, values)}, 36, 2, len(table.pointers))
    if pointers != result["pointers"] or scores != result["pointer_scores"]:
        raise RuntimeError("private value replay differs from live ranking")
    queries[key] = (sha256(prompt.encode()).hexdigest(), values)
    return result


def _checked_live(live, traces, keys):
    """Align both original qualify outputs before replaying any intervention."""
    aligned = {}
    for trace in traces:
        if trace.get("pooled_ids", {}).keys() != keys:
            raise ValueError("missing private live read identities")
        for i, arm in keys:
            aligned[trace["isolate"], i, arm] = None
    for row in live:
        key = row["isolate"], row["question"], row["arm"]
        if key not in aligned or aligned[key] is not None:
            raise ValueError("unexpected or repeated live condition")
        trace = traces[int(key[0])]
        if (row["writes"] != 1 or row["isolate"] is not trace["isolate"]
                or any(row[k] != trace[k] for k in ("stable", "later", "checkpoint"))):
            raise ValueError("live run does not match captured bank")
        aligned[key] = row
    if any(row is None for row in aligned.values()):
        raise ValueError("missing live condition")
    return aligned


def crossed_reads(path, joint, isolated, *, live=None, split_center=False):
    """Cross captured queries and passage tables, optionally varying query centering separately."""
    from atlas.benchmarks.native_value_index import ValueIndex

    arms = ("matched", "off", "pause", "off_pause")
    keys = {(i, arm) for i in range(2) for arm in arms}
    for expected, trace in enumerate((joint, isolated)):
        if (trace["isolate"] is not bool(expected) or trace["checkpoint"] != CUTOFF
                or trace["queries"].keys() != keys):
            raise ValueError("incomplete or mismatched visibility trace")
    if joint["stable"] != isolated["stable"] or joint["later"] == isolated["later"]:
        raise ValueError("inconsistent prefill intervention")
    traces = (joint, isolated)
    originals = _checked_live(live, traces, keys) if live is not None else None
    data, cases = _bank(path)
    rows = []
    with TemporaryDirectory() as folder:
        _, _, paths, pointers = build_bank(data, folder)
        tables = [(s, s) for s in traces]
        if split_center:
            tables.extend(((joint, isolated), (isolated, joint)))
        for source, center in tables:
            table = source["table"]
            if (table.pointers != joint["table"].pointers or len(table.pointers) != len(data)
                    or set(table.pointers) != set(pointers.values())):
                raise ValueError("unaligned pointer inventory")
            if source is not center:
                table = ValueIndex.from_centered(table.pointers, table.rows, center["table"].center)
            for query in (joint, isolated):
                for i, (question, lead, target, negatives) in enumerate(cases):
                    for arm in arms:
                        pin, values = query["queries"][i, arm]
                        ledger = OpenLedger(paths, 2, 4096)
                        ranking = {}

                        def follow(prompt):
                            if sha256(prompt.encode()).hexdigest() != pin:
                                raise ValueError("mismatched verified prompt")
                            order, scores = table.score({35: (None, values)}, 36, 2, len(data))
                            ranking.update(pointers=order, pointer_scores=scores)
                            return order

                        opened = read_ranked(ledger, question, lambda _: (pointers[lead],), follow=follow)
                        if ledger.verified != 2 or len(opened) != 2:
                            raise RuntimeError("incomplete crossed read")
                        result = dict(question=i, arm=arm, isolated_table=source["isolate"],
                                      isolated_query=query["isolate"], spent=ledger.bytes_read,
                                      hit=int(opened[1][0].source_id == target),
                                      **competition(ranking, lead, target, negatives))
                        if split_center:
                            result["isolated_center"] = center["isolate"]
                        if originals is not None and source is center is query:
                            original = originals[source["isolate"], i, arm]
                            live_ids = source["pooled_ids"][i, arm]
                            if (tuple(p.source_id for p, _ in opened) != live_ids
                                    or result["spent"] != original["bytes"]["pooled"]
                                    or result["hit"] != original["hits"]["pooled"]
                                    or any(result[k] != original[k] for k in (
                                        "rank", "margin", "judged_ahead", "unjudged_ahead",
                                        "boundary_judged"))):
                                raise RuntimeError("offline replay differs from live pooled read")
                        rows.append(result)
    return rows


def qualify(fit, path, before, *, answer_log=None, readout_trace=None):
    """In-sample wiring check on the two training cases. Never select a checkpoint here."""
    from atlas.benchmarks.native_session import NativeSession

    data, cases = _bank(path)
    exact = isinstance(fit.reader, FitVisibilityReader)
    if readout_trace is not None and (not exact or type(readout_trace) is not dict or readout_trace):
        raise ValueError("readout capture requires exact prefill and a fresh private dictionary")
    if answer_log is not None and (not exact or type(answer_log) is not list or answer_log):
        raise ValueError("answer capture requires exact prefill and a fresh private list")
    if exact and getattr(fit.reader, "_restored", None) != (CUTOFF, _fit_versions(fit)):
        raise ValueError("restore the frozen cutoff fit before exact comparison")
    settings = (dict(max_total_tokens=4096) if exact else
                dict(max_total_tokens=512, slot_only_max_corpus_tokens=4096))
    session = NativeSession(fit.reader, fit.gated, fit.params, **settings)
    arms = [("matched", True, False, None), ("off", False, False, None),
            ("pause", True, True, None), ("off_pause", False, True, None)]
    if not exact:
        arms.insert(2, ("trained_off", False, False, fit.control))
    rows, answers, queries, pooled_ids = [], [], {}, {}
    with TemporaryDirectory() as folder:
        atlas, directory, paths, pointers = build_bank(data, folder)
        try:
            if exact:
                before()
            version = session.load_atlas(atlas, directory, data, enable_ranking=True)
            extra = {}
            if exact:
                bank = session._worlds.head().payload.bank
                extra = dict(isolate=fit.reader.isolate, checkpoint=CUTOFF,
                             **bank_checks(bank, fit.reader._first_end))
            for i, (question, lead, target, negatives) in enumerate(cases):
                for arm, slots, pause, transition in arms:
                    before()

                    def rank(prompt):
                        return session._rank(prompt, version=version, k=len(data), use_slots=slots,
                                             pause=pause, trained_off=transition, details=True,
                                             step_diagnostics=True)

                    if readout_trace is not None:
                        from functools import partial
                        table = session._worlds.head().payload.binding.value_index
                        project = fit.reader.model.model.layers[35].self_attn.v_proj
                        rank = partial(_capture_rank, project, rank, table, queries=queries, key=(i, arm))
                    row, views = _read_views(rank, question, pointers[lead], paths)
                    if readout_trace is not None:
                        pooled_ids[i, arm] = views["pooled"][0]
                    if exact and (row["memory_tokens"] != 2941 or row["writer_passes"] != 1
                                  or row["latent_steps"] != 2 or row["generated_tokens"]):
                        raise RuntimeError("unexpected exact read budget")
                    if set(row["pointers"]) != set(pointers.values()):
                        raise RuntimeError("incomplete pooled ranking")
                    scores = dict(zip(row["pointers"], row["pointer_scores"], strict=True))
                    logits = torch.tensor([scores[pointers[k]] for k in [target, *negatives]]) / .07
                    loss = torch.nn.functional.softplus(logits[1:].logsumexp(0) - logits[0])
                    rows.append(dict(question=i, arm=arm, loss=float(loss), writes=row["writer_passes"],
                                     hits={k: int(target in ids) for k, (ids, _) in views.items()},
                                     bytes={k: n for k, (_, n) in views.items()},
                                     **extra, **competition(row, lead, target, negatives)))
                if answer_log is not None:
                    answers.extend(dict(question=i, isolate=fit.reader.isolate, **answer)
                                   for answer in _ordinary_answers(
                                       fit.reader, bank, question, pointers[lead], paths, before))
        finally:
            session.invalidate()
    if answer_log is not None:
        answer_log.extend(answers)
    if readout_trace is not None:
        readout_trace.update(extra, table=table, queries=queries, pooled_ids=pooled_ids)
    return rows
