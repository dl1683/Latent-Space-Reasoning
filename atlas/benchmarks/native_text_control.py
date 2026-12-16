"""Full-width independent text re-encoding control for the public NF4 fit bank."""
import csv
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from atlas.benchmarks.native_nf4 import _pack_cpu
from atlas.benchmarks.native_nf4_fit import _bank, competition
from atlas.benchmarks.native_shared_lead import build_bank
from atlas.benchmarks.verified_opens import OpenLedger, read_ranked


REVISION = "2c4565515e0f265c6511776e7193b22c0968ddc7"
DOCUMENT = "Represent the user's input."
QUESTION = "Given a question, retrieve relevant passages that answer the question."
FOLLOW = "Given a question and an already read passage, retrieve additional evidence needed to answer the question."


def _unique_continuation(data, lead, charged):
    """Only for legacy two-open whole-passage receipts on this fixed inventory."""
    matches = [k for k, raw in data.items() if k != lead and len(raw) + len(data[lead]) == charged]
    if len(matches) != 1:
        raise ValueError("byte count cannot identify a unique continuation")
    return matches[0]


def audit_matched(path):
    """Return the four public matched choices for manual evidence review, never for ranking."""
    data, cases = _bank(path)
    result = []
    with Path(__file__).with_name("native_nf4_cutoff.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["arm"] != "matched":
                continue
            i = int(row["question"])
            question, lead, target, negatives = cases[i]
            key = _unique_continuation(data, lead, int(row["pooled_bytes"]))
            if (int(key == target) != int(row["pooled_hit"]) or key == target
                    or int(key in negatives) != int(row["boundary_judged"])):
                raise ValueError("inconsistent legacy receipt")
            result.append((row["objective"], i, question, data[lead], data[target], key, data[key]))
    if sorted((a, i) for a, i, *_ in result) != [("baseline", 0), ("baseline", 1), ("cut", 0), ("cut", 1)]:
        raise ValueError("expected both matched pairs")
    return result


def text_encoder(root, before):
    """Use only the Qwen3-VL-Embedding-8B language trunk on text-only messages."""
    from accelerate import init_empty_weights
    from transformers import AutoProcessor, Qwen3VLConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    if root.name != REVISION:
        raise ValueError("expected pinned 8B snapshot")
    processor = AutoProcessor.from_pretrained(root, local_files_only=True)
    tok = processor.tokenizer
    tok.padding_side = "left"
    cfg = Qwen3VLConfig.from_pretrained(root, local_files_only=True).text_config
    cfg._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        model = Qwen3VLTextModel(cfg)
    _pack_cpu(model, root, "model.language_model.").eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(texts, instruction):
        prompts = [processor.apply_chat_template(
            [{"role": role, "content": [{"type": "text", "text": content}]}
             for role, content in (("system", instruction), ("user", text))],
            tokenize=False, add_generation_prompt=True) for text in texts]
        lens = [len(row) for row in tok(prompts, truncation=False)["input_ids"]]
        if not lens or max(lens) > 1200:
            raise ValueError("empty input or oversized frame")
        order = sorted(range(len(lens)), key=lens.__getitem__)
        result = torch.empty(len(order), 4096)
        while order:
            count = min(8, len(order))
            while count * lens[order[count-1]] > 1200:
                count -= 1
            batch, order = order[:count], order[count:]
            x = tok([prompts[i] for i in batch], padding=True, truncation=False, return_tensors="pt")
            mask = x.attention_mask
            if mask.sum(1).tolist() != [lens[i] for i in batch] or not mask[:, -1].all():
                raise ValueError("truncated or right-padded batch")
            before(count, mask.shape[1])
            out = model(input_ids=x.input_ids, attention_mask=mask,
                        position_ids=(mask.cumsum(1)-1).clamp_min(0), use_cache=False)
            pooled = out.last_hidden_state[:, -1].float()
            if not torch.isfinite(pooled).all() or not pooled.norm(dim=1).gt(0).all():
                raise ValueError("invalid terminal row")
            result[batch] = torch.nn.functional.normalize(pooled, dim=1)
        return result

    return encode


def evaluate(path, encode):
    data, cases = _bank(path)
    keys = sorted(data)
    documents = encode([data[k].decode() for k in keys], DOCUMENT)
    questions = encode([q for q, *_ in cases], QUESTION)
    rows = []
    with TemporaryDirectory() as folder:
        _, _, paths, pointers = build_bank(data, folder)
        for i, (question, lead, target, negatives) in enumerate(cases):
            for mode in ("question", "verified"):
                ledger = OpenLedger(paths, 2, 4096)
                rank = {}

                def follow(prompt):
                    query = questions[i] if mode == "question" else encode([prompt], FOLLOW)[0]
                    scores = documents @ query
                    order = torch.argsort(scores, descending=True, stable=True)
                    rank.update(pointers=[pointers[keys[j]] for j in order.tolist()],
                                pointer_scores=scores[order].tolist())
                    return rank["pointers"]

                opened = read_ranked(ledger, question, lambda _: (pointers[lead],), follow=follow)
                if len(opened) != 2 or ledger.verified != 2:
                    raise ValueError("expected two verified opens")
                rows.append(dict(question=i, mode=mode, hit=int(opened[1][0].source_id == target),
                                 bytes=ledger.bytes_read, **competition(rank, lead, target, negatives)))
    return rows


def export_text_map(data, encode, *, runtime):
    """Compile once without questions. Keep the digest separate from the private map."""
    from atlas.benchmarks.native_multimodal_map import SourceMap
    from atlas.benchmarks.portable_joint_map import export

    keys = tuple(sorted(data))
    vectors = encode([data[k].decode() for k in keys], DOCUMENT)
    receipts = tuple((len(data[k]), sha256(data[k]).hexdigest()) for k in keys)
    index = SourceMap(keys, (False,)*len(keys), receipts, (), vectors)
    return export(index, runtime=runtime, view="independent")


def read_two(plan, question, encode, ledger, *, refine=True):
    """Find the first source without a supplied lead. Return only verified payloads.

    plan can be a portable Reader.plan method or an equivalent JSON-lines RPC.
    The caller owns the encoder, current source manifest and a fresh ledger.
    """
    from atlas.benchmarks.verified_opens import follow_prompt

    if ledger.calls or ledger.bytes_read or ledger.budget_denied:
        raise ValueError("expected a fresh ledger")
    vector = encode([question], QUESTION)[0].tolist()
    receipts, opened = [], []
    for i in range(2):
        if ledger.calls >= ledger.max_calls or ledger.bytes_read >= ledger.max_bytes:
            break
        if i and refine:
            vector = encode([follow_prompt(question, opened[0][1])], FOLLOW)[0].tolist()
        result = plan(vector=vector, opened=list(receipts), max_bytes=ledger.max_bytes-ledger.bytes_read,
                      limit=1, kind="nonimage")
        if not result["candidates"]:
            break
        item, = result["candidates"]
        if any(key == item["id"] for key, _ in opened):
            raise RuntimeError("repeated source")
        raw = ledger.open(item["id"], 0, item["bytes"], item["sha256"])
        if raw is None:
            raise RuntimeError("unverified source")
        receipts.append(item)
        opened.append((item["id"], raw))
    return tuple(opened)
