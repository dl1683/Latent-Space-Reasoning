"""Query-blind occurrence closure over a pinned Relex contextual anchor.

An occurrence proposal is not an entity assertion or a relation prediction.
This module performs exact lexical candidate repair, not learned identity.
The numerical scorer is a separate, fail-closed checkpoint qualification seam.
"""
from collections import defaultdict
from hashlib import sha256
import json
import unicodedata


def digest(data):
    return sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def identity(text):
    return digest(' '.join(unicodedata.normalize('NFKC', text).casefold().split()).encode())


def propose(manifest, documents, *, max_candidates=128):
    """Use only native-admitted identities; discover their other exact occurrences.

    Run at ingestion or explicit maintenance, not during warm requests. Uses
    native word offsets, including punctuation; no tokenizer or gold input.
    Refuse overflow rather than silently dropping candidates. Original rows
    stay immutable. Source-local exact spans are necessary but not sufficient
    evidence of semantic identity. All new rows remain proposals.
    """
    docs = {d['source_id']: d['text'] for d in documents}
    sources = {s['source_id']: s for s in manifest['sources']}
    if len(docs) != len(documents) or len(sources) != len(manifest['sources']) or set(docs) != set(sources):
        raise ValueError('Source roster mismatch')
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError('Invalid candidate budget')
    starts, ends = manifest['word_starts'], manifest['word_ends']
    if not manifest.get('world_pin') or not starts or len(starts) != len(ends):
        raise ValueError('Invalid word offsets')
    for sid, s in sources.items():
        if (type(s['char_start']) is not int or type(s['char_end']) is not int or not 0 <= s['char_start'] < s['char_end'] or
                digest(docs[sid].encode()) != s['source_sha256'] or len(docs[sid]) != s['char_end'] - s['char_start']):
            raise ValueError('Source hash or length mismatch')
    word_sources = []
    prev = -1
    for a, b in zip(starts, ends):
        found = [s for s in sources.values() if s['char_start'] <= a < b <= s['char_end']]
        if type(a) is not int or type(b) is not int or a < prev or len(found) != 1:
            raise ValueError('Invalid word locator')
        word_sources.append(found[0]['source_id'])
        prev = b

    def row(a, b):
        sid = word_sources[a]
        s = sources[sid]
        if word_sources[b-1] != sid:
            raise ValueError('Cross-source candidate')
        loc = dict(source_id=sid, start=starts[a]-s['char_start'], end=ends[b-1]-s['char_start'], source_sha256=s['source_sha256'])
        return dict(loc, id=digest(canonical(loc)), word_start=a, word_end=b,
                    identity_sha256=identity(docs[sid][loc['start']:loc['end']]))

    seen, lengths, seed_ids = set(), set(), defaultdict(list)
    for c in manifest['candidates']:
        a, b = c['word_start'], c['word_end']
        if not 0 <= a < b <= len(starts) or any(c.get(k) != v for k, v in row(a, b).items()) or c['id'] in seen:
            raise ValueError('Invalid or duplicate admitted candidate')
        seen.add(c['id'])
        lengths.add(b-a)
        seed_ids[c['identity_sha256']].append(c['id'])
    proposals = []
    for a in range(len(starts)):
        for width in sorted(lengths):
            b = a + width
            if b > len(starts) or word_sources[a] != word_sources[b-1]:
                continue
            c = row(a, b)
            if c['id'] not in seen and c['identity_sha256'] in seed_ids:
                proposals.append(dict(c, seed_ids=sorted(seed_ids[c['identity_sha256']])))
    if len(seen) + len(proposals) > max_candidates:
        raise ValueError('Occurrence closure exceeds candidate budget')
    return dict(parent_world_pin=manifest['world_pin'], policy='exact-existing-identity-same-native-word-width-v1',
                candidates=proposals, original_count=len(seen), candidate_budget=max_candidates)


def score_spans(model, arrays, spans):
    """Experimental seam: explicit half-open word spans -> native endpoint rows.

    Call on an admitted, verified full-anchor world with the pinned eval model.
    No encoder call; the original endpoint vectors must first be reproduced by
    the caller using precisely this function before accepting any new rows.
    This function is not an alternative admission gate or a publication path.
    """
    import torch
    import numpy as np
    if model.training or model.model.training or model.config.span_mode != 'token_level':
        raise ValueError('Requires pinned eval token-level model')
    words = arrays['word_states']
    mask = arrays['word_mask']
    if (words.dtype != np.float32 or words.ndim != 3 or words.shape[0] != 1 or not np.isfinite(words).all() or
            mask.dtype != np.bool_ or mask.shape != words.shape[:2] or not mask.all()):
        raise ValueError('Invalid complete word anchor')
    if not spans or len(set(spans)) != len(spans) or any(type(a) is not int or type(b) is not int or not 0 <= a < b <= words.shape[1] for a,b in spans):
        raise ValueError('Invalid explicit spans')
    idx = torch.tensor([[(a,b-1) for a,b in spans]], dtype=torch.long)
    with torch.inference_mode():
        result = model.model.span_rep_layer(torch.from_numpy(words.copy()), idx)
    if tuple(result.shape) != (1,len(spans),words.shape[2]) or not torch.isfinite(result).all():
        raise ValueError('Unexpected native span projection shape/value')
    return result.detach().cpu().numpy()


def score_proposed_pairs(model, manifest, arrays, proposal, *, tolerance=1e-5, block_size=64):
    """Project candidate endpoints and score new source-local directed pairs.

    Input must come from the verified Relex loader and propose(). Returns a
    candidate delta, never a publication. Existing scores are not rewritten.
    Replay the old projection and exact old pair-input construction before
    scoring new pairs; a failed numerical check refuses the entire delta.
    All predicate competitors survive. No entity/semantic threshold is set.
    """
    import numpy as np
    import torch
    if (proposal['parent_world_pin'] != manifest['world_pin'] or
            getattr(model, '_resident_model_pin', None) != manifest['model_pin'] or
            model.config.relations_layer != 'none' or model.config.triples_layer is not None):
        raise ValueError('World/model/projection mismatch')
    if not 0 < tolerance <= 1e-5 or type(block_size) is not int or block_size < 1:
        raise ValueError('Invalid numerical gate or block size')
    valid = np.flatnonzero(arrays['entity_mask'][0])
    old_spans = [(int(a), int(b)+1) for a,b in arrays['entity_spans'][0,valid]]
    old = arrays['endpoint_vectors'][0,valid]
    replay = score_spans(model, arrays, old_spans)[0]
    error = float(np.max(np.abs(replay-old)))
    if not np.isfinite(error) or error > tolerance:
        raise ValueError(f'Old endpoint projection not qualified: {error}')
    # Check actual captured native pair inputs, including pairs excluded from
    # source-local composition. No assumed flattening or head/tail order.
    native_vectors = arrays['endpoint_vectors'][0]
    for i in np.flatnonzero(arrays['pair_mask'][0]):
        h,t = arrays['pair_indices'][0,i]
        if not np.array_equal(np.concatenate((native_vectors[h],native_vectors[t])), arrays['pair_inputs'][0,i]):
            raise ValueError('Native pair input is not ordered endpoint concatenation')
    by_span = {span: v for span,v in zip(old_spans,old)}
    original = manifest['candidates']
    new = proposal['candidates']
    if not new:
        return dict(parent_world_pin=manifest['world_pin'], old_endpoint_max_error=error, pairs=[], logits=[])
    if len(original) != proposal['original_count'] or len(original)+len(new) > proposal['candidate_budget']:
        raise ValueError('Candidate budget or inventory mismatch')
    new_spans = [(c['word_start'],c['word_end']) for c in new]
    if any(s in by_span for s in new_spans):
        raise ValueError('Proposal repeats an original native span')
    old_rows = [by_span[(c['word_start'],c['word_end'])] for c in original]
    new_rows = score_spans(model, arrays, new_spans)[0]
    rows = original + new
    if len({c['id'] for c in rows}) != len(rows):
        raise ValueError('Duplicate occurrence ID')
    vectors = np.concatenate((np.asarray(old_rows), new_rows), axis=0)
    prompts = torch.from_numpy(arrays['relation_states'].copy())
    pairs = [(h,t) for h in range(len(rows)) for t in range(len(rows))
             if h != t and (h >= len(original) or t >= len(original))
             and rows[h]['source_id'] == rows[t]['source_id']]
    logits = []
    with torch.inference_mode():
        for start in range(0,len(pairs),block_size):
            block = pairs[start:start+block_size]
            h,t = zip(*block)
            pair_inputs = torch.from_numpy(np.concatenate((vectors[list(h)],vectors[list(t)]),axis=-1)[None])
            scores = torch.einsum('BND,BCD->BNC',model.model.pair_rep_layer(pair_inputs),prompts)
            if scores.shape != (1,len(block),len(manifest['relations'])) or not torch.isfinite(scores).all():
                raise ValueError('Invalid native pair output')
            logits.extend(scores[0].tolist())
    return dict(parent_world_pin=manifest['world_pin'], old_endpoint_max_error=error,
                pairs=[(rows[h]['id'],rows[t]['id']) for h,t in pairs], logits=logits)
