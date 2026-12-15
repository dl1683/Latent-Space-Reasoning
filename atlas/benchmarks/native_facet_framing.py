"""Content positions for native_facet_capture using the Qwen3-VL-Embedding-8B tokenizer.

    records, content_positions = zip(*(frame(tokenizer, text) for text in documents))

Pass both sequences to native_facet_capture.capture with the authorized
forward and resource guard. Each record includes its own generation prompt.
Use the query system prompt separately for query token positions. Tokenizing
all records individually does not establish that they fit together.

Tokenizer-only check on revision 2c4565515e0f265c6511776e7193b22c0968ddc7
with embedding_hybrid_controls.training_inputs. Frame each complete UTF-8
source independently and each query with the query instruction in
embedding_2wiki. Decode selected IDs with clean_up_tokenization_spaces=False
and compare after stripping edge whitespace. All 6606 sources matched
(630265 content IDs of 755779 total), as did all 720 queries (12244 of
30244). No model inference or validation of backend attention masks.
"""


def frame(tokenizer, text, *, system="Represent the user's input."):
    """Return the complete framed token IDs and content-only token positions.

    Tokenize the exact rendered chat. Check against direct template IDs.
    A token straddling the framing boundary can be dropped only when the
    excluded content is whitespace. Fail closed on lost text or control IDs.
    """
    if not isinstance(text, str) or not text.strip() or not tokenizer.is_fast:
        raise ValueError("expected nonempty text and a fast offset tokenizer")

    def render(body, tokenize=False):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": body}]
        return tokenizer.apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=True,
                                             return_dict=False)

    marker = "ATLAS_CONTENT_5b4fa23e"
    prefix, suffix = render(marker).split(marker)
    rendered = render(text)
    if rendered != prefix + text + suffix:
        raise ValueError("chat template changed content")
    encoded = tokenizer(rendered, add_special_tokens=False, truncation=False,
                        return_offsets_mapping=True)
    ids = tuple(encoded["input_ids"])
    if ids != tuple(render(text, True)):
        raise ValueError("template and offset tokenizations differ")
    special = set(tokenizer.all_special_ids)
    start, end = len(prefix), len(prefix) + len(text)
    positions = []
    cursor = start
    for i, (token, (a, b)) in enumerate(zip(ids, encoded["offset_mapping"], strict=True)):
        if not start <= a < b <= end:
            continue
        if token in special or rendered[cursor:a].strip():
            raise ValueError("control token or missing content")
        positions.append(i)
        cursor = max(cursor, b)
    if not positions or rendered[cursor:end].strip():
        raise ValueError("incomplete content coverage")
    return ids, tuple(positions)
