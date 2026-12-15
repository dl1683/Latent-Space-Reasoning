"""Fresh public TRAIN development inputs for the matched facet experiment."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.benchmarks.embedding_2wiki import _training_panels
from atlas.benchmarks.native_facet_framing import frame
from atlas.benchmarks.embedding_support_groups import incoming_links, support_groups
from atlas.engine import Atlas


QUERY = "Given a question, retrieve relevant passages that answer the question."


PINS = (
    "23fc4fcc34768915ca975c0967f76841ece3e962fdee05e733c5192bdb895e43",
    "281ee3c7b9ab72457dbf6033f4cf4ca1fa5ab527e3277b55e42ba32a7fa36069",
    "89392c2a473134db2d3587efc39e42c2ccf8b1b8411d092b70f1a0aa7394ae1a",
    "f6a93e51c5e47da31af5123b932421cab19b0fb250cfe1d20f0a502393e83b8c",
    "6c2ff72ec0575a477ea8d0a6008fcd019f3aa2c13553258054d6d8c730f2c6d2",
    "7218f28bd8119cb926318a40bb444f27c86678164868a72b123dd46d0ca74e4e",
    "c0887ed241bfcc3f1a57b31c79fc53045739da3083a30ec21221ab2ea3aee7df",
    "09d3d2c2c2a88e9c9c63595c84d0f3457faaed32d3977db6ccf94ed67e662322",
)


UNLINKED = (
    "82e5e08be29b6afe8d66dddd8ddabbd395e0a1043bcb0ec13c6ebcfe8be0f7dc",
    "8f3d34441db12539ff915e108f06f4143ed1344f1bf88cdd4fdf4770eea2a59f",
    "c3e82a49cfaff49dca7eebbaeb041356120a7ea12af676f1341f44b56caaaa2a",
    "5c1d801fe72d1aba4cb4baeccf4210383e87ead93e641bf05626d74b97a85f39",
    "cd3bfcb5444249a681ffedd922f8c835c341ba54494ccd53b0d864f279262db9",
    "9fa947e7a3b86ef5d4817c8ae8e191e4bff15a2086fc706b8212536a938240fd",
    "de56f5825a335f130ca9b26f98d750c82d6d65e26eb612bc26f4116c9f54571b",
    "0f8ac0fc8ab333586fe0c9032b1563897c078ea178f5d5081253d24924359d2b",
)


def panels(wiki, musique, tokenizer, *, unlinked=False):
    """First eight consecutive pairs passing size and source checks after skip 480."""
    parts = _training_panels(wiki, musique, (480, 560, 640, 720), candidate_count=16384, grouped=True)
    groups = (item for part in parts for item in part)
    selected = []
    for data, (question, gold), changed in groups:
        if changed or len(data) != 10 or len(gold) != (2 if unlinked else 4):
            continue
        if unlinked and support_groups(incoming_links(data), [gold])[0] == "direct":
            continue
        if len(frame(tokenizer, question, system=QUERY)[0]) > 128:
            continue
        if sum(len(frame(tokenizer, text.decode())[0]) for text in data.values()) > 1450:
            continue
        with TemporaryDirectory() as directory:
            atlas = Atlas()
            atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=Path(directory))
            texts = [data[p.source_id][p.byte_start:p.byte_end].decode()
                     for p in (atlas.snapshot.pointers[i] for i in atlas.snapshot.active_ids)]
            if sum(len(frame(tokenizer, text)[0]) for text in texts) > 1450:
                continue
        selected.append((data, (question, gold)))
        if len(selected) == 16:
            break
    if len(selected) != 16:
        raise ValueError("incomplete development panel")
    pins = UNLINKED if unlinked else PINS
    for (a, first), (b, second), pin in zip(selected[::2], selected[1::2], pins, strict=True):
        data = dict(sorted((a | b).items()))
        digest = sha256(repr((data, first[0], second[0])).encode()).hexdigest()
        if digest != pin or len(data) != 20:
            raise ValueError("development input mismatch")
        yield data, (first, second), digest
