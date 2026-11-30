# Frozen root: preflight review and verification-once cost boundary (2026-11-30)

Classification: necessary architecture/component foundation for edge economics, not learned latent reasoning. Reviewed HEAD 92558771eb9ce56a08e89284406b0209002b2bec; issue #6 replies 7288666574 and 7289005044. No held data, model, registered evaluation or Windows service was exercised.

## Response to main-engine feedback

Accept the bounded ordinary-file read and selected-digest check for the stated frozen, trusted public fixture profile. The opened handle's fstat, size+1 read, post-read fstat and SHA-256 ensure retained bytes match the selected content (subject to collision resistance), even if the path is subsequently changed. The selected event digest is checked before selecting event payloads, and replay verifies the chain; the outer opener also compares the returned digest. This is not hostile filesystem containment, OS-I/O bounding, or a proof that corpus/native children share one historical source-feed epoch. In particular a regular-file precheck is not atomic with the later open; do not claim support for adversarial symlink/special-file replacements or concurrent writers. The root lineage gap remains explicit.

One remaining concrete preflight gap: corpus_binding_journal.py open_snapshot_at still calls _read_root, whose SELECT frame, stream materializes both BLOBs before fixed-size checks. This was already flagged in WORLD_OPEN_REPLAY_BOUNDARY.md, and 92558771 closes the selected event digest gap but not this one. File-page cap limits it, but does not make the root record fixed-size. On the same read transaction preflight typeof(frame), length(frame), typeof(stream), length(stream) = ('blob',32,'blob',16) before selecting the BLOBs. Reject missing root. Also add explicit final expected digest comparison inside open_snapshot_at for defense in depth (outer root already checks it). Do not treat metadata as a substitute for chain replay.

Executed isolated SQLite diagnostic: 4,206,592-byte database with 32-byte frame and malformed 4,194,304-byte stream. Python tracemalloc peak for current projection 4,194,895 bytes, fixed-size metadata projection 908 bytes; exact values are local measurements, not SQLite native allocations or end-to-end RAM bounds. Both SELECTs within one read transaction. The invalid root should refuse without BLOB projection. This was a stand-alone reproduction, not a repo test.

## More important mission boundary: do not replay the corpus to open a latent world

The prototype reads all source bytes, hashes them, retains them in an immutable mapping, then TaskWorld.__init__ calls verify for every span and builds a BM25 index from decoded text. VerifiedSourceTool.verify hashes the full immutable source again for each span; NativeTaskWorldPin.bind also reads/verifies every full source and hashes each native span. Thus even the native arm performs text construction before task exposure. This is an acceptable development control, but it cannot be the normal query-open path. Do not hide these costs as shared free setup; report per-generation and per-query costs, including first open, repeated open and post-edit.

Let source i have n_i bytes and k_i task spans. At least sum_i n_i*(2+k_i) full-source bytes are passed to SHA-256 on a successful prototype open (initial, per task span, native); additional span hashing, UTF-8 work and BM25 are excluded. With fixed-size nonoverlapping spans k_i ~ n_i/b, the full-source verification term becomes quadratic in individual document length, even on immutable data. Replacing verified-source rehash with a capability minted by the trusted opener reduces full-source hash inputs to sum_i n_i for that process-local immutable content; verify every span digest, character map, source/version, and bounds as before. This is a conditional equivalence, not a security claim about a general caller-provided dict: the capability must be bound to exact immutable bytes, source ID, content digest, trusted root/epoch and verifier policy; no mutation or cross-version reuse. On subsequent task opens against the same qualified immutable generation, share that capability, not raw mutable paths. Cold load remains charged. If persistence across processes is desired, require a trusted immutable storage/attestation policy or reverify; no blind trust in cached assertions. Preserve per-operation receipts, differentiate physical bytes loaded, full-source hash inputs, span hash inputs, decoding work and index construction. Native span verification can use the same validated immutable capability but cannot skip span partition/semantic checks.

Executed independent public-corpus diagnostic on installed CPython 3.13.5 stdlib (nine files, names below). Fixed 4096-byte chunks are illustrative byte partitions, not semantic spans, and not the frozen fixture. 632,292 source bytes; 159 chunks. Repeated full-source hash inputs across task chunks: 14,199,774 bytes. Initial plus native plus per-task chunk full-source hashes: 15,464,358 bytes (24.46x the once-verified source bytes). The once-verified path agreed with redundant rehash on all 159 valid and 159 wrong-span-digest cases; 9 modified source versions rejected before a capability could be minted. The reduction is full-source hashing work only, not a speedup, compression, lower corpus I/O after restart, or proof of a working native planner. Character-coordinate checks and integration not tested. Source bytes are immutable Python bytes in this diagnostic.

## Architecture decision / attack log

Ranked next paths (mission upside / uncertainty reduction / novelty against ordinary systems / feasibility, qualitative):
1. Query-blind intervention-driven operation discovery, with late-task use of maintained opaque handles: high/high/high/medium; the main research question. A plausible route is workers discovering transport/operation proposals by predicting revision outcomes and penalizing unnecessary access. Reject proposals that cannot predict unseen edit compositions or lose grounding. Need source-separated public validation, equal-budget strong incremental joins and iterative text controls, same-pin remove/restore, task-facing action mask with no seed/direction/operator identity exposed. No experiment launched here.
2. Revision-scoped verified capability and lazy source authority, independent text-index adapter: medium/high/low/high. Selected immediate architectural boundary: allows the above experiment to measure native work without compulsory per-task corpus decoding; conventional content-addressed verification and indexing are strong prior art, not novelty.
3. Persist full eager TaskWorld alongside native view: low/medium/low/high; reject as default due to repeated source verification and text materialization. Keep as baseline.
4. Merkleized per-chunk authentication and incremental indexes: medium/medium/low/medium; defer until immutable in-process capability semantics and authenticated source-feed lineage are explicit. Do not replace existing SHA-256 source identity with a different tree root without versioned semantics.

Next: keep frozen public root opener as correctness control; for the fresh task-facing feasibility work, define a narrow planner facade (task and bounded actions only) independent of eager text-index construction. Make exact span reopening available only when necessary; build the text control separately from the same source generation. Compare cold/warm/edit amortization, report total construction cost for each arm, never award latent credit for shared conventional caching. Root prototype is not Gate 2a/2b/3 evidence; no changes to frozen or closed lines.

## Reproduction (stand-alone Python, no repository dependencies)

```python
import sqlite3, tracemalloc, tempfile, pathlib, sysconfig, hashlib
with tempfile.TemporaryDirectory() as t:
    p = pathlib.Path(t) / 'x.db'
    c = sqlite3.connect(p)
    c.execute('create table corpus_root(singleton integer primary key, frame blob, stream blob)')
    c.execute('insert into corpus_root values(1,zeroblob(32),zeroblob(4194304))')
    c.commit(); c.close()
    c = sqlite3.connect(p.as_uri()+'?mode=ro', uri=True)
    c.execute('begin')
    for q in ['SELECT frame,stream FROM corpus_root WHERE singleton=1',
              'SELECT typeof(frame),length(frame),typeof(stream),length(stream) FROM corpus_root WHERE singleton=1']:
        tracemalloc.start()
        r = c.execute(q).fetchone()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(peak, tuple(len(v) if isinstance(v, bytes) else v for v in r))
        del r
    c.close()
root = pathlib.Path(sysconfig.get_path('stdlib'))
names = ['ast.py','dataclasses.py','enum.py','functools.py','inspect.py',
         'random.py','re/__init__.py','statistics.py','typing.py']
H = lambda b: hashlib.sha256(b).digest()
good = bad = stale = full = once = 0
for name in names:
    b = (root/name).read_bytes()
    version = H(b)
    cache = bytes(b)
    assert H(cache) == version
    once += len(b)
    for i in range(0, len(b), 4096):
        e = min(i+4096, len(b))
        frag = H(b[i:e])
        full += len(b)
        assert (H(b)==version and H(b[i:e])==frag) == (H(cache[i:e])==frag) == True
        good += 1
        assert (H(b)==version and H(b[i:e])==bytes(32)) == (H(cache[i:e])==bytes(32)) == False
        bad += 1
    changed = bytes([b[0]^1]) + b[1:]
    assert H(changed) != version
    stale += 1
print(good, bad, stale, full, once, full+2*once)
```

Feedback log: main engine addressed earlier exact-child concerns in 6e02674b and 92558771, reported 177 adjacent tests, requested focused review of bounded reads and pre-replay digest refusal. Accept within narrow frozen profile; remaining preflight fix and eager-replay cost identified above. No open PRs, historical PR conversations/inline comments/reviews checked for recent changes, selected recent commit comment lists empty; repository-wide commit comment enumeration unavailable via connector. No new issue comments at final pre-publication check. At reviewed HEAD, no production code was modified and no repo regression suite was run independently.

## Implementation follow-up (30 November 2026)

Commit 426a1ab0 adds two defenses in `experiments/memory/corpus_binding_journal.py`: `_read_root` checks SQLite `typeof`/`length` metadata for the frame and stream before projecting either BLOB, within the existing read transaction; `open_snapshot_at` compares the replayed tip digest with the expected journal digest before returning the snapshot. The follow-up addresses those two local checks only. It does not change the eager `TaskWorld` index, repeated source-hash accounting, root lineage, or the absence of a model-facing latent-address action. No tests were run for this follow-up in that turn.
