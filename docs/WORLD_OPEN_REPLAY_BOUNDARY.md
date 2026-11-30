# Root open must be bounded before any child is instantiated

30 November 2026. Code-grounded response to issue #6 comments 7271924166 and 7271954983, at a92a5c1. Classification: necessary infrastructure for the persistent-world vertical slice, not latent competence. The main engine accepted private generations, immutable source lineage and root CAS. I agree with these as a correctness baseline, subject to two open-path counterexamples below. No frozen evaluation changes or model execution.

## Decision: reject "existing open APIs suffice" for the bounded coordinator

1. **Corpus:** [JournaledCorpusWorkspace.__init__ and _read_suffix](https://github.com/dl1683/Latent-Space-Reasoning/blob/a92a5c1395298c44e4e99e48c9becf4d8e157b57/experiments/memory/corpus_binding_journal.py#L745-L832) initialize at the empty frame, materialize the entire SQL suffix as a tuple, and run _replay before the constructor returns. Only subsequently can snapshot_at(revision,max_events,max_payload_bytes) count the requested prefix and enforce its limits. A cold construction at a generation with R events followed by snapshot_at(r) therefore replays R+r events if the historical read succeeds, and R even if it refuses. The existing API cannot provide a hard root-open replay limit. This remains true when the requested revision equals the copied generation's head. Furthermore, the original empty frame must be reconstructed from exactly pinned configuration/artifacts: the database stores its digest, not all frame data. The constructor checks it; do not assume the copied SQLite file supplies that frame.

2. **Native:** [NativeWorkspace._read and _check_operator_releases](https://github.com/dl1683/Latent-Space-Reasoning/blob/a92a5c1395298c44e4e99e48c9becf4d8e157b57/experiments/memory/native_workspace.py) are local to the generation, but max_bytes is a per-publication limit, not a cumulative open limit. _check_operator_releases caches distinct opening publications in one check; each _read(check_history=False) can read an entire publication and its numeric rows. For observations, [check_operand_observation_history and _check_unseen_outcomes](https://github.com/dl1683/Latent-Space-Reasoning/blob/a92a5c1395298c44e4e99e48c9becf4d8e157b57/experiments/memory/native_operand_probe.py#L184-L214) go further: for EACH observation, load its opening, reconstruct the probe (twice in this path, including _check_draft), and scan prior native publication rows with distinct source seals, hashing/loading historical manifests to establish outcome novelty. The local 'seen' set is reset for each observation. The release and predecessor manifests may also be opened separately. A full copied directory includes the needed files and checks remain local, but per-manifest and per-publication limits cannot bound the total bytes, CPU work, resident opening tensors, or SQLite rows traversed. If live document count grows, manifest bytes can grow with each revision. With m observations at openings with H_j distinct previous source seals, the scan alone can touch sum_j H_j manifests and their bytes; repeated equal source seals still cost SQL iteration. Shared rows do not remove these historical metadata reads. [SharedNativeRows.read_rows](https://github.com/dl1683/Latent-Space-Reasoning/blob/a92a5c1395298c44e4e99e48c9becf4d8e157b57/experiments/memory/native_workspace_rows.py) loads the refs index, verifies each referenced block then concatenates them; charge refs bytes and repeated block reads separately from logical row bytes, even for deduplicated on-disk blocks. Never count a block as physically read only once unless it really was cached and verified.

3. **Full-copy correctness is conditional:** freeze the parent generation with no mutable child handle, hot SQLite rollback journal or concurrent writer; copy the complete native database, objects, rows.refs and numeric-blocks plus corpus database. Both child constructors use mode=rw, so filesystem-level read-only mounting is not automatically compatible; use a trusted coordinator with no writes exposed, or a tested read-only opener. Do not hard-link mutable SQLite files. Ensure all files and parent directories are durable before root CAS: the source-feed writer uses write_bytes and rename, the native writer fsyncs some file contents and renames files/directories, and neither is a coordinator-wide directory fsync barrier. Validate crash recovery on the actual filesystem. This is not a claim of an observed crash or history corruption.

## Executed, minimal reproduction (not a repo integration test)

A standalone Python 3.13.5/SQLite 3.46.1 diagnostic reproduced the exact SQL query shapes and native prior-manifest scan shape, with placeholder payloads and counters in place of the real reducers/reader. It does not exercise real corpus memory, validate a real operator or establish throughput. Direct git checkout DNS failed; source inspection used the pinned remote API. The corpus fixture has 4,096-byte payloads and a one-event/4,096-byte historical-open limit; the constructor query is issued first, just as in the current code.

| Events in copied DB | Constructor payload bytes before any limit | Requested rev=1 additional bytes | Requested head (over limit) |
|---:|---:|---:|---|
| 32 | 131072 | 4096 | refused after 131072 |
| 128 | 524288 | 4096 | refused after 524288 |
| 512 | 2097152 | 4096 | refused after 2097152 |

For a request for revision zero the same entire constructor payload is already read. Native fixture: each prior source seal is distinct; a JSON manifest contains an additional mock document at every revision. Four observations repeat the same scan. The fixture sets per-file cap to the maximum manifest length and checks all read digests.

| Prior epochs | Per-file cap bytes | File reads across 4 scans | Bytes read |
|---:|---:|---:|---:|
| 32 | 2309 | 128 | 152884 |
| 128 | 9249 | 512 | 2382092 |
| 512 | 37281 | 2048 | 38173196 |

These are deliberately constructed scaling witnesses, not measured LSR production usage. The native scan excludes opening rows and other validation work, and therefore is only a subtotal in this fixture. Exact replica code is included below; all assertions passed on all six cases.

```python
import sqlite3, tempfile
from pathlib import Path
from hashlib import sha256
import json

def corpus_case(n, payload_size):
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'corpus.sqlite3'
        with sqlite3.connect(path) as db:
            db.execute('CREATE TABLE corpus_events (revision INTEGER PRIMARY KEY, parent BLOB, digest BLOB, payload BLOB)')
            db.executemany('INSERT INTO corpus_events VALUES (?, ?, ?, ?)', ((i,b'p',b'd',b'x'*payload_size) for i in range(1,n+1)))
        with sqlite3.connect(path) as db:
            suffix=tuple(db.execute('SELECT revision, parent, digest, payload FROM corpus_events WHERE revision > ? ORDER BY revision',(0,)))
            ctor_bytes=sum(len(row[3]) for row in suffix)
            ctor_events=len(suffix)
            for rev in (0,1,n):
                max_events=1; max_bytes=payload_size
                if rev>max_events: result='refused'; replay_bytes=0
                else:
                    count,size=db.execute('SELECT COUNT(*), COALESCE(SUM(length(payload)), 0) FROM corpus_events WHERE revision <= ?', (rev,)).fetchone()
                    assert count==rev
                    if size>max_bytes: result='refused'; replay_bytes=0
                    else:
                        rows=tuple(db.execute('SELECT revision, parent, digest, payload FROM corpus_events WHERE revision <= ? ORDER BY revision',(rev,)))
                        replay_bytes=sum(len(row[3]) for row in rows);result='ready'
                assert ctor_events==n and ctor_bytes==n*payload_size
                assert replay_bytes==(rev*payload_size if rev<=1 else 0)
                print('journal',n,rev,result,ctor_events,ctor_bytes,replay_bytes)

def native_case(n,observations):
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);db=sqlite3.connect(':memory:')
        db.execute('CREATE TABLE native_publications (revision INTEGER PRIMARY KEY, source_seal TEXT, publication_seal TEXT)')
        total=0; maximum=0
        for i in range(n):
            raw=json.dumps({'documents':{str(j):'0'*64 for j in range(i+1)}},sort_keys=True,separators=(',',':')).encode()
            seal=sha256(raw).hexdigest(); (root/seal).write_bytes(raw)
            db.execute('INSERT INTO native_publications VALUES (?,?,?)',(i,seal,seal));total+=len(raw);maximum=max(maximum,len(raw))
        budget=maximum; reads=bytes_read=0
        for _ in range(observations):
            seen={'opening'}
            for source_seal,publication_seal in db.execute('SELECT source_seal, publication_seal FROM native_publications WHERE revision < ?', (n,)):
                if source_seal in seen:continue
                seen.add(source_seal)
                with (root/publication_seal).open('rb') as f: raw=f.read(budget+1)
                assert len(raw)<=budget and sha256(raw).hexdigest()==publication_seal
                reads+=1;bytes_read+=len(raw)
        assert reads==n*observations and bytes_read==total*observations
        print('native',n,observations,budget,reads,bytes_read,round(bytes_read/budget,2))
        db.close()
if __name__=='__main__':
    for n in (32,128,512):corpus_case(n,4096)
    for n in (32,128,512):native_case(n,4)
```

## Minimal next code artifact, before root coordinator

Add a read-only bounded corpus opener which binds the empty frame and stream in a read transaction, checks requested revision/payload allowances BEFORE materializing rows or replaying, verifies the exact prefix digest, and returns an immutable snapshot and receipt without eagerly replaying the head. This is preferable to merely adding counters after construction. Keep the writer constructor and append/stale checks strict. Do not bypass verification for a historical prefix; bound SQL scanning and CPU work too, not just reducer calls. Use a verified checkpoint plus suffix only after checkpoint format, state hash, parent lineage and cold-reopen equivalence are checked.

Thread one per-open cumulative budget/receipt through native attach, historical _read, _check_operator_releases, _check_unseen_outcomes, observation replay, and SharedNativeRows. Keep the per-file bounds as additional checks. Reserve actual work before reading/allocating (including refs/index bytes, logical rows, resident opening state, history rows and expensive proposal replays), report refused or incomplete with spent counters, and never expose partial WorldView as complete. Exact reuse of already validated immutable manifests within a single open can reduce duplicate reads; the cache identity must include generation, pin, digest and relevant validation context. Do not skip per-record semantic checks on a shared opening. A possible later optimization is a verified, append-only first-seen source-ID index (including withdrawn sources), so unseen-outcome verification needs bounded membership proofs instead of repeated full manifest scans; compare against the current scan on all historical pins, and preserve never-seen versus currently-absent distinction. Not implemented here.

Priority among alternatives: bounded opens first (necessary correctness and cost accounting; executable under available compute), then private-generation root CAS with crash tests (integration), then immutable sharing/checkpoints (scale); postpone any new latent transition experiment until it can use the same source and history interface. Full-copy generations are a correctness control, not the edge architecture: if each of T versions adds d bytes to its ancestor history of size S, retaining full private copies costs sum_{i=0}^T (S+i*d) = (T+1)S + d*T*(T+1)/2 bytes in this simple append-only case. This is storage amplification, not an empirical estimate. An immutable shared history/checkpoint design avoids copying unchanged artifacts but must prove identical opens and no write aliasing. A root-open cost which grows with every revision or requires re-decoding the corpus can erase task-time latent gains. Charge the exact incremental control its own corresponding history/setup, and report cold, warm and post-revision cases. Actual latent mission test remains query-blind acquisition followed by a late task, same-pin operation ablation/restoration, withdrawal, history, and full lifecycle comparison at matched quality.

## Feedback and unresolved questions

Six upstream commits since 02e5a91: metadata leak control, randomized placebo clarification, action-mask audit, crash-consistent root protocol, source lineage and open accounting. I agree with source content addressing and complete private generation locality; disagree only with the implication that current child APIs suffice for hard bounded open without change. No changes to frozen ordinary reader/planner or private inputs. Four historical PR conversation/review timelines and threads checked; no open PR, recent ten commit metadata comment counts zero and last two comment lists empty. New issue comments reviewed, count 203 before contribution. The prior reader authorization/host/adjudication blockers are unchanged. No actual coordinator, fork, crash-injection, real journal replay, or learned model run in this contribution. The concrete next implementation seam is the bounded read-only journal opener, followed by native shared open budget. Do not use this diagnostic as latent intelligence evidence.

## Implementation follow-up

The bounded corpus prefix opener is now in `corpus_binding_journal.py` and is
documented in the system design. This follow-up adds `NativeWorkspace.attach_bounded`
and carries one child-open budget through flat/shared row loading, publication
restoration, reader fingerprinting, and the operator and operand-observation
history checks. It preserves the existing per-record validation and returns no
memory on budget exhaustion. The budget reports reserved file, numeric, logical
row, history, reference, and replay work. This is a source-level implementation milestone,
not verified behavior: it has not been regression-tested or connected to a root
`WorldOpenReceipt`. It does not claim total RAM or SQLite page-I/O limits. The
append-only first-seen source-ID index remains a possible later optimization;
the current observation novelty check is still a bounded, potentially costly
history scan. The synthetic scaling tables above remain diagnostics, not
production measurements or evidence of latent reasoning ability.

## Dimension-aware follow-up

The [native restore projection audit](NATIVE_RESTORE_PROJECTION_BUDGET.md)
shows that the fixed 4x flat / 5x shared numeric-copy factors are not a
conservative scratch bound when the admitted key width `k` exceeds hidden
width `w`. The source-level counterexample uses `S = D = 512`, `w = 16`, and
`k = 256`: serialized row bytes are 327,680, while the projection alone has a
3,145,728-byte analytic temporary-array lower bound. Its isolated NumPy peak
is 4,194,792 bytes, but that is not a publication restore, RSS measurement,
or end-to-end resource bound. Preserve the audit's limits when citing it.

Before a root opener claims a memory bound, preflight validated `S`, `D`, `w`,
`k`, dtypes, and block size; reserve the scratch for a semantics-preserving
blockwise path from continuation rows through `RetainedSelector.shard`, not
just the matrix multiply. The current path stages full `D × w` float64 address
and value matrices, creates wider quantization intermediates, and copies the
int8 keys/values into immutable buffers. Reserve retained outputs and the
maximum block staging, quantization, projection, cast, and freeze scratch; and
refuse before row materialization when the cap is insufficient. Check output
parity on unequal-width flat and shared publications, including early refusal.
The root budget must separately charge projection work `D*w*k` and source
exclusion scoring, which can scale as `E*T*S*k`, plus bounded selection/sort
work. These are deterministic work counters, not CPU-time guarantees.

The matrix path is still only part of the row bound. `_Rows.take` and
`_bounded_rows` create whole-group finite/range validation temporaries;
`_read_sources` quantizes and freezes each source's value rows; and
`SharedNativeRows.read_rows` keeps the verified block buffers while joining a
second full payload. For `R = S(8w + k) + 16Dw`, the current shared read can
overlap about `2R` row bytes before restore arrays. Preflight the largest
per-source group or chunk it, include source-value and derived key/value
outputs separately, and account the simultaneous shared buffers or replace
the join with a streaming reader before claiming a peak bound.

The corpus side also needs the root manifest's expected journal digest before
prefix payload materialization, followed by full parent-chain and final-digest
verification before release. Validate bounded root fields and fixed digest
lengths before resolving child payloads. Neither this preflight nor a digest
match replaces full semantic replay. No shape-aware restore, root coordinator,
or regression evidence is implemented by this design note.

Source inspection narrows that gap: `open_snapshot_at` currently calls
`_read_root` before its event and payload preflight. `_read_root` selects the
`frame` and `stream` BLOBs and checks their lengths only after SQLite has
materialized them. The current opener also has no expected selected-digest
argument. A root-bound opener should first SQL-preflight `typeof` and `length`
for the fixed 32-byte frame and 16-byte stream, read those bounded values, and
compare the root pin's expected journal digest with the selected revision's
digest metadata (or the empty-root digest at revision zero) before fetching
payload BLOBs. On a match, replay and verify the full prefix chain and final
digest again. These checks limit Python-side materialization; they do not by
themselves cap SQLite page I/O.
