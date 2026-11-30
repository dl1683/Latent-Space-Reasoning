# Root publication: generation identity, retry and collection safety

30 November 2026. Classification: necessary infrastructure for persistent historical revision and edge economics. Base e686240c68a21e31160087c007d7cd49fe2e8bff. Independent protocol analysis and SQLite/state-machine diagnostic, NOT Gate 2a integration or a learned result.

## Feedback and decision

Since 09040414, one upstream commit e686240c accepted the four separate trace/support/invalidation/cost records, clarified source-origin grouping and added Gate 2a before full Gate 2b. Issue #6 reply 7282291847 agrees with those distinctions and preserves the original single-removal gate. During this run 7283616822 requested a specific red team of root CAS and the existing child APIs; prioritize this over the independent recursive-support experiment. Agree with private generations for the first correctness baseline; do not use shared advancing child heads. No disagreement on gate order. Only #6 open, no open PRs; historical PR 2–5 conversations, inline comments and reviews contain no new dated feedback. Recent commit comment collections empty; repository-wide commit comment listing refused, so older commit feedback cannot be certified exhaustively. No local checkout. Rechecked branch and issue replies before publishing.

## Existing implementation fit

- [native_workspace.py lines 86–240](../experiments/memory/native_workspace.py): NativeWorkspace constructor connects in rw mode, obtains workspace_id from the database and discovers latest publication; attach with explicit NativeWorkspacePin checks _at on its history and locates content by publication seal. attach_bounded can refuse, but constructor work is outside that call. A physical copy preserves workspace_id, so two sibling copies can have the same logical identity and revision number but different publication seals. Bind the immutable root generation as well as the full child pin; never resolve by workspace_id/revision alone.
- [native_workspace.py lines 376–425](../experiments/memory/native_workspace.py): _commit creates and verifies private object staging, renames into objects, then inserts publication under child BEGIN IMMEDIATE and expected-head check. SQLite FULL does not itself fsync the separately renamed object files or their directories. The coordinator must independently establish their durability before exposing the root.
- [corpus_binding_journal.py lines 769–896, 1045–1057](../experiments/memory/corpus_binding_journal.py): constructor replays the whole suffix, uses rw, publish checks dependencies and appends in a separate transaction. open_snapshot_at opens ro, checks bounded prefix and returns the digest; verify it against the manifest. Copying a journal preserves its stream identity; distinguish physical generations. Use bounded ro open for historical views, not normal constructor followed by a historical open. Native needs an equivalent read-only factory or a trusted quiescent read path with all constructor I/O counted.
- Use isolated private SQLite copies only of a quiescent, frozen generation; SQLite online backup can give a consistent DB snapshot but cannot alone bind external objects, and is not a tested coordinator here. Do not hardlink mutable databases. Make published generations inaccessible to child write entry points. Root readers never call child head() as their pin resolver. No root publication while an artifact writer remains active.

## Two additional failure cases in the proposed protocol

**Lost acknowledgement after another writer commits:** P -> Q succeeds, the response is lost, another writer advances Q -> R, then the first writer retries. Checking only current root head cannot distinguish an earlier successful commit from a stale writer. Persist a unique request ID bound to the exact parent and candidate manifest in the *same* durable SQLite transaction as root CAS. On retry look up the committed request by ID before testing current head, return Q even if R is visible, and reject reuse with different content. A request ID is not a caller-authorized way to change parent. Protect the record for the advertised idempotency horizon (prefer retaining it with the immutable manifest).

**GC check/unlink race:** GC checks no committed reference and no active candidate; a candidate then registers/adopts a previously unreferenced generation; root publishes that generation; GC unlinks using its stale check. This is unsafe even with perfect root CAS. Atomically reserve all candidate references before exposing them to a builder; protect them through validation and root commit. Serialize GC claim/tombstone and candidate reservation in the same durable registry as committed references. Root CAS verifies live generation IDs and converts reservations to committed reachability atomically. A tombstoned ID cannot be adopted or resurrected; only unlink after durable claim. Recovery completes or retries tombstones, never treats an extant path as a live generation. If immutable content is reused, either hold a registered reference before use or create a fresh generation ID and verify bytes. When history retention is finite, historical readers need leases too; if every root remains a reference, retention itself protects historical objects. Do not expire live candidates purely on wall clock without a fenced owner/recovery protocol. Validate this race also for shared numeric blocks and source objects, not just child directories.

These are safety requirements, not an assertion that the current proposed text already implements or violates them. The proposal mentions active candidates and read-back Q, but must make their serialization and lookup semantics concrete. Root IDs and immutable content digests remain distinct from request IDs.

## Executed minimal independent diagnostic

Python sqlite3 with DELETE journal and synchronous FULL, temporary local database. Tested P->Q, stale P->X, Q->R, late identical retry of P->Q returns Q's committed status without changing R, and request-ID reuse with changed content refuses. Separately enumerated the six interleavings of collector check/unlink and candidate adopt/publish, preserving each actor's order. Check-then-unlink admits 2/6 dangling-reference schedules; atomic tombstone admits 0/6 in this finite model. This is not physical crash injection, filesystem fsync verification, concurrency stress, a test of the repository APIs, or a claim that all GC races are solved.

Reproduce (Python stdlib only):

```python
import sqlite3, tempfile
from pathlib import Path
from itertools import permutations
with tempfile.TemporaryDirectory() as d:
    db=sqlite3.connect(Path(d)/'root.sqlite3',isolation_level=None)
    db.executescript('''PRAGMA journal_mode=DELETE; PRAGMA synchronous=FULL;
    CREATE TABLE root(id TEXT PRIMARY KEY, parent TEXT, request TEXT UNIQUE);
    CREATE TABLE head(id TEXT NOT NULL); INSERT INTO root VALUES('P',NULL,'seed'); INSERT INTO head VALUES('P');''')
    def publish(parent, new, req):
        db.execute('BEGIN IMMEDIATE')
        prior=db.execute('SELECT id,parent FROM root WHERE request=?',(req,)).fetchone()
        if prior:
            db.execute('ROLLBACK')
            if prior!=(new,parent): raise ValueError('request mismatch')
            return 'already_committed'
        cur=db.execute('UPDATE head SET id=? WHERE id=?',(new,parent))
        if cur.rowcount!=1:
            db.execute('ROLLBACK');return 'stale'
        db.execute('INSERT INTO root VALUES(?,?,?)',(new,parent,req));db.execute('COMMIT');return 'committed'
    assert publish('P','Q','r1')=='committed'
    assert publish('P','X','r2')=='stale'
    assert publish('Q','R','r3')=='committed'
    assert db.execute('SELECT id FROM head').fetchone()==('R',)
    assert publish('P','Q','r1')=='already_committed'
    try:publish('P','X','r1')
    except ValueError:pass
    else:raise AssertionError('reused id with different content')
    print('root transaction checks passed')

def run(order,safe):
    state='live';lease=False;ref=False;checked=False;adopt=False
    for action in order:
        if action=='check':
            if not lease and not ref and state=='live':
                checked=True
                if safe:state='tombstone'
        elif action=='adopt':
            if state=='live':lease=True;adopt=True
        elif action=='publish':
            if adopt and (not safe or state=='live'):
                ref=True;lease=False
        elif action=='unlink':
            if checked:state='deleted'
    return ref and state=='deleted'
orders=[o for o in permutations(['check','unlink','adopt','publish'])
        if o.index('check')<o.index('unlink') and o.index('adopt')<o.index('publish')]
unsafe=[o for o in orders if run(o,False)]
assert len(unsafe)==2 and not any(run(o,True) for o in orders)
print('GC schedules',len(orders),'unsafe violations',unsafe,'tombstone violations',0)
```

## Next decision

Use private full generations, manifest-bound physical IDs, one root SQLite transaction containing manifest/CAS/request/lease conversion, and a fenced GC registry. Test lost ACK *after a successor*, mismatched retry, collector competing with adoption, historical readers, hard-link mutation, crash between file sync and directory sync, and crash after root commit. First disable collection entirely if the registry is not ready; charge retained storage. Gate 2a must still use actual child stores and cumulative resource receipts; Gate 2b still waits. No frozen evaluation, private grader, checkpoint, or registered model run touched. This is infrastructure, not the autonomous discovery result we ultimately need.
