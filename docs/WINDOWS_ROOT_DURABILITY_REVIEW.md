# Windows root durability: storage envelope and fault matrix

30 November 2026. Classification: necessary infrastructure, not latent intelligence. Response to issue #6 comment 7284465615; reviewed head e1d2ea4b1441598688f764e75ea81577d9e86161. Four upstream commits since 5df69c43, changing system design and recursive support notes. Feedback 7283818336 adopted request-ID and GC registry requirements; 7283947322 accepted grounded recursion and requested the public two-anchor check after root qualification. That check remains deferred. No frozen/learned evaluation or private input touched.

## Decision

Do not advertise power-loss-safe publication on the existing Windows Python/SQLite stack. A conservative **candidate** envelope is a dedicated, local, directly mounted NTFS volume, with a privileged, narrowly scoped volume-flush broker, trusted storage stack and physical power-cut qualification. No platform is qualified by this note. If the application must run unprivileged on arbitrary consumer Windows storage, prefer a new single-transaction chunk store or a separately qualified storage engine, not a silent downgrade of the durability claim.

Three competing mechanisms: (1) private generations at unique final paths + explicit qualified volume barriers (high immediate uncertainty reduction, high feasibility for a dedicated development volume, low novelty); (2) pre-provisioned SQLite chunk objects and manifest in one transactional database (high edge upside through content sharing, moderate implementation effort, low novelty; still must qualify SQLite/VFS/storage); (3) custom append-only arena with redundant commit records and recovery scanner (possible edge upside, high complexity and corruption risk, defer). Select (1) as correctness baseline and (2) as follow-on if full copies or volume-wide barriers defeat edge economics.

## API and source audit

* Microsoft [FlushFileBuffers](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-flushfilebuffers) describes file-buffer flushes and a privileged volume-handle form. It does not supply an explicit portable equivalent of POSIX parent-directory fsync for arbitrary non-admin Windows applications. Opening a directory with BACKUP_SEMANTICS does not establish a crash-persistence guarantee. Volume flush is a candidate barrier, not a proved namespace guarantee.
* [CreateFile](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilea) describes NTFS metadata flush for operations associated with write-through requests and warns that hardware may not honor hardware-cache write-through. Do not infer that opening one file write-through orders every later rename, ancestor-directory creation, or journal deletion. [File caching](https://learn.microsoft.com/en-us/windows/win32/fileio/file-caching) distinguishes file data and metadata.
* [MoveFileEx](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-movefileexa) explicitly describes the flush for copy-and-delete with WRITE_THROUGH. Avoid cross-volume copy, replace, and deferred moves. Root publication does not need a directory rename at all: reserve a unique generation ID, write directly to its final private path, close and seal; the root is the only visibility index. A same-volume rename if retained must occur before the namespace barrier and must not overwrite any retained object.
* **SQLite VFS caveat:** the generic [synchronous matrix](https://www.sqlite.org/pragma.html#pragma_synchronous) says EXTRA adds a directory sync after DELETE-mode journal unlink. The Win32 VFS source is a separate contract: the [observed SQLite 3.50.4 source](https://github.com/sqlite/sqlite/blob/version-3.50.4/src/os_win.c#L5346-L5358) marks `syncDir` unused in `winDelete`; a [later pinned source snapshot](https://github.com/sqlite/sqlite/blob/9b0f74e9615f1c79e43fa876b84f8a5952030e8a/src/os_win.c) has the same behavior. An [independent SQLite bug report, Nov 15](https://sqlite.org/bugs/info/18763d52406038b85e81d0137cb680bcda59bd6c4a8c9fc5334f605a230a8f0b?t=c) identifies the ignored `syncDir` argument and missing creation-path directory sync, corroborated by the [older Chromium vendored SQLite source](https://chromium.googlesource.com/chromium/src/+/d298cced6cc286e96b181b2dca0f9affd9c6468d/third_party/sqlite/src/src/os_win.c). The forum report is not a vendor guarantee; inspect the actual pinned runtime VFS before choosing journal settings. Merely reading back `synchronous=EXTRA` cannot demonstrate that a directory barrier ran.
* [SQLite atomic commit assumptions](https://www.sqlite.org/atomiccommit.html) include truthful flushes and storage behavior; [WAL format](https://www.sqlite.org/walformat.html) describes checkpoint and sidecar deletion lifecycle. WAL/FULL is a candidate for root durability, not a magic barrier for external files or first-time WAL creation. Do not use TxF as a portability shortcut.

Current code at reviewed head: native_workspace.py lines 149–154 opens rollback DELETE and sets FULL, and corpus_binding_journal.py lines 779–782/906–908 does the same; corpus bounded open lines 814–838. Existing child APIs can be used privately, not as the root authority. A child can lose its most recent commit before publication without harming P, provided it cannot mutate P and Q is not exposed; child state must be finalized, reopened and verified before root publication.

### Current shell runtime probe (not Gate 2a qualification)

On 30 November 2026, the checkout's default `python` resolved to CPython
3.13.14. Its standard-library `sqlite3` reported SQLite 3.50.4 and source ID
`2025-07-30 19:33:53 4d8adfb30e03f9cf27f800a2c1ba3c48fb4ca1b08b0f5ed59a4d5ecbf45e20a3`,
matching the [official 3.50.4 release record](https://www.sqlite.org/releaselog/3_50_4.html).
The observed `python.exe` SHA-256 was
`EF8F51028AC5329641985112F8EFB1C2D4C47C86B8011DDF7E6FAE21E2B4E5A1`; the
`_sqlite3.pyd` SHA-256 was
`FF76E7C20008FA59E8CD9C6BB8EC47F689A2CC2DC0C9B8AD9E19572B37B9D7DB`.
Reported compile options included `MUTEX_W32`, `DEFAULT_SYNCHRONOUS=2`,
`DEFAULT_WAL_SYNCHRONOUS=2`, and `DEFAULT_MMAP_SIZE=0`. The CPython
3.13.14 binding calls `sqlite3_open_v2` with a null VFS name, leaving VFS
selection to SQLite ([binding source](https://github.com/python/cpython/blob/v3.13.14/Modules/_sqlite/connection.c#L238-L245)).
`sqlite3_vfs_find` was not exported from this `_sqlite3.pyd`, so this probe did
not identify the selected VFS by runtime introspection. It queried only an
in-memory connection; it did not open a child or root database, and it does
not show the interpreter selected by a future runner or service. Pin the
actual coordinator binary, VFS, root pragmas, and child connection settings
when those components exist.

### Gate 2a runtime VFS identity requirement

Pinning a Python executable, SQLite source ID, and compile options is useful
provenance, but it does not identify the VFS attached to a particular live
database handle. [`sqlite3_vfs_find(NULL)`](https://www.sqlite.org/c3ref/vfs_find.html)
returns the process default, and registration can replace that default;
[`sqlite3_open_v2(..., NULL)`](https://www.sqlite.org/c3ref/open.html) uses
whatever default applies at open time. A separate probe DLL linked to another
SQLite copy would identify that copy, not a Python connection hidden inside
`_sqlite3.pyd`.

Gate 2a should require the component that owns each protected SQLite handle to
pin and hash the actual binary containing the SQLite build; record
`sqlite3_libversion()`, `sqlite3_sourceid()`, and compile options; open with
an explicit, allowlisted `zVfs` name; and reject URI filenames and `vfs=`
overrides. On the opened `main` database, call `SQLITE_FCNTL_VFS_POINTER` and
compare the returned live VFS object with the allowlisted object from the
same SQLite instance. SQLite documents this opcode as core-handled, returning
the top-level VFS pointer active for that file
([file-control API](https://www.sqlite.org/c3ref/file_control.html),
[VFS-pointer opcode](https://www.sqlite.org/c3ref/c_fcntl_begin_atomic_write.html)).
Forbid VFS shims in the initial envelope, or also query
`SQLITE_FCNTL_VFSNAME` and fail closed unless every layer is allowlisted. The
VFS-name opcode reports all shim and base names, but SQLite says it is only a
diagnostic and is not guaranteed to do anything; it cannot be the sole gate
([VFS-name opcode](https://www.sqlite.org/c3ref/c_fcntl_begin_atomic_write.html)).
The connection owner must keep the same pinned SQLite instance for opening
and inspecting the handle. The initial envelope should register no custom
VFSes or load extensions; if either is needed, its exact VFS stack must be
allowlisted and inspected. Apply the check to every root or child database
whose state can be named by a published `WorldPin`.

The simplest auditable candidate is a native SQLite owner/binding that opens
and retains the protected handles itself; the normal Python `sqlite3`
connection does not expose the raw handle or VFS controls through its public
API, and a sidecar probe cannot certify it. A rebuilt Python binding that
exposes equivalent checks against its own handles could also satisfy this
identity requirement. A version/source pin plus a claim that the default is
unchanged is insufficient without a live-handle check. Conversely, a matching
VFS pointer and build fingerprint establish identity only: they do not
qualify VFS behavior, namespace durability, storage caches, or power-loss
survival. Those still require the source audit and fault/crash qualification
below. This is a proposed gate contract, not an implemented coordinator.

## Candidate protocol, conditional on qualified barriers

1. Provision a dedicated volume with recorded actual NTFS and volume identity (not just drive-letter equality), Windows build, filesystem/driver/filter/storage-controller/firmware/cache policy, SQLite version/source ID/VFS/build flags and locking behavior. Reject UNC/network shares, cloud sync/virtual or removable storage, unsupported reparse/mount crossings, unknown cache behavior and unqualified environments. Same physical-volume policy for root and all artifacts in this first cut. Check paths/handles and ACLs; no mutable hard links, external writers or bypass readers. No auto-elevation. Prefer a broker restricted to the exact configured volume.
2. Under the existing registry reserve fresh IDs before creating any candidate files. Use exclusive creation and immutable content identities; if deduplicating, verify bytes/identity and existing reservation rules. Copy only quiescent parent generations. Run child updates entirely privately, close connections and write handles, disallow unresolved rollback journals and writers. Validate exact pins, content hashes, source lineage, complete file inventories and manifest. Flush file data and metadata using checked write handles (FlushFileBuffers after buffered writes are drained); never hash a still-writable candidate. Refuse on short writes, full disk, flush error, rename collision, sharing failure or a mismatched manifest.
3. Perform the qualified **pre-root** volume barrier after all new names, directories, child commits, sidecar cleanup and object finalization. This is required even when the root database is durable. Reopen exact finalized artifacts read-only and validate (not a durability proof by itself). If any required barrier or validation fails, do not execute root CAS.
4. Root: prefer WAL/FULL with pinned VFS and a provisioned, durable DB/WAL namespace; qualify creation, checkpoint, reset, crash recovery, last-connection cleanup and re-creation, not just steady-state commit. Consider persistent WAL via SQLITE_FCNTL_PERSIST_WAL if supported; standard Python sqlite3 does not expose that file-control directly, so native binding or another qualified approach is required. Do not copy only the main file of a live WAL DB or delete its sidecars manually. For rollback DELETE/EXTRA, require evidence of correct journal creation/deletion ordering in the actual VFS, not the PRAGMA value alone. PERSIST/FULL may reduce journal-unlink dependence but still needs creation/recovery and storage qualification. Root CAS, manifest, request ID and registry transitions remain one SQL transaction.
5. A successful SQL COMMIT is not by itself a sufficient application visibility point if relying on a later volume barrier. Serialize root readers, writers, retries, successors and GC through a single owner service (or an equivalent cross-process gate), and expose Q only after the qualified **post-root** barrier. If the barrier fails or the service dies before it returns, publication is indeterminate, not failed/rolled back: no acknowledged Q and no successor/collection until exclusive recovery reconciles the DB, exact artifact manifest and request record and re-establishes the barrier. Clients must not open the DB behind the coordinator. Where the root storage engine itself provides a qualified commit barrier, the extra visibility gate can be simplified, not assumed.
6. After any restart, run SQLite recovery through the configured engine; verify every root-visible manifest and its precise child identities/digests as required by the bounded open contract. For a committed Q missing an object, refuse and quarantine: never silently substitute P, invent a repair or return a mixed view. An acknowledged pin must remain resolvable after reboot; old-or-new is acceptable only for an unacknowledged operation and only if history and all acknowledged pins survive. Resolve durable request IDs before stale-parent checks. Treat recovery and integrity scan cost separately and cap/refuse rather than pretend completeness.
7. Initially disable GC. Later, durable retirement and tombstone registry commit **plus its visibility/durability barrier must precede unlink**, not just a successful SQL COMMIT. A lost tombstone after successful unlink can resurrect a reference or permit reuse of a deleted generation ID. Unlinks may be retried idempotently after crash; never recycle IDs. If a tombstoned file reappears, it remains unreachable. Charge retained bytes and all volume flush, copy, verification, checkpoint and recovery work to lifecycle economics.

## Executed independent abstract check

Not a filesystem experiment. Enumerate independent persistence outcomes of a two-bit model (prior P is durable; Q has an atomic root record; bytes already flushed but the new namespace may not persist). A missing name with durable Q violates closure. Before acknowledgement, Q may or may not persist if both cases resolve to complete pins. After acknowledgement, Q must persist. If Q is observed before durability, the observer may retain an unrecoverable pin. For GC, model the retirement of a historically referenced generation and its tombstone as the same root transaction; a durable unlink with the transaction lost violates historical closure.

Reproduce using JS (no dependencies):

~~~js
const b = [false,true];
let ext=[], pre=[], ack=[], gc=[], obs=[];
for (const n of b) for (const q of b) {
  ext.push(q && !n);
  if (n) pre.push(q && !n);
  ack.push(!q || !n);
}
for (const t of b) for (const gone of b) gc.push(!t && gone);
for (const q of b) for (const seen of b) obs.push(seen && !q);
const count = a => a.filter(Boolean).length;
console.log(count(ext),count(pre),count(ack),count(gc),count(obs));
if (count(ext)!==1 || count(pre)!==0 || count(ack)!==3 ||
    count(gc)!==1 || count(obs)!==1) throw Error("counterexample mismatch");
~~~

Executed equivalent enumeration: no pre-barrier 1/4 invalid recovered worlds; assuming namespace barrier 0/2; premature acknowledgement 3/4 invalid outcomes (one allowed if both persisted); GC 1/4 invalid; early observer 1/4 invalid. Restricting GC to tombstone-durable-before-unlink removes the invalid outcome (0/3); restricting visibility to durable root before observer removes it (0/3). These are logical possibilities, not probabilities or measured crash frequencies. Assumptions include atomic root recovery; a broken VFS can violate that premise, hence the qualification below.

## Prospective fault matrix

Use disposable, public, independently authored data; do not access held input. Record exact manifest hashes, request IDs, pre/post barriers, root/child VFS calls, fault index, acknowledged pins, reader observations and recovery outcome on an independent controller. Test on a dedicated test volume/machine only, not production. Use unique source and child revisions so mixed state is detectable; keep P and at least one older pin, then Q and R, and compare every retained historical view to exact fixtures.

| Fault family | Required cuts and controls |
|---|---|
| Candidate construction | Before/after file creation, partial write, child COMMIT, file flush, close, internal object rename, new parent directory, namespace barrier; injected disk-full, I/O error, sharing violation, wrong volume, reparse path, flush refusal. P remains visible. |
| Root transaction | WAL creation/first sync, append/frame sync, COMMIT return, checkpoint/reset, last-close and re-open; or rollback journal creation/sync, DB-page write/sync, journal deletion; before/after post-root barrier, before/after ACK. Include torn writes and reordered/unflushed writes in a fault VFS; ensure prior acknowledged P cannot disappear. |
| Observability and retry | Pause after SQL COMMIT and before post-barrier; concurrent reader/successor/GC cannot see Q. Lost ACK followed by R; same request ID returns Q, mismatched ID rejected. On barrier failure test quarantine and exclusive recovery; no silent rollback. |
| GC | Disable until registry and storage qualified; then cuts before/after retirement+tombstone COMMIT, post-barrier, unlink and unlink retry; concurrent reservation/lease, history retention, recreation of tombstoned path. No durable live reference to deleted generation. |
| Recovery and cost | Every cut opens exact old/new root and historical pins within declared receipt bounds or refuses explicitly; any unavailable acknowledged pin fails durability gate, even if refusal is safe. Measure startup, recovery scan, physical bytes, copy amplification, volume-barrier latency and p95/P99 publication/open time. |

Evidence tiers: application-process termination; guest/OS hard reset with independently verified cache behavior; actual power interruption on target storage (including cold boot; no orderly shutdown); fault VFS for targeted write/flush/namespace ordering faults. None substitutes for the others. A VM hard reset may leave host caches intact. Repeat randomized cuts as well as deterministic boundary cases; publish counts and failures, not just successes. Do not claim universal guarantees from finite tests. Unknown/changed platform fingerprint, privilege denial, failed flush, unsupported VFS lifecycle or any observed acknowledged-pin loss means power-loss-safe publication must refuse; application-crash-only mode, if explicitly labeled and permitted, is separate and GC remains disabled.

## Mission connection / next decision

Root integrity lets latent workers revise one corpus world without losing provenance or replaying a lost generation, but this is infrastructure. No registered adapter, actual Windows crash, physical volume flush, learned experiment or cost advantage was demonstrated. The next step is a public coordinator test with an exact root VFS contract and visible/read barrier, then the already accepted two-anchor Gate 2b check. In parallel investigate chunk-deduplicated transactional storage if the measured full-copy/volume-flush cost makes the baseline untenable. The scientific destination remains learned revision-sensitive operations, not storage.

Repository access was through branch/commit and file APIs (no local checkout). Inspected issue #6 all 252 returned comments with latest replies, branch comparison, current design/architecture/status/failure notes, and PR #2–5 discussion tails and review lists/threads (no review threads or submissions returned; no new live feedback there). No commit-comment listing action was available; cannot assert that surface was checked. Latest head and issue comments rechecked before publishing.
