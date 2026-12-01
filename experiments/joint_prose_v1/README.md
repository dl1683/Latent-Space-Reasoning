# Joint prose memory V1 — cross-document terminology audit

Runnable CPU implementation of a jointly fitted, writable document representation and nonlinear latent computation. It encodes the complete module-level docstrings of 24 independently authored CPython standard-library modules into one 24-dimensional coordinate system. The input is normalized word and contiguous two-word presence, not extracted dependency graphs. A three-term audit finds documents mentioning the third term that share qualifying terminology with a **different** document mentioning both first terms. This is a precisely defined lexical evidence-discovery operation, not semantic entailment or general-purpose natural-language QA.

## Run

Python 3.11+ and NumPy. The recorded experiment used CPython 3.13.5 and NumPy 2.3.5. Capture reads the complete selected module docstrings from the installed standard library, with source-file SHA-256 digests. Capture from a different CPython build may change the corpus and results. The exact captured document snapshot and its CPython license are included. The capture command is optional when using the pinned snapshot.

```sh
# Optional: capture a new corpus to a separate file.
# python prose_world.py capture new_corpus.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python prose_world.py demo corpus.json run
python prose_world.py query run/world.npz socket server connection
python prose_world.py witness corpus.json run/world.npz http.client socket server connection
python test_resident.py corpus.json run/world.npz
```

Use a fresh output directory for each run (artifacts are write-once). On the recorded corpus, the example returns `http.client: 13`, `ssl: 4`, `sqlite3: 6`. Counts are distinct (other document, qualifying shared word) pairs, not claims of entailment or relevance. `witness` opens the pinned source snapshot separately, after the answer, and returns source-document/word pairs for auditing a target. It does not fill the answer.

The resident JSONL interface is `python prose_world.py serve run/world.npz`. Send `{"terms":["socket","server","connection"],"pin":"<corpus_sha256>"}`. The process returns one answer per line, rejects unknown terms and wrong pins, and uses only the admitted numerical world. A host harness supplies normalized word or bigram inputs. No Irys production deployment is implied.

## Mechanism

The full corpus yields a binary document-feature matrix B (all normalized unigrams and adjacent bigrams). Train a shared tanh encoder and linear reconstruction head in full-corpus batches with Adam; there is no per-chunk fit, pretrained model, or QA-label training. Retain a numerical anchor. The maintenance pass resumes training without reopening prose, then calibrates the linear head by least squares. With hidden document activations Z=QR, the orthonormal coordinate basis Q and term vectors V describe B approximately as Q V^T. The world retains V, Q, a latent transition matrix K, and a tensor T_ijk=sum_d Q_di Q_dj Q_dk. T implements document-wise multiplication in the latent basis. K propagates across distinct documents through shared unigrams of length >=5 occurring in 2–4 documents, with the diagonal removed. Query computation: meet(a,b), apply K, meet(c), and decode to document counts once. No intermediate text or document-coordinate readout. The nonlinear meet is a specified numerical operation, not a learned semantic law.

For a query, the exact count at target j is a sum over source i!=j and bridge t of B_ia B_ib B_it B_jt B_jc. If the reconstructed incidence error is bounded by epsilon, an exact-real-arithmetic telescoping product bound is (n-1)m*((1+epsilon)^5-1), where m is the number of qualifying bridge terms. The implementation uses a conservative admission margin and checks orthogonality and readout integrality. This is not formal floating-point or storage-integrity qualification. Inadequately reconstructed versions are rejected by the normal API. No source replay for queries; the numerical anchor stores lexical incidence and training parameters. Versioned full rebuild is supported, not incremental semantic repair.

## Verified results

Recorded corpus SHA-256 `1b51737f04269871414b1ad0ad8d9459716bea9a50e9bde0782a22e6c429d1ba`. 24 complete docstrings, 7,625 features (1,838 words), 291 qualifying bridge terms. A deterministic 256-query author-designed public development panel is generated after publication, balanced between nonempty and empty exact answers. The independent reasoning comparator computes ordinary document-set intersections from the same lexical contract. This is not an independently held semantic benchmark.

| Arm | Exact target sets | Exact counts |
|---|---:|---:|
| Initial neural reconstruction (20 steps) | 56/256 | 50/256 |
| Further query-blind training (180 steps) | 172/256 | 122/256 |
| Admitted calibrated latent world | 256/256 | 256/256 |
| Random full-rank encoder, same calibration | 256/256 | 256/256 |
| Cross-document propagation omitted (direct conjunction only) | 128/256 | 128/256 |
| Memory omitted | 128/256 | 128/256 |

All 265 positive target count witnesses match the exact comparator. A hypothetical `socketserver` source withdrawal changes 53 of 256 queries; the rebuilt world matches every revised answer and the historical world remains readable. For this intervention the original vocabulary and bridge policy are fixed. The isolated resident process matches all 256 answers with no source file and after its world-file copy is deleted after the first call; four invalid requests and an unadmitted state refuse. The numerical world is 407,961 bytes on this run; no compression or latency superiority claimed.

The random calibrated arm is decisive for interpretation: this corpus has full document rank 24, and exact calibration in a full-rank basis is sufficient. Neural training improves the uncalibrated candidates but is unnecessary for exact parity at this width. This is a real nonlinear latent computation path over prose-derived lexical features; it does not establish contextual language understanding, autonomous operation learning, or a neural advantage over exact text joins. Keep this as the runnable interface/control and prioritize a contextual encoder and a narrow semantic readout on ordinary documents. The frozen independent LSR reader protocol is unchanged.
