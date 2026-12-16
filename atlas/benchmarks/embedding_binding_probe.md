# Can a joint 8B embedding tell which downstream record changed meaning?

The frozen [reference experiment](embedding_reference.py) changes two
ordinal tokens while leaving the names, positions and both downstream
records fixed. In one example the first and second teams exchange which
workshop they lead. Can a harness tell which room is now associated with
the team named in the first fact?

This exploratory analysis reuses Qwen3-VL-Embedding-8B NF4 causal
endpoints. Each of eight synthetic templates has two subjects, two values
and two assignments. The candidate pair is supplied. No question, raw
text or comparison snapshot enters the single-snapshot probe.

## What the probe reads

Take the first candidate vector minus the second, separately for the
direct pair and the two unchanged downstream records. Fit three separate
linear directions to decode these binary labels.

* Subject asks whether the initial fact names the first listed subject.
* Ordinal asks whether the left candidate is linked to the first listed
  subject. The direct record contains the ordinal explicitly.
* Binding asks whether that candidate is linked to the subject of the
  initial fact. Its signed label is the product of the other two signs.

For each held-out template, compute a signed mean difference per other
template over its eight conditions, normalize each mean and average
the seven unit directions. Predict by the sign of the dot product,
without estimating any offset from the held-out data. Margins at or
below 1e-12 do not count as correct. Both requires success before and
after the ordinal swap for the same template, subject and value.

| [Results](embedding_binding_probe.csv) | Single /64 | Both /32 | Edit direction /32 | Opposite movements /32 |
|---|---:|---:|---:|---:|
| Direct subject | 37 | 16 | — | — |
| Direct ordinal | 64 | 32 | 32 | 32 |
| Direct binding | 33 | 8 | 16 | 16 |
| Downstream subject | 32 | 14 | — | — |
| Downstream ordinal | 32 | 0 | 29 | 17 |
| Downstream binding | 33 | 1 | 19 | 8 |

The last two columns **require both snapshots**. Edit direction tests
whether the score difference between versions has the expected sign.
Opposite movements also requires the individual left and right projections
to move in their respective expected directions. The subject label stays
constant, so neither measure applies. Both columns were added after
inspecting single-snapshot results.

The downstream ordinal score usually moves in the expected direction
but never classifies both versions correctly. The left projection moves
correctly in 30/32 comparisons and the right in 19/32. In this design the
downstream ordinal label coincides with the global assignment switch
because the name listing and downstream order reverse together. A
context-wide response to the edit could therefore explain the signal.
The actual subject-to-destination binding survives both versions only
once. There is no basis here for routing a harness by that signal.

## Reproduction and limits

Run `list(embedding_binding_probe.audit(capture))` with the original
[capture](embedding_reference.py) fields rows, checks and digest
(the two DIGESTS in original order). The reader checks endpoint norms,
unchanged upstream vectors and the saved parity checks. The digests
identify token inputs, not the private vector contents. Only aggregate
per-template measurements are published. No new donor execution.

The CSV also includes the sign of the held-out mean contrast, mean
off-diagonal cosine of the eight normalized template directions, and
the count of all 256 template sign orientations matching or exceeding
the observed cosine. These are descriptive diagnostics on reused data.
The 32 comparisons are correlated. A fresh test should randomize name
order independently of downstream order and include unrelated records
after the same edit to measure global drift.
