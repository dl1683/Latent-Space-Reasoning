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

## A position shortcut solves the entire path

The [factorized readout](embedding_binding_path.py) uses one snapshot at
a time and a known lead. It chooses two intermediate records among the
four remaining records, predicts which one applies to the lead, and
matches them one-to-one to the remaining two destinations. This is a
supervised diagnostic on the same eight templates. All readers know the
two-by-two structure. No comparison version enters inference.

| [64 cases](embedding_binding_path.csv) | Path with supplied pair | Pair found | Path with pair search | Both versions /32 with search |
|---|---:|---:|---:|---:|
| Native 8B | 32 | 7 | 4 | 2 |
| Native with word positions | 64 | 7 | 7 | 3 |
| Same, lexical pair search | 64 | 64 | 64 | 32 |
| Lexical with word positions | 64 | 64 | 64 | 32 |
| Lexical with one-slot shift | 0 | 64 | 0 | 0 |
| Lexical with counts alone | 0 | 64 | 0 | 0 |

Search takes the largest dot product among the six pairs in stable
opaque ID order. Native uses the unit 8B endpoints. Lexical uses binary
word presence, so its score counts shared words. The lexical-pair variant
changes only this search step relative to native with word positions.

For each fold use the seven training templates to learn a subject
direction and an ordinal direction separately with the signed mean
method above. Use the sum of the two intermediate rows for subject and
the difference for ordinal. This keeps the subject score invariant
to candidate order. Multiply the signs to pick a record. The downstream
match maximizes summed similarity of the two assigned links, equivalent
to testing the dot product of the two pair differences. Ties within
1e-12 on subject, ordinal or assignment do not earn a path hit.

The positional control replaces only the subject feature with a 32-slot
vector counting intermediate records whose word at each position also
occurs anywhere in the lead. Words are lowercased regex word runs in
these public synthetic records. The learned subject direction in **every
fold** has just two nonzero entries, positive at zero-based position 4
and negative at 6. The same name slots recur in all eight templates.
Aggregating the counts, or moving just the test overlap features one
slot later, produces 64 ties. The shift is a feature intervention,
not a new model run on rewritten text.

Reproduce with `list(embedding_binding_path.audit(capture))` on the
same checked arrays. The vocabulary is the union of snapshot words,
with no frequency weighting. Held-out words contribute no fitted
ordinal coefficient. The pair search and lexical features use corpus
text at index time. No verified read or answer metric is implied.

This fixture can test whether an implementation follows a changed
relation. Perfect performance here cannot establish a joint embedding
advantage. Vary the number and placement of words before and between
names, vary record overlap, and hold out different sentence structures
before using a replacement panel for model comparisons.
