# NASA relation fixture provenance and frozen contract

This development fixture contains **286 prose words, five complete paragraphs from four public NASA documents, and 16 frozen structured-query tasks**. Thirteen tasks have nonempty answers and require a crew/role fact from one selected document and a spacecraft fact from a different document. Two existing-seed direction controls and one absent-seed control are scored separately.

## Source selection

| Source | Selected complete prose | Purpose |
| --- | --- | --- |
| [NASA Names Astronauts to Next Moon Mission, First Crew Under Artemis](https://www.nasa.gov/news-release/nasa-names-astronauts-to-next-moon-mission-first-crew-under-artemis/) (April 3, 2023) | Introduction beginning “NASA and the Canadian Space Agency (CSA) announced” and assignment paragraph beginning “The crew assignments are as follows”. The intervening ceremonial quotation is excluded. | Artemis II crew and explicit roles; 102 words. |
| [NASA, Canadian Space Agency to Assign Artemis II Moon Astronauts](https://www.nasa.gov/news-release/nasa-canadian-space-agency-to-assign-artemis-ii-moon-astronauts/) (March 10, 2023) | Complete first mission-description paragraph beginning “Artemis II is the first crewed mission aboard”. | Artemis II spacecraft; 62 words. |
| [Apollo 11 Official Crew Portrait](https://www.nasa.gov/image-article/apollo-11-official-crew-portrait/) (August 1, 2013) | Complete article-body paragraph beginning “Official crew photo of the Apollo 11 Prime Crew.” Excludes duplicate image caption and credit. | Apollo 11 crew and explicit roles; 32 words. |
| [Apollo 11 Mission Overview](https://www.nasa.gov/missions/apollo/apollo-11-mission-overview/) | Complete flight-description paragraph beginning “Two hours, 44 minutes and one-and-a-half revolutions after launch”. | Apollo 11 named spacecraft modules; 90 words. |

Retrieved December 1, 2026. The Artemis text is a historical announcement; these questions do not ask for present mission status. The corpus boundary is the selected prose above. It is not the complete web pages or a general NASA corpus.

`corpus.json` preserves text, URL, paragraph starts, original HTML paragraph indexes, original HTML SHA-256 and normalized prose SHA-256. HTML may change while the committed prose bytes remain pinned. Normalization decodes character entities, collapses whitespace within a paragraph, and joins selected paragraphs with two newlines. No sentence is rewritten or truncated. Every annotated relation endpoint has a verified exact character span in its source.

Selection occurred without viewing predictions on this fixture. The earlier Artemis image article was replaced because explicit role assignments used surnames. A second candidate, `Our Artemis Crew`, was rejected after examining the actual complete paragraph: it also names the spacecraft, which would defeat the intended cross-document requirement. The final introduction and assignment paragraphs retain full names while the spacecraft fact remains in a separate source. The Artemis vehicle paragraph overlaps the earlier public `gliner_resident_v0` development corpus; all relation tasks here are new. This fixture is separate from registered held evaluations, the RFC canary, P7 and Atlas E2E.

## Attribution and reuse

These are NASA-authored U.S. Government prose passages, with no third-party copyright credit on the selected text. NASA’s [media-use guidance](https://www.nasa.gov/nasa-brand-center/images-and-media/) permits factual informational use and distinguishes third-party copyrighted material. The corpus includes no images, insignia, logos or other brand assets. NASA is identified as the source of the preserved prose; model outputs belong to the experimental system and are not NASA statements, review or endorsement. NASA is not responsible for model-output accuracy.

## Fixed query and annotation contract

Every arm receives the same exact seed string and two ordered relation labels from `tasks.json`. The natural-language question is documentation; it is not sent to the neural head. The seed/path is authored input, not an automatically inferred parse. Runtime components must not load the answer sets, support rows or `gold_source_relations` as their memory. Gold rows are evaluation-only.

The five native relation labels are `crew member of`, `uses spacecraft`, `spacecraft used by`, `commanded by` and `piloted by`. Only direct edges whose two endpoint spans occur in the same selected source are admitted. Cross-document entity identity uses exact normalized surface equality, not a gold alias table. The prototype can therefore fail on legitimate alias variation; that failure remains in the result.

There are 18 manually annotated direct relations: seven crew memberships, three mission-to-spacecraft links, their three inverse links, two commander assignments and three pilot assignments. Apollo 11 contributes both **Columbia and Eagle** to spacecraft answers, and both **Michael Collins and Edwin E. Aldrin Jr.** to pilot answers. Commanders and mission specialists are not silently included in the pilot relation. No single-answer collapse is allowed.

The 13 answerable tasks contain only two mission hubs and share evidence edges. Their scores are a small, dependent development panel, not 13 independent samples or evidence of statistical equivalence. Single-hop edge diagnostics use the 18 gold triples and do not increase the task denominator. The three abstention controls do not contribute easy empty answers to the competence floor.

The continuous route uses two ordered max-product numerical transitions over admitted native relation scores, no per-edge cutoff, and final score at least **0.25**. The discrete comparator uses the same predicted relation rows, an edge threshold of **0.5**, and the same final score floor. No thresholds, wording, task paths or answer sets may be tuned after seeing these results.

A narrow parity pass requires a competent matched full-text native baseline at **at least 10/13** exact answer sets (75% floor), retained-state total at least as high, and **zero paired regressions**. This does not establish that continuous scores outperform a discrete graph or that two updates improve on a fixed reader. Report those separately. Source-text fallback is not retained-state success. This fixture alone does not test learned transitions, query-blind maintenance, an autonomous parser, or the owner’s final atlas-then-search answer-quality gate.

## Freeze

Frozen before model inference on this fixture on December 1, 2026:

- `corpus.json` SHA-256: `96533605fb6924a914014422a28c3f677174ef376795b3b1cb4ed18bef15072d`
- `tasks.json` SHA-256: `d3a3cb54afefb1323d47f135d4b7ebcc2b9663f91f7369b8ab950a1cde6fd889`

The source-word count, all 18 endpoint character spans, all 13 positive two-hop answer sets, all three empty-answer controls, and the two-source necessity of every positive query were checked mechanically against the manually authored source graph. That check validates fixture consistency only; it is not a model result.
