# Preliminary annotation codebook

Version 0.2, 2026-11-28. Revised following professor feedback. These categories are proposed for revision after a first reading pass. They are not established findings.

## Unit

Each expanded row contains an occurrence of `safety`, `safe`, `safer`, `safest`, `safely`, or a `safeguard` form, with up to 50 whitespace tokens on either side. `compound_terms` records matching predeclared phrases. The target's exact location is recorded in `target_start_in_context` and `target_end_in_context`. Interpret the **target occurrence**, not every topic in the entire window. Open the source if the reference or meaning is unclear. `source_pdf_page_index` is zero-indexed and may span a page boundary; add 1 to obtain viewer page numbers. Original pilot rows still use literal `safety` only.

Some windows overlap. Start with `data/expanded/annotation_first_pass_expanded.csv`, which retains one occurrence per connected overlap group. It is a reading sample, not an exhaustive substitute for all occurrences. Enter reviewed labels in `data/expanded/annotation_review.csv`, preserving context IDs. Include your identifier in `reviewer`. The unannotated inventory is `data/expanded/keyword_contexts.csv`.

## Primary frame: manual_frame

| Value | Definition | Include | Exclude |
|---|---|---|---|
| TECHNICAL | Safety is primarily something established or improved through model/system interventions or measurements. | Training, testing, refusal behavior, monitoring, filters, evaluation of safeguards. | Merely identifying who is responsible for a decision. |
| GOVERNANCE | Safety primarily concerns responsibility, authority, accountability or decision procedures. | Oversight, boards, officers, independent review, disclosure, regulation and release approvals. | A measurement without a responsibility or decision-making emphasis. |
| MIXED | The focal use inseparably joins technical practices and institutional authority. | Technical evidence explicitly used to allocate approval authority. | A governance word appearing only incidentally elsewhere in the window. |
| OTHER | A meaningful safety use that does not fit the two focal frames. | Broad research agendas, general commitments, public benefit rhetoric, or safety as a field/community. | A passage whose meaning cannot be determined. |
| UNCLEAR | Insufficient or damaged context to interpret the target. | Table extraction damage, unexplained reference, isolated heading. | A clear but nonbinary use. |

Do not force examples into two categories to reach class quotas. If OTHER is common and coherent, revise the central distinction before training. A binary classifier, if retained, addresses only TECHNICAL vs GOVERNANCE. Predictions on MIXED/OTHER contexts are extrapolations requiring review, not automatic validation of the taxonomy.

## Secondary dimension: manual_risk_scope

- PRODUCT_USER: harms in ordinary interactions or product use.
- FRONTIER_SYSTEMIC: severe, large-scale, catastrophic, or loss-of-control risks.
- BOTH: both are explicitly joined.
- UNSPECIFIED: no risk scale is identifiable.

Do not equate technical framing with present-day risk, or governance framing with future risk. These dimensions can cross.

## Rules and audit

1. Label without consulting seed or assistant suggestions. Expanded review files have no weak-label columns.
2. Record brief reasoning and ambiguity in `manual_notes`.
3. Read the first 20-30 diverse examples, revise this codebook, then recode them consistently.
4. Obtain at least 25 clear examples per focal class to meet the assignment minimum. Aim for 100-150 manually reviewed examples overall if corpus diversity permits.
5. Recode 20 examples after a delay, or have a classmate independently code them. Report agreement and disagreements; do not invent agreement statistics.
6. Preserve MIXED, OTHER and UNCLEAR. Report their prevalence instead of discarding them invisibly.

The weak suggestions use transparent keyword lists in `src/run_pilot.py`. They are candidate-selection aids only. A match does not establish the meaning of the target, and absence of a seed does not imply absence of a frame.

## Completed weak-label route

The assignment permits weak labeling. The completed pilot uses a separate `weak_rule_annotations.csv` with explicit technical/governance cue lists applied to the focal sentence fragment inside each saved window. One cue direction produces a weak binary label; both sets produce MIXED_CUES and no cues produces ABSTAIN. These are cue outcomes, not validated semantic categories. The rules yield 118 technical and 25 governance labels, spanning 118 unique sentence strings and 62 overlap groups. They were developed exploratorily on this corpus.

The classifier accepts this file only with `--label-mode weak`. Independent review fields remain blank. Evaluation against these labels estimates rule agreement, not human accuracy. Poor held-out governance recall is reported in the final report. Keep independent manual review separate from these rules and from assistant close readings.

## Mixed-zone reading after classification

Train on clear reviewed TECHNICAL/GOVERNANCE examples only. Preserve other labels for analysis. Flag predicted TECHNICAL probabilities from 0.4 to 0.6 for inspection. This chosen interval is not a third trained class or a calibrated confidence interval. For each flagged passage, distinguish a genuine combination of frames from unfamiliar terminology, extraction damage, or model error.

These categories describe representations of safety. A technical intervention can address catastrophic harms, and an institutional procedure can address immediate product harms. Neither label evaluates whether a company is responsible or its product is safe.
