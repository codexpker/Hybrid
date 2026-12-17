# V3.1 verification record

V3 baseline 7b35b62b6188e580f86ec8f7f806b0f0cc0065fb. Frozen experiments cd23ca268f1bb430b8540cef08d6b6c2652ced30. The author-facing PDF copies correspond to [verification.txt](verification.txt). That file records SHA-256 for extracted document text and every rendered page at 108 dpi. It avoids relying on PDF creation timestamps.

## Run-count correction and regression checks

Table III and Supplement S2 previously implied three CATCH runs everywhere. On the intersection, the registry contains PSM seeds 0, 1 and 2, one SWaT seed (2025) and one seed (2025) per SMD machine on all 28 machines. DN-Read has three runs on each domain. The count column now formats counts in PSM/SWaT/SMD order, compressing only equal counts. The generator rejects duplicates, incomplete entity counts and disagreements with the registry. The two paper-specific row assertions protect the corresponding prose. The source snapshot and all metric cells are unchanged. Only the CATCH count cell differs among generated table rows.

## Provenance and computation

- The source index records each repository input at the frozen revision. The registry path field is expanded from the lag_masked root. All 902 rows have a score-bank identifier. 182 lack a checkpoint identifier. No missing identifier was inferred.
- The table builder verifies the packaged CSV digests, 97 benchmark entries with registry-level checks on the 48 covered method/permission/domain groups, 96 paired AP effects, run means and sample deviations, the 8,345-parameter update, mechanism means and target comparisons. Paper values are rounded from source precision. Raw AP differences and percentage points are distinguished.
- The source reader, old raw reader, fixed-weight information change, independent Own-G and within-model own diagnostic retain separate identities. Positive AP differences for the update restriction on all three main streams in each run do not extend to every comparison against Time-G.
- Figure 4 uses the three recorded cases and six 100-bin display sequences. The extraction checks score-bank identities and compares the original, unbinned event ranks with the event records. Display bins never enter any performance statistic. Figure 1 and the pulse sketches in Figure 5 are illustrations.
- The three query contrasts and label-assisted comparisons are computed within the target panel. On SMD, U relative to S reduces ROC-AUC and slightly raises empirical TPR at 5% FPR. The separate source cutoff uses no query labels.
- Citation scope was checked against the archived reading notes, prior reference audit and model documentation. Inheritance, conditional inputs, supervision, separate scores, transfer labels and abstract-only claims are distinguished in the [claim map](CLAIM_EVIDENCE_MAP.md). This check did not undertake another literature search. The single added citation was checked against [Side-Tuning, Section 3](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123480698.pdf) and [the published chapter](https://doi.org/10.1007/978-3-030-58580-8_41). All 30 citation keys agree across text, BibTeX and formatted references.

## Build and visual inspection

Python 3.12.12 with the pinned packages and Tectonic 0.17.0 using cached resources. The extracted engineering package was rebuilt independently, including tables and figures. Text and rendered page fingerprints matched on this host. Both documents have embedded fonts, vector artwork and no unresolved labels, missing glyphs or overfull or underfull boxes. The Windows TeX run printed a Fontconfig configuration message and absolute system-font notices. The selected Times New Roman faces were embedded. Different font installations can change wrapping.

| Page | Main manuscript inspection |
|---|---|
| 1 | Title, paragraph abstract, keywords, receiver alignment example and legend. |
| 2 | Transition to contributions, three roles of relations and evidence-specific citations. |
| 3 | Projection identity, observed correction, visibility definitions and candidate indices. |
| 4 | Two-column method art, receiver exclusion, trainable components, relation bias and range equations within columns. |
| 5 | Source construction and independent continuation headers in the stage table, score order, masking loss, parent ranking and clean target. |
| 6 | Frozen gradients, question order, counts, operating points and intervals. |
| 7 | Public header spans, corrected CATCH counts in the reduced-coverage panel, thresholds and four contrast labels. |
| 8 | Repetition markers, conditional intervals, zero lines and recovery table. |
| 9 | Case names, shared time axes, event shading, three rank curves and selection text. |
| 10 | Four pulse cells, receiver versus system legend, contrast denominators and original weak shift. |
| 11 | Query panel, threshold versus ROC columns, normal reference, conclusion and first references. |
| 12 | Bibliography numbering, line wrapping and column balance. |

| Page | Supplement inspection |
|---|---|
| 1 | S1–S2 coverage, 3/1/1 in PSM/SWaT/SMD order and historical identities. |
| 2 | Intervals, data access, budgets, parent and dose. |
| 3 | S3–S4 run-level contrasts, SD and conditional intervals. |
| 4 | S5–S6 operating points, residual decomposition and preservation. |
| 5 | S7 all 28 machines, coverage, concentration and event definitions. |
| 6 | S8–S9 all 33 files and segment eligibility. |
| 7 | S10–S11 original weak directions, timing contrasts and noise. |
| 8 | S12–S14 matched queries, risks, paired intervals and retained timing. |
| 9 | S15 all 28 query intervals and two device-level differences. |
