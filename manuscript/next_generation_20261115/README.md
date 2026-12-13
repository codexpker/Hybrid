# Masked Cross-Channel Reconstruction with Lag-Aligned Fractional Fourier Features for Multivariate Anomaly Detection

[Revision and independent reassessment](peer_review/REVISION_98036.md) · [Learned order](../../docs/experiments/lag_masked/range_restoration/global_order/README.md) · [Single-event audit](../../docs/experiments/lag_masked/range_restoration/global_order/EVENT.md)

[Prior assessment and author checklist](peer_review/DECISION.md) · [Prior simulated review](peer_review/REFEREE.md) · [Related work](peer_review/RELATED.md) · [Journal comparison](peer_review/JOURNALS.md) · [Citation audit](peer_review/CITATION_AUDIT.md)


[Three tables](submission/tables/main_tables.pdf) · [Previous review](PRE_SUBMISSION_REVIEW.pdf) · [Supporting evidence and checks](evidence/README.md) · [Editorial templates](templates/)

[Current English PDF](submission/main.pdf) · [Standalone LaTeX](submission/main.tex) · [References](submission/references.bib) · [Editable article](draft.md) · [Current tables, paired effects and SKAB](../../docs/experiments/lag_masked/range_restoration/factorial/README.md) · [Normalization controls and efficiency](../../docs/experiments/lag_masked/range_restoration/normalization/README.md)

[Earlier unified advisor review PDF](lag_aligned_frft_unified_review.pdf) · [Publication tables and real-event analysis](../../docs/experiments/lag_masked/range_restoration/paper_completion/RESULTS.md) · [Earlier contribution summary](CONTRIBUTIONS.md) · [Active method definition](method_definition.md) · [Three experiment groups and device results](../../docs/experiments/lag_masked/range_restoration/u_repeats/RESULTS.md) · [Balanced timing diagnosis](../../docs/experiments/lag_masked/range_restoration/propagation_timing/RESULTS.md) · [Receiver visibility diagnosis](../../docs/experiments/lag_masked/range_restoration/receiver_visibility/DIAGNOSIS.md).

[Matched target-normal initialization and fixed-event repeats](../../docs/experiments/lag_masked/range_restoration/paper_completion/STATUS.md) · [Recovered multi-source LEFT adaptation](../../docs/experiments/lag_masked/range_restoration/paper_completion/left/RESULTS.md) · [Current scientific judgment](../../docs/experiments/lag_masked/range_restoration/paper_completion/JUDGMENT.md).

Build the current draft, its figure files and the paper PDF from sealed CSVs:

```sh
python scripts/build_range_c_review.py --output /path/to/review-directory --pdf
```

Appendix C reports the coordinate-by-lag effects on the original public axis. The lower panel of Table 1 uses the separate SKAB testbed with file-specific windows. The three main tables use the article's portrait text width. Panel headings indicate training permissions. The deployment-time score is distinguished from retrospective scores. Appendix B preserves the original development run and the external common-index adaptation comparison. The full-precision table registries also give sample standard deviations, permissions and score availability.

Run Tectonic on main.tex in submission to compile the editable paper directly. The Python build also produces main.tex, main.pdf and the cited bibliography. The build writes `draft.md`, SVG and PDF figures under `figures/`, and `range_c_review.pdf`. Use `--refresh-source` to also refresh the tracked Markdown tables and vector figures. Markdown generation uses pandas, tabulate and matplotlib. PDF generation adds Pandoc, Citeproc, [the bibliography](references.bib) and Tectonic.

## Archived manuscripts and builds

[Review before the external and normal-training supplement](lag_aligned_frft_advisor_review.pdf).

The [preceding C review PDF](range_c_advisor_review.pdf) and [pinned draft](https://github.com/codexpker/Hybrid/blob/f39cf5513e1c7b852db6273ab0029e44186381d9/manuscript/next_generation_20261115/draft.md) preserve the previous text and visibility diagnostic.

The [R/G proxy-classification draft](draft_cross_background_rg_archived.md), the older `draft.tex` and previously generated PDFs keep their historical model identities. The [C880 comparison](../../docs/experiments/source_discrimination/C880_RESULTS.md), [propagation-consistency draft](draft_propagation_consistency.md), [innovation draft](draft_structured_innovation.md), and [protected parent draft](draft_protected_peer_state.md) remain available.

## Archived history-conditioned TimeRadar

The [archived method manuscript](draft_normal_agreement_frozen.md) studies local conditional normality with a shared TimeRadar representation. Its three target-update coefficients, source model and score are fixed across PSM, SWaT and SMD. Public, mixed and one-event comparisons have been completed. [Method and permissions](method_normal_agreement_frozen.md) · [Three-domain results and limitations](../../docs/experiments/normal_agreement_target/README.md)

The preceding [bounded local correction study](../../docs/experiments/local_evidence/TABLES.md) retains its own model identity. The [strict propagation prototype](../../docs/experiments/normal_agreement/TABLES.md) provides the source mapping and original controlled records used in the integrated version.

The [past-selected fixed relation readout](../../docs/experiments/unified_lag_history_edges/RESULTS.md) retains its earlier two-domain findings.

The [current-error top-decile development package](../../docs/experiments/unified_lag/RESULTS.md) retains the preceding weights, source selection, model comparisons and controlled evidence.

## Archived three-domain geometry model

The [review PDF](history_context_review.pdf), [frozen English source](draft_geometry_frozen.md) and [advisor note](advisor_note.pdf) correspond to the earlier whole-window geometry model at commit 803bdb3. The [advisor note source](ADVISOR_NOTE.md) records that version's questions and evidence.

[Formal tables](../../docs/experiments/timeradar_history_formal/TABLES.md) · [Paired evidence](../../docs/experiments/timeradar_history_formal/paired_summary.csv) · [Reproduction and asset access](../../docs/experiments/timeradar_history_formal/REPRODUCTION.md) · [Active schedule](../../docs/research_scope.md)

The historical build below reconstructs the earlier TimeRadar review from its frozen CSVs.

```bash
python scripts/build_history_review.py --output /path/to/empty-review-directory --pdf
```

## Archived V-only TimeRadar

The [earlier native-V model PDF](history_context.pdf) and its [pinned source](https://github.com/codexpker/Hybrid/blob/a46e078bd35bf38ed9bec67761a0513f6259ec3c/manuscript/next_generation_20261115/draft.md) document the earlier one-score method and F experiment.

## Archived LEFT empirical study

The [LEFT manuscript snapshot](draft_left_empirical_before_history_development.md), [legacy LaTeX source](draft.tex), [legacy 14-page PDF](manuscript.pdf), [LEFT reproducibility guide](REPRODUCIBILITY.md), [frozen evidence index](../../docs/experiments/left_evidence_freeze_20261128/README.md) and [fixed-exposure repeats](../../docs/experiments/left_fixed_exposure_repeats_20261128/README.md) document the earlier LEFT empirical study. The following panels retain their original evaluation protocols.

## C. Matched causal suffix, scores available at the current observation

PSM uses [23016,87744) and SWaT [608535,944856). The PSM LEFT endpoint uses a target-normal-trained checkpoint and scaler including SELECT. SWaT uses the restricted FIT-only LEFT regime. TimeRadar evaluates one W100 window per point with target FIT statistics. TimesFM 3.0 uses the complete official weights and joint 512-step history, followed by current-observation median forecast error in FIT units. History Mean uses the archive's residual scaling. All four rows use current-or-past data. These suffixes have different prevalence from the full tests. [Axes and source receipts](../../docs/experiments/common_native_benchmarks_20261122/PSM_SWAT_COMMON_AXIS.json)

**AP**

| Training group | Method | PSM | SWaT |
| --- | ---: | ---: | ---: |
| Target normal | LEFT W192 endpoint | 0.5743 | 0.1514 |
| Pretrained | TimeRadar terminal V | 0.5510 | 0.7957 |
| Pretrained | TimesFM 3.0 official forecast | 0.3445 | 0.0940 |
| Statistical | HistoryMean512 | 0.3037 | 0.0877 |

**ROC-AUC**

| Training group | Method | PSM | SWaT |
| --- | ---: | ---: | ---: |
| Target normal | LEFT W192 endpoint | 0.7629 | 0.5467 |
| Pretrained | TimeRadar terminal V | 0.7350 | 0.8579 |
| Pretrained | TimesFM 3.0 official forecast | 0.5668 | 0.2884 |
| Statistical | HistoryMean512 | 0.5256 | 0.2278 |

**VUS-PR**

| Training group | Method | PSM | SWaT |
| --- | ---: | ---: | ---: |
| Target normal | LEFT W192 endpoint | 0.5796 | 0.1591 |
| Pretrained | TimeRadar terminal V | 0.4846 | 0.5766 |
| Pretrained | TimesFM 3.0 official forecast | 0.3762 | 0.0965 |
| Statistical | HistoryMean512 | 0.3324 | 0.0909 |

**VUS-ROC**

| Training group | Method | PSM | SWaT |
| --- | ---: | ---: | ---: |
| Target normal | LEFT W192 endpoint | 0.7789 | 0.5402 |
| Pretrained | TimeRadar terminal V | 0.6482 | 0.7090 |
| Pretrained | TimesFM 3.0 official forecast | 0.6086 | 0.2984 |
| Statistical | HistoryMean512 | 0.5679 | 0.2327 |

## Per-training-seed values underlying the reported dispersions

| Panel | Dataset | Method | Training seed | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | PSM | LEFT | 2025 | 0.576639 | 0.776095 | 0.572611 | 0.785067 |
| A | PSM | LEFT | 2026 | 0.570185 | 0.771785 | 0.562230 | 0.778429 |
| A | PSM | CATCH | 0 | 0.445990 | 0.653418 | 0.536671 | 0.703657 |
| A | PSM | CATCH | 1 | 0.430264 | 0.641399 | 0.519273 | 0.690691 |
| A | PSM | CATCH | 2 | 0.433044 | 0.647248 | 0.526447 | 0.698733 |
| A | SWaT | LEFT | 2025 | 0.543866 | 0.820853 | 0.534601 | 0.809255 |
| A | SWaT | LEFT | 2026 | 0.586210 | 0.814548 | 0.522656 | 0.750588 |
| B | PSM | CATCH | 0 | 0.446458 | 0.653765 | 0.536065 | 0.702828 |
| B | PSM | CATCH | 1 | 0.430683 | 0.641721 | 0.518706 | 0.689799 |
| B | PSM | CATCH | 2 | 0.433369 | 0.647474 | 0.526733 | 0.698310 |

Each domain/seed metric was already aggregated across entities where relevant. Dispersion is across seed-level results with denominator n−1. The single selected LEFT reference in B has no compatible second-seed row on that axis. Entity heterogeneity is documented in the linked CSVs and is distinct from training repetition.

## Archived evidence

- [External endpoint comparison including whole-QUERY TimeRCD and history-only intersections](../../docs/experiments/native_endpoint_external_20261125/RESULTS.md).
- [Public window comparisons, dataset permissions and full entity distributions](../../docs/experiments/left_decoder_context_20261124/RESULTS.md).
- [Locked replay exposure results](../../docs/experiments/left_replay_exposure_repeat_20261118/RESULTS.md).
- [Frozen endpoint manuscript and evidence](../native_endpoint_v_research_20261126/manuscript.md).
- [Previous working draft](https://github.com/codexpker/Hybrid/blob/87f6aaab085d58277aae8987aa390ec206803ee3/manuscript/next_generation_20261115/draft.md) and [previous full benchmark index](https://github.com/codexpker/Hybrid/blob/87f6aaab085d58277aae8987aa390ec206803ee3/manuscript/next_generation_20261115/README.md) preserve earlier working text, protocols and literature tables. The historical LaTeX export in this directory predates this working revision.
