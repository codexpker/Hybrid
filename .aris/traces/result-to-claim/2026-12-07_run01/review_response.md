```yaml
claim_supported: partial
intended_joint_claim_supported: no
confidence: high
review_independence: same-family
acceptance_status: provisional
integrity_status: unavailable
next_experiments_needed: descriptive evidence gaps only; no new training or pivot authorized
```

I independently read the requested primary CSVs and recomputed all reported `summary.csv` means/seed SDs and all 2,358 `paired_entity.csv` differences from `entity.csv`: **no numerical discrepancies found**. The 24 evidence cells match the current source SHA. All endpoint-progress rows are complete. No `EXPERIMENT_AUDIT.json` exists; this is not an independent integrity audit.

**What the results support**

All differences below are percentage points; ± is sample SD of three matched model seeds.

| Comparison | PSM | SWaT | SMD |
|---|---:|---:|---:|
| Source full−base, public AP | +1.529 ±1.239 | −0.054 ±1.561 | +0.068 ±0.586 |
| U−Z, QUERY AP | −6.279 ±1.595 | −12.479 ±9.295 | +0.266 ±0.440 |
| U−S, QUERY AP | −6.072 ±2.526 | −11.938 ±9.815 | +0.289 ±0.367 |
| full/U−base/U, QUERY AP | −2.081 ±2.564 | −12.021 ±10.957 | −0.871 ±0.250 |
| F−normal support, QUERY AP | +6.640 ±0.034 | −6.192 ±5.431 | +1.129 ±0.616 |
| F−random F, QUERY AP | +14.942 ±4.432 | −5.402 ±5.587 | +4.093 ±1.976 |

SMD source/U comparisons use all 28 devices; F comparisons use only the original 10 eligible devices.

- PSM source gains are positive in all three seeds: public AP increments +2.959/+0.871/+0.758. This supports a limited source-initialization improvement over the complete project-protocol MMA baseline.
- SMD source improvement is metric-dependent: public ROC-AUC +2.171, VUS-PR +3.321, VUS-ROC +1.089, alongside essentially unchanged AP. QUERY AP is −0.362.
- PSM F reliably improves over normal-support continuation on all four metrics. Its AP increments are +6.669/+6.603/+6.647. Source initialization also improves PSM F over random F.
- SMD U has modest positive device-level tendencies despite small macro AP gains. Across seed-averaged device effects, U−Z has median +1.199, 17/28 wins, and top-three positive-gain share 37.3%; U−S has median +1.160 and 19/28 wins. However full/U AP remains below base/U in every seed.
- SMD F has higher AP than both F controls, but this is not broad device improvement or uniform metric improvement.

**Concentration and stability**

SMD source public AP has cross-seed device median +0.306 and 16/28 wins, but substantial countervailing effects: machine-3-1 +24.467 versus machine-3-4 −31.073. QUERY source increment has median −0.897 and only 10/28 wins.

For SMD F−normal support, the seed-averaged median is approximately zero (+0.0004), with 5 wins, 1 tie and 4 losses. The top three devices provide **99.93% of positive gains**; machine-2-4 gains +19.793 while machine-1-8 loses −9.987. Per-seed win counts are 4/10, 2/10, 5/10. VUS-PR and VUS-ROC decline by −1.096 and −1.206.

SMD F−random F has median +1.304, 7/10 wins, and 90.8% positive-gain concentration in three devices. ROC-AUC and VUS-ROC are lower on average. **F−normal support and F−random F answer different questions and cannot be added.**

SWaT U loses AP against both Z and S in every seed. SWaT F loses AP against normal support and random F in every seed. These are substantive counterexamples to the intended general target-learning claim.

**Structural and mechanism claims are unsupported as independent benefits**

Seed-2025 controls do not establish that dynamic alpha, correspondence, and explicit lag each contribute independently:

- Replacing dynamic alpha with its source-selected mean **improves** public AP on PSM (+1.177) and SMD (+0.209), though it hurts SWaT.
- Breaking K/V correspondence **improves AP on every domain**: PSM +0.578, SWaT +0.571, SMD +1.617.
- Full beats self-only and lag0 on PSM; both controls beat full AP on SWaT and SMD.
- Retrained fixed-alpha comparisons are mixed and single-seed. They cannot establish a general dynamic-coordinate advantage.

On the new warmup-discarded, same-process bank, full source **system** AUC is 0.623873 for delay-versus-propagated versus base 0.621650; weak-versus-clean is 0.504268 versus 0.503406. The weak effect is practically near chance. Platform violation-versus-propagated is 0.505787, also near chance. Known-receiver delay AUC 0.765390 cannot substitute for deployed system AUC 0.623873.

Lower platform propagated-versus-clean AUC does not establish a lower operational false-positive rate. No threshold/FPR claim follows from these AUCs. Mechanism U/F results cover only the declared seed-2025 PSM/SWaT subset. New generated records are not independent real-world validation.

**N versus U**

Full N−U QUERY AP is +4.928 on PSM, −15.291 on SWaT, and −0.508 on SMD. This does not isolate contamination: N changes time interval, normal-label permission, and input distribution.

The added diagnostics reinforce the distinction between normal fitting and detection. On SWaT, source-initialized full N has lower FIT/SELECT MSE (0.0650/0.0426) than random N (0.2077/0.0883), yet QUERY AP is **50.798 versus 79.486**. Lower normal reconstruction loss is therefore not evidence of improved detection, and the observed AP failure cannot simply be labeled failure to fit normal data.

**Absolute performance and comparison limits**

Full source public AP is PSM 45.752, SWaT 71.701, SMD 45.020. It does not establish broad superiority over strong archived references:

- PSM: TimeRadar 49.407; LEFT 57.741; PCA 53.469.
- SMD: TimeRadar 44.502; TimeRCD 47.404; LEFT 49.928.
- SWaT: TimeRadar 73.418; level deviation 74.480.

These require separate permission/timing labels: LEFT/PCA use target-normal fitting; TimeRadar is an official pretrained W100 model with target-normal scaling; TimeRCD is W5000 offline; level deviation is per timestamp. Current full/base are W192 endpoint models. The archived 4c reference remains a separate W72 identity. This is not a matched official-paper leaderboard reproduction.

**Specific reporting issues and missing evidence**

- No arithmetic error found, but complete execution must not be presented as scientific validation.
- Three seeds characterize limited training variability, not independent real-domain generalization or significance.
- The broad conjunction “source increment + independent structural benefits + the same method reliably benefits from U and F” fails. Separate positive cells cannot establish it.
- The existing evidence lacks consistent cross-domain benefit, replicated structural attribution, and development-unexposed real-target confirmation.
- F comparisons must remain on SMD10; public/U/N remain SMD28. QUERY F results cannot be compared directly with public reference numbers.
- Cost coverage explicitly leaves four early completed checks unmetered; worker-slot envelopes are not exact GPU billing.

Suggested claim revision: **“The fixed lag-masked candidate yields a reproducible PSM source improvement and PSM event-adaptation benefit, with metric-dependent SMD gains, but does not establish general unlabeled adaptation, broad event-adaptation improvement, or independent benefits from dynamic coordinates, correspondence, and explicit lag.”**
