# Fixed correlation development: valid marginals, limited detection evidence

**The marginal-preserving construction is implemented and verified. Normal source likelihood improves and source correspondence matters for that likelihood. The new correlation mapping does not establish a transferable detection gain: its public AP trails the correspondence-shuffle control in all three domains. Keep4c907711 as the working parent; do not automatically enter a larger formal matrix.**

## 1. Public four-metric comparison

| Public AP, seed2025 | PSM | SWaT | SMD,28 machines |
|---|---:|---:|---:|
| Complete working parent | 0.438602 | 0.694799 | 0.271411 |
| Correlated innovation Z | 0.442636 | 0.661882 | 0.268367 |
| Same-weight correlation off | 0.438602 | 0.694799 | 0.271411 |
| Same-weight correspondence shuffle | 0.446617 | 0.670710 | 0.276598 |

[Table1: all four metrics, strong references and training rights](table1_public.md) · [CSV](table1_public.csv) · [LaTeX](table1_public.tex)

Relative to off, new Z has AP differences +0.004034,−0.032917,−0.003044 on PSM,SWaT,SMD. SWaT VUS-ROC increases by0.011206 while AP,ROC-AUC and VUS-PR decline. SMD VUS-ROC changes by+0.000091, with the other three metrics declining. Correct correspondence does not beat the fixed shuffle in any public metric/domain. This does not support an interpretation that the PSM positive specifically comes from the learned variable correspondence.

Off and historical parent share weights, input axes and mathematical distribution. They differ only by recorded numerical evaluation/batching effects; domain-level metric discrepancies are at most6.22e−8 AP,1.01e−8 ROC-AUC,3.41e−7 VUS-PR and1.15e−7 VUS-ROC. They are not two independently trained methods.

SMD new Z−off AP has8 wins and20 losses, median−0.003747. Z−shuffle has7 wins and21 losses, median−0.007185. Full28-machine values and concentration are retained; device variation is not training-seed SD. [Per-machine table](smd28_entity.md) · [Paired results](paired_entity.md) · [Spread](smd_spread.md)

Strong references keep their actual rights and availability: e.g.LEFT public AP0.577412/0.543882/0.499277 and official TimeRadar0.494071/0.734178/0.445019 on PSM/SWaT/SMD respectively. Target-normal training and source-only Z are not strict permission-matched comparisons. Absolute competitive gaps remain.

## 2. Same-version QUERY U/S

| QUERY AP | Z | Source-only S | Mixed U | U−Z | U−S |
|---|---:|---:|---:|---:|---:|
| PSM | 0.445690 | 0.445162 | 0.447081 | +0.001391 | +0.001919 |
| SWaT | 0.733858 | 0.733814 | 0.736848 | +0.002990 | +0.003034 |

[Table2: four metrics, off/shuffle and archived parent ordinary U](table2_query.md) · [Matched differences](query_pairs.md)

All four U−Z and U−S differences are positive in both domains. These are small, single-development-seed target-data positives, not merely recovery relative to a worse S. They do not establish a broadly useful transfer method.

The old complete-parent ordinary U gives AP0.452698/0.739792 on PSM/SWaT, higher than the new U AP in both domains. New U has higher ROC-AUC/VUS-ROC on PSM and higher ROC-AUC/both VUS metrics on SWaT, retaining metric tradeoffs. The old U updates767 state/calibration coordinates with its own optimizer; new U updates2,096 covariance-map parameters only. It is a strong historical reference, not a same-parameter ablation.

PSM new U exceeds original parent Z AP0.439454, but SWaT new U remains below original parent Z0.762949. Public and QUERY are separate axes, never subtracted across panels. No new SMD U or F was executed or borrowed from an old version.

## 3. What the normal residuals actually show

The parent innovations are not globally zero-mean in all separated normal segments. On HAI FIT, centered cross-covariance early/late cosine is0.9577/0.9571 for the two component whitening coordinates. Its unconditional mean outer-product projection explains only about0.7–2.2% of the off-block second moment in these FIT halves. Thus there is a repeatable residual statistical object to fit.

However, HAI SELECT's first half has mean-outer projection shares0.8772/0.9117; the second half has0.0690/0.0363. The first-half uncentered structure is mainly mean bias, not an identified normal operating factor. Centered covariance can also include H-dependent mean error, which this global centering does not separate.

TEP has only60 diagnostic windows per FIT half and15 per SELECT half. Centered early/late cosines are0.2516/0.3184 on FIT and0.0761/0.1073 on SELECT. This is weak repetition under a high-dimensional, small-sample diagnostic; it is not proof that TEP has no dependence. Mode-posterior-weighted moments and effective sample counts remain alongside unweighted values. A mixture sample whitened by one component is not automatically an identity-covariance sample.

[Normal moments](normal_moments_table.md) · [Temporal repetition](normal_repeatability_table.md) · [Physical residuals](normal_physical_table.md)

## 4. Normal fit versus detection

SOURCE SELECT uses10 stratified TEP windows and886 HAI windows, covering all SELECT record/start strata. This is a fixed panel, not every overlapping window or an independent error guarantee. Source data eligibility includes all72-point starts; no relation teacher filter is used.

Actual tiny-nonzero step0 SELECT NLL is1.237208/−0.316344; selected1920 gives1.193415/−0.468637. At the selected endpoint, off gives1.237209/−0.316343 and shuffle1.306893/−0.409446. Both domains' correct correspondence improves normal likelihood relative to off and shuffle. These likelihood results are distinct from the unfavorable target correspondence control.

The fixed norm cap is active on12.5%/82.3% of TEP/HAI SELECT variable-window blocks. It is materially active on HAI and is not tuned here. Source selection reaches the budget boundary; neither sufficiency nor optimal rank/cap is established. [Curves](source_curve_table.md) · [All endpoint normal diagnostics](normal_endpoints_table.md)

## 5. Existing mechanism ability is mostly retained, not improved

| Original exposed bank, full system AUC | Parent/off | New source Z |
|---|---:|---:|
| Delay versus propagated, end191 | 0.667553 | 0.665473 |
| Eight-point0.35sigma weak change, end191 | 0.504051 | 0.503454 |
| Violation versus legal platform, end120 | 0.788845 | 0.759223 |
| Violation versus legal platform, end191 | 0.957791 | 0.954644 |
| Legal platform versus clean, end120 | 0.958876 | 0.953993 |
| Legal platform versus clean, end191 | 0.996528 | 0.995226 |

[Table3a: same-weight public controls](table3_controls.md) · [Table3b: mechanisms, all publication ends](table3_mechanism.md) · [Full lag/noise/bank/endpoint strata](mechanism_strata.md)

Delay and sustained-violation performance largely remain, with small decreases; early platform violation loses more. Original weak change remains near chance. U/S do not create a new weak/lag capability: original-bank U delay is0.665998/0.665799 for PSM/SWaT and weak0.503490/0.503707. Legal-platform scores remain strongly separated from clean; these AUCs are not operating-point false-positive rates or certification of all common changes as normal.

The old archived and subsequent draws keep their development-exposed identities. Both original platform release times120 and191 are included, not silently pooled or replaced. No generator receiver identity selects a deployed score.

## 6. Judgment and remaining gap

The mathematical and engineering claim is supported: this new covariance path preserves the parent's per-variable innovation marginals, two-mode structure, normal reference and directed propagation, while learning a nontrivial normal likelihood correction. It is not a variance-widening substitute for a bad mean.

The detection claim is not established. Correct correspondence helps normal source NLL but loses to shuffled correspondence on public target ranking. Mixed U has small own-Z and S gains, yet does not close the absolute baseline gap or establish improved weak/lag discrimination. The normal residual study also prevents equating every fitted cross-second moment with a genuine normal factor.

Keep the complete4c parent and all archived strengths/negative results. This fixed rank2 candidate is retained as a diagnostic development asset, not promoted to the main method or automatically expanded to three seeds/F. The unresolved issues are transfer of useful dependence, separation of conditional mean error from covariance, and actual discriminative benefit at realistic weak changes. This package does not prescribe or launch another covariance, scale, head or objective search. The method-paper research problem and final three-group framework remain unchanged.

本项于12月5日完成既定开发范围，唯一日程已更新。12月11–12日阶段审阅节点保持；不新增F、SMD U、多种子或投稿PDF。
