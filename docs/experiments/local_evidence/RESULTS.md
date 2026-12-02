# Local evidence, public detection and transfer

All figures below use raw AP units. The primary tables give AP, ROC-AUC, VUS-PR and VUS-ROC on each named axis. A machine contributes one metric value to the SMD macro mean. Seed 2025 supplies one project fit. [Tables](TABLES.md) · [Per-machine metrics](entity.csv) · [Paired distributions](paired.csv)

| Evaluation population | Frozen public AP | Same-weight V, public | Frozen QUERY AP | U AP | F AP | Normal support AP | No-project F AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PSM | 0.494338 | 0.506369 | 0.492754 | 0.496003 | 0.461241 | 0.492713 | 0.492109 |
| SWaT | 0.730539 | 0.730868 | 0.789208 | 0.789108 | 0.785818 | 0.789209 | 0.790588 |
| SMD, all 28 | 0.452117 | 0.452056 | 0.509527 | 0.509760 | NA | NA | NA |
| SMD, F-eligible 10 | — | — | 0.528112 | 0.528566 | 0.528442 | 0.528139 | 0.532472 |

The two SMD rows separate coverage. All 28 were included in public and mixed adaptation evaluation. On the ten F-eligible machines there were ten labeled events, 4,587 abnormal points and 5,120 normal support points. The 3,597 overlapping positive endpoints arise from these ten events. PSM and SWaT each used one labeled event (191 and 940 points respectively) and 512 normal support points. [Support eligibility, windows and footprint budgets](support.csv)

### Public detection

SWaT recovers 0.082140 AP relative to the previous mandatory relationship contribution. Its improvement over fixed fusion shrinks to a difference of −0.000328 when compared with its own disagreement. PSM loses 0.012031 against its own disagreement. SMD gains 0.000060 on average (15 gains and 13 losses), with an average VUS-PR change of −0.000117. Compared with native source-trained TimeRadar on SMD, the public AP increment is 0.004458 (19 gains and 9 losses). LEFT retains a public AP advantage of 0.047160 on that benchmark under its target-normal training and offline window permissions.

### Adaptation

The mixed updates change the QUERY ordering little. Spearman correlation with frozen Z is 0.999917 for PSM and 0.999989 for SWaT. SMD gains 0.000233 AP on average; 11 machines gain and 17 lose, with median change −0.000079. Native replay U has higher SMD AP by 0.019532. On SWaT the learned U score exceeds native U in AP (0.789108 versus 0.758100), with lower VUS-PR (0.586680 versus 0.610599). The positive AP difference includes the source detector's starting performance.

F changes ordering more strongly. Its AP relative to normal-support continuation changes by −0.031472 on PSM, −0.003391 on SWaT and +0.000303 on the ten SMD machines. On SWaT, F gains 0.015524 VUS-PR over Z. In eligible SMD, F exceeds native F by 0.046007 AP on average (eight gains, two losses), yet loses 0.025314 ROC-AUC. Project initialization falls below the no-project F control in macro AP by 0.004029 despite a positive median paired difference. These endpoint comparisons include the inherited official initialization and the specified adaptation rules. [Parameter updates and source-function drift](endpoints.csv)

### Local supervision and mechanistic scope

Source SELECT picks step 240. For local weak evidence the mean paired gap reaches 0.715425, whereas the deployed weak gap reaches 0.023791. The corresponding local lag and deployed lag gaps are 0.003958 and 0.000391. The clean score correction has mean square 0.001239 on source SELECT. [Source learning curves](source_select.json)

On all 96 new simulated records, history selection includes every known driver-to-follower edge at its generating lag. Comparing relative shifts with tapered equal-energy common shifts, AUC on those known edges is 1.0 at lag 1 and lag 4 for both widths. At lag 8 it reverses to 0.0508 and 0.0156. The deployed score gives AUC 0.5781–0.6445 against the matched edit and 0.3945–0.5273 against clean. Weak-pulse AUC is 0.4727–0.4922 against its matched common perturbation and 0.5000–0.5195 against clean. The self-alternation AUC against its smooth energy match ranges from 0.4805 to 0.5078. Known edge identities are evaluator information. Improvement in one edit comparison does not establish detection of that change on otherwise clean records. [All cases and comparisons](probe_summary.csv)

Suppressing incoming cross-edge embeddings in the same weights changes public AP very little. Complete minus suppressed is −0.000505 for PSM, +0.000041 for SWaT and −0.000080 for SMD. This isolates the deployed evidence contribution while keeping original source learning, historical variable attention and the remaining local terms active.

Retaining the history-conditioned FRFT order offset gives +0.014833 AP on PSM and +0.000321 on SWaT relative to its same-weight removal. PSM gains VUS-PR and gives up 0.001000 ROC-AUC. SWaT gains ROC-AUC and gives up 0.001368 VUS-PR. This is a development-domain intervention without retraining. Its comparison leaves the native input-dependent order and all other history paths active.

### Completion and cost

The shared source head was fitted once. All 30 U endpoints used 2,000 updates. The 12 eligible tasks each supplied three 240-step endpoints (F, normal support, and no-project F). The three comparisons completed on December 2, ahead of the planned December 4–8 formal matrix. The next manuscript and advisor dates remain unchanged.

New work used 6.197825 A40 process-hours, including startup, checks, compact fitting while assigned a GPU and the order ablation. Cumulative use is 16.407344 of 24 hours, leaving 7.592656. CPU evaluation used 986.3 worker-seconds. The source head training took 115.2 seconds inside the process. Peak allocated GPU memory was 682,454,016 bytes. The host retains weights and score banks. Recomputed AP and ROC-AUC agreed with the independent calculation within 5e-16. VUS uses the frozen project implementation. Production variance shards checked direct B1 outputs at prespecified locations, with maximum absolute discrepancy 0.00000763 and no serial fallback. These checks cover sampled windows. [Measured cost](cost.json) · [Variance shard checks](variance.csv) · [Bank manifest](banks.csv)

The bounded head addressed a specific scoring failure. A useful general detector for weak and lagged anomalies under mixed target learning remains unestablished. The differences are conditional on one development seed, a shared source fit and the published support eligibility.
