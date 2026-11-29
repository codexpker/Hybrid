# TimeRadar history-context SMD28 result

Both 240-step source fits, all 56 frozen-Z banks and all 84 target-U fits and banks are complete.
The source fold uses normal TEP and HAI, with all SMD records excluded from project source learning.
The held-out record suffix and complete 612-point dependency are identical within each device.
All 28 devices are reported. Eligible AP denominator: 28.
The four metrics use equal-device means and sample SD across devices, with one project training seed.
Full precision and query bounds are in [the per-device result table](metrics.csv).

| Method or contrast | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | ---: | ---: | ---: | ---: |
| Native Z | 0.508680 ± 0.279915 | 0.823137 ± 0.143833 | 0.522723 ± 0.271470 | 0.876205 ± 0.120870 |
| History Z | 0.510073 ± 0.281870 | 0.824876 ± 0.144118 | 0.524997 ± 0.275229 | 0.877945 ± 0.118983 |
| C - Native U | 0.529291 ± 0.281158 | 0.852211 ± 0.130342 | 0.564969 ± 0.269530 | 0.904697 ± 0.103403 |
| A - History Joint U | 0.530701 ± 0.281602 | 0.853777 ± 0.133035 | 0.570570 ± 0.271565 | 0.905646 ± 0.103747 |
| B - History Frozen U | 0.527584 ± 0.281722 | 0.850863 ± 0.133841 | 0.560903 ± 0.271688 | 0.902626 ± 0.104276 |

Differences use per-device pairs. Parentheses give wins/ties/losses by strict numeric sign.
[Per-device contrasts](contrasts.csv) and [macro table including medians](macro.csv).

| Method or contrast | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | ---: | ---: | ---: | ---: |
| B-A | -0.003117 ± 0.022033 (14/0/14) | -0.002915 ± 0.014825 (11/0/17) | -0.009667 ± 0.052103 (12/0/16) | -0.003019 ± 0.012034 (12/0/16) |
| B-C | -0.001707 ± 0.007761 (11/0/17) | -0.001348 ± 0.007581 (13/0/15) | -0.004066 ± 0.010734 (10/1/17) | -0.002071 ± 0.005105 (11/1/16) |
| A-C | +0.001410 ± 0.026042 (15/0/13) | +0.001567 ± 0.017136 (17/0/11) | +0.005601 ± 0.054425 (16/0/12) | +0.000948 ± 0.014026 (16/0/12) |
| B-History Z | +0.017511 ± 0.055390 (19/0/9) | +0.025987 ± 0.049628 (23/0/5) | +0.035905 ± 0.076094 (20/0/8) | +0.024681 ± 0.047922 (22/0/6) |
| A-History Z | +0.020628 ± 0.067472 (16/0/12) | +0.028902 ± 0.056844 (22/0/6) | +0.045573 ± 0.105818 (18/0/10) | +0.027700 ± 0.053403 (21/0/7) |
| C-Native Z | +0.020611 ± 0.054524 (20/0/8) | +0.029073 ± 0.045123 (25/0/3) | +0.042246 ± 0.078070 (20/0/8) | +0.028492 ± 0.048449 (24/0/4) |

Native and history source checkpoints select steps 240 and 240, with normal SELECT copy losses 0.584828 and 0.575587. The source budget is 240 for both.

Source training 0.148, U training 45.547, Z scoring 3.226, and U scoring 5.288 A40 process-hours, total 54.210. Peak training allocation 537.80 MiB, peak scoring allocation 134.59 MiB.
Model and bank digests, indexed footprint checks, and durations are preserved in [training](training_manifest.csv), [scoring](bank_manifest.csv) and [metric](metric_review.json) receipts.
All B endpoints pass exact state hashes outside the decoder, with active frozen history and decoder movement.

F review finds 10/28 devices eligible under the complete-event and normal-block rules. Each eligible device has one complete event and 512 normal labeled points under the existing U-FIT role. Additional history and separate CAL/QUERY boundaries are in the [F eligibility table](F_support_eligibility.json). There are zero F fits.


## Joint interpretation across the three targets

| Target | B minus A AP | B minus matched Native U AP | B minus its same-axis History Z AP |
| --- | ---: | ---: | ---: |
| PSM | +0.034547 | +0.000997 | -0.014815 |
| SWaT | +0.003346 | +0.007291 | -0.027927 |
| SMD28 | -0.003117 | -0.001707 | +0.017511 |

The earlier PSM and SWaT targets use the TEP/SMD source fold and their
own QUERY axes. The SMD28 row uses the SMD-excluded TEP/HAI fold and
equal-device paired means. Keep these tasks separate rather than
pooling their scores. [Prior PSM/SWaT U scope results](../timeradar_history_frozen_u/RESULTS.md)

Freezing recovered a substantial part of PSM's joint-U AP loss, brought
a small AP gain with lower VUS on SWaT, and was slightly weaker than both
joint U and native U on all four SMD28 macro metrics. The SMD28 AP
contrast against A splits 14 wins and 14 losses. B improves its own
SMD28 source Z across the four macro metrics, with 19 AP wins and nine
losses. Native U improves its Z AP by 0.020611, and A improves its Z
AP by 0.020628. The adaptation gain is present in the matched controls
as well. Joint U has a small positive AP mean difference of 0.001410
versus native U, with paired SD 0.026042. One seed and the observed
spread limit any claim of a transferable history advantage.

Keep the TimeRadar history architecture and all three U controls.
Keep B as a dataset-dependent candidate. This fold supports net
SMD28 adaptation versus same-axis Z but provides no evidence for
adopting frozen history as a universal U rule or for incremental
macro benefit above native U on SMD28.

## Source budget and F recommendation

Keep the archived 240-step source budget for the next F comparison.
Both normal source SELECT minima occur at step 240. This does not
identify a source undertraining cause for the U ordering. Treat any
later budget study as a separately declared matched native/history
comparison with equal added updates, the same fold and same-axis Z.

The revised PSM and SWaT normal-support rules give 413 overlapping
normal endpoints per task. On SMD28 all 28 have an admissible normal
block, while 18 lack a qualifying complete positive U-FIT event.
The 10 eligible SMD devices each have one event of 126–1,215 labeled
points and 512 normal labeled points. The full 28-row eligibility
record identifies actual CAL/QUERY bounds and additional unlabeled
history reads. For the next F study, compare matched source endpoints
on the prequalified PSM, SWaT and 10 SMD supports. Present the other
18 as ineligible. F begins from the corresponding source-selected
checkpoint, independently of U. [PSM/SWaT support protocol](../timeradar_history_frozen_u/PROTOCOL.md#revised-f-support-eligibility)

The elapsed span from sealing the plan to finalized aggregation was
approximately 14 h 19 min. The worker-hour total above sums completed
training and scoring processes, including their setup, and reports
the overlapping recovery worker as a separate process. The discarded
first-step test on machine-1-6 and CPU reporting are outside that
completed-worker total. The one affected B endpoint was recovered from
its original source init by correcting only the numeric guard.
[Execution and recovery record](EXECUTION_NOTES.md)

The retained author run contains the 86 selected weights, resume states,
140 score banks, and training/scoring logs. The verified workstation
archive contains the 86 selected weights, 140 banks and receipts, and
the plan and fold contract. All members match the published manifests.
The per-device contrast and macro arithmetic were recomputed separately.
[Delivery and hash checks](delivery_audit.json)
