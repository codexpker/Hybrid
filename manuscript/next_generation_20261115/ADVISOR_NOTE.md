# Advisor review note

*History-conditioned TimeRadar · Frozen three-group study · 1 December 2026*

| Claim | Evidence | Remaining gap |
|:--|:--|:--|
| Observed history can improve detection in a given domain. | On the public common grid, full minus constant-history AP is +0.0177 on SWaT, −0.0111 on PSM and −0.0011 on SMD. The own-variable control is lower by 0.0171 and 0.0101 on PSM and SWaT. | The variable control simultaneously removes historical variable mixing and cross-channel K/V access. SMD public and isolated results differ. |
| The proposed source objective and multiscale combination improve the complete detector. | Full minus copy-only AP is −0.0063, +0.0005 and −0.0017 on PSM, SWaT and SMD. Fine scale alone has slightly higher AP on both tested domains. | Stable incremental value of either design choice remains unestablished. |
| Target-use procedures improve ranking. | U–Z AP differs by +0.0022, −0.0001 and −0.0004. F relative to normal support is +0.0404 on PSM, −0.0062 on SWaT and −0.0614 on eligible SMD. | F uses a single event per eligible task. SMD F claims apply to ten machines. No consistent adaptation gain is established. |
| Relative timing and weak changes provide specific evidence. | Relative versus common shift AUC is 0.4983. Weak versus equal-energy smooth AUC is 0.5586 on PSM and 0.4297 on SWaT. | Historical access shows no clear unique specificity in these probes. |

**Competitive gap.** Public AP is 0.4549 versus 0.5774 for LEFT on PSM and 0.4484 versus 0.4993 on SMD. On SWaT the full score has higher AP than official TimeRadar, lower AP than level deviation, and lower VUS-PR and VUS-ROC than LEFT. Source and target access, and offline versus causal availability, differ among external methods.

**Questions for review.** Does the combination of observed history and cross-variable access warrant a narrower method claim given the matched controls? Which unresolved part of the complete detector is critical to establishing the intended contribution: the source objective, the score, or the target-use mechanism? How should the conditional PSM few-shot benefit be weighed against the SMD and SWaT results?

All differences above are raw AP. The shared project seed and historical target exposure limit the breadth of the evidence. The finished review package supports an evaluation of method maturity. The central claim of a stable overall gain remains open.

[Three-group tables](../../docs/experiments/timeradar_history_formal/TABLES.md) · [Paired evidence](../../docs/experiments/timeradar_history_formal/paired_summary.csv)
