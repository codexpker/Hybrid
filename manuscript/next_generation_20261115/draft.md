# Learning Cross-Variable Deviation in History-Conditioned TimeRadar for Multivariate Anomaly Detection

## Abstract

A detector can reconstruct a multivariate sequence accurately while assigning similar scores to a coordinated process change and a disruption of relative timing. We study whether a reconstruction model can learn to distinguish these changes using normal source records and controlled edits. We condition the complex encoder of pretrained TimeRadar on a trainable representation of strictly past multivariate observations. We train the interaction on pairs of complementary timing edits for which the two classes contain exactly the same individual channel trajectories. At inference the detector measures a change in cross-channel products in this learned space together with native reconstruction disagreement. Frozen deployment, adaptation on unlabeled mixtures and adaptation with one labeled event share this detector. Their differences lie in which data can update the coordinate weights. On the common public grid, observed history changed AP relative to the capacity-matched constant-history detector by −0.0111 on PSM and +0.0177 on SWaT. Holding observed history and the readout fixed, adding the source representation objective changed AP by −0.0063 and +0.0005, respectively. Relative and common shifts produced almost indistinguishable score distributions in held-out source windows. Supervised adjustment improved PSM relative to normal support alone and reduced SWaT AP. The results separate a task-specific benefit of observed history from the unresolved value of the proposed representation supervision.

## 1. Introduction

Suppose that several sensors move together when a process changes operating state. Shifting part of the response slightly later can leave each sensor's individual range plausible while altering its relationship to the others. A detector that responds to the edit boundary or the magnitude of a disturbance could appear sensitive to the delay even if it has learned little about these relationships. We pair common and relative changes so that individual channel edits and their pooled energy balance exactly within each training quartet.

The method joins two roles for history. The current complex representation queries a multiscale memory of the preceding record before reconstruction. The same query and memory read define coordinates in which a discrepancy between present and past cross-variable products can be measured. This construction raises three empirical questions. Does the full score compete with a matched current-input detector and with established detectors? Do unlabeled target observations or a small labeled support set improve its ordering of anomalies? Does supervision on the constructed changes help distinguish them on held-out examples? We examine each question on its own information and evaluation axis.

## 2. Related work and attribution

TimeRadar supplies the pretrained order network, fractional transform, encoder, complementary copies and decoder used in our experiments. Its contextual deviation learning motivates the use of local departures in a rotated representation. In the pinned implementation the deviation statistic used to update the margin is detached, and the exponential moving average is updated outside autograd. Our quartet loss differentiates through the historical and current representations; it is a project objective. [TimeRadar](https://doi.org/10.1145/3770855.3818062) · [Pinned training code](https://github.com/mala-lab/TimeRadar/blob/4e06d0ad2bbe4c7e349c5a230fa5787d186e1eb2/exp/exp_anomaly_detection_timeradar.py#L79-L119)

TimesFM motivates encoding temporal patches while retaining variable identity. LEFT motivates interactions across resolutions and supplies a complete external detector for comparison. Our historical encoder, pooling, cross-attention and adaptation code are trained within this project. The full implementation calls the official TimeRadar backbone; its execution requires neither TimesFM weights nor a LEFT encoder. Frequency-patching methods such as CATCH and pretrained detectors such as DADA and TimeRCD provide additional comparisons where their outputs cover the same timestamps. Their training data and lookahead remain properties of the individual methods. [Component definitions and prior work](method_definition.md)

## 3. Model and learning problem

For each score time, take the current 100 points and the preceding 512 observations from the same record and role. The short source simulations supply 256 history points. Scale inputs with the established FIT statistics. The project history encoder embeds 32-point patches, includes past level and dispersion, and processes pooled sequences at resolutions of one, two and four patches. Causal attention within a variable precedes variable attention at each historical position. Let \(h_c\) be the average over scales of the final historical token of variable \(c\).

For copy \(m\), variable \(c\) and rotated patch \(p\), project the concatenated real and imaginary parts of the official representation and add \(h_c\) to obtain the query \(q_{mcp}\). Cross-attention against the multiscale memory returns \(r_{mcp}\). A learned complex projection of this read is added to the official representation before decoding. Define \(z_{mcp}=8\,\mathrm{normalize}(q_{mcp}+r_{mcp})\) and \(u_c=8\,\mathrm{normalize}(h_c)\), with normalization along the 64 feature coordinates. For \(C\ge2\) variables, the discrepancy at coordinate \(k\) is

\[
d_{mk}=\frac{\sum_{p=1}^{20}\sum_{a\ne b}
 (z_{mapk}z_{mbpk}-u_{ak}u_{bk})^2}{20C(C-1)} .
\]

The two products compare cross-sectional relationships in the same learned coordinate. Summing over distinct pairs admits an exact linear-in-\(C\) reduction for this statistic. Pooling across rotated patches yields a current-window measurement available at its final observation; it does not locate the change within the window. The products are symmetric in the two variables.

**Source training.** Each source batch contains 16 normal TEP and 16 normal SMD windows. Two windows, one per domain, also provide auxiliary supervision. Within each window we construct a smooth interior shift of 64 points in either direction, using a displacement of 2, 4 or 6 observations. Two edits shift all variables together. Two others use opposite signs for a fixed random partition and then reverse those signs. Let \(\Delta\) be the difference between the mean relative-edit and common-edit values of \(\mathrm{mean}_{m,k}d_{mk}\). Add the quartet-average \(0.1\,\mathrm{softplus}((0.1-\Delta)/0.1)\) to the original ten-copy reconstruction MSE. The copy term trains the history path, its complex injection and the decoder. The quartet term differentiates through the query and history read. All inherited encoder weights remain frozen. The earliest minimum of normal reconstruction MSE on SOURCE SELECT determines the checkpoint across steps 0, 40, …, 240. No real source anomaly labels are required.

**Detection and target use.** Let \(a,b\) be the source-FIT medians of native endpoint sample variance \(V\) and window-average deviation, respectively, each floored at \(10^{-6}\). Average \(d/b\) within each complementary half of the ten copies to obtain vectors \(t_1,t_2\), and set \(t=(t_1+t_2)/2\). The deployed score is

\[
S_\beta=\tfrac12[\log(1+V/a)+w^\top t],\qquad
w_k=\tfrac{0.5}{64}+0.5\,\mathrm{softmax}(\beta)_k .
\]

Frozen use (Z) sets \(\beta=0\). Unlabeled (U) and few-shot (F) use independently fit the 64 logits from that source endpoint. All feature-generating parameters and calibration scales remain fixed. Let \(C_\beta=\sum_k w_k\,\mathrm{SmoothL1}(t_{1k}-t_{2k},0)\) and \(A_\beta=(S_\beta-S_0)^2\). U minimizes mean target \(C_\beta\) plus mean normal source \(A_\beta\), using all 2,000 archived replay batches. Complement agreement supplies a self-supervised signal on mixed target inputs. F minimizes normal support \(C_\beta+A_\beta\) plus the existing time-stratified weighted pair loss \(\mathrm{softplus}(1-S_\mathrm{positive}+S_\mathrm{normal})\) for 240 steps. The agreement objective may also downweight coordinates sensitive to rare anomalies. [Exact objectives, initialization, operations and budgets](../../docs/experiments/timeradar_history_deviation/PROTOCOL.md)

## 4. Experimental design

We use PSM and SWaT with all 25 and 31 project variables, respectively, and one development seed. Both have historical development exposure. The source-trained weights and source calibration are shared across the targets. One capacity-matched control receives a constant zero history with the same shape. It learns its own source and target endpoints with the same budgets and new score. The history architecture trained with copy loss alone supplies the objective ablation; we recompute the new representation and score from its compatible archived weights. Previous detectors scored solely with \(V\) provide descriptive references. The earlier public SMD and qualified F results belong to that earlier model version. [Archived version and evidence](https://github.com/codexpker/Hybrid/blob/a46e078bd35bf38ed9bec67761a0513f6259ec3c/manuscript/next_generation_20261115/draft.md)

We use average precision (AP) as the primary ordering measure, alongside ROC-AUC, VUS-PR and VUS-ROC. Each new endpoint is evaluated at the existing legal points for its role. Public comparison with external detectors uses PSM [611, 87744) and SWaT [495611, 944856). Differences between Z, U and F use the isolated QUERY portions [23115, 87744) and [608634, 944856), respectively. Causal project scores are available at the indexed endpoint. Full-window LEFT and CATCH scores can use later values in their window. The external methods have their own target training and scaling permissions. The target QUERY labels enter the final evaluator after the weights and banks are sealed. Historical public development exposure still limits generalization claims.

F uses one eligible labeled event per task and a 512-point labeled normal block, with additional unlabeled past needed to build each exact numerical footprint. Normal-support continuation uses the same block and optimizer without the event ranking term. Official-start F inherits the original pretrained backbone and initial project history module, then receives source numerical calibration and the same target support. This isolates the effect of learned project source parameters under F. An F–U contrast also changes the target information and update objectives. The historical CAL permissions do not certify a normal false-positive budget.

## 5. Results

### 5.1 Public method comparison

| Detector | Use | PSM AP | PSM ROC-AUC | SWaT AP | SWaT ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Full model | Z | 0.454884 | 0.717942 | 0.738883 | 0.843418 |
| Matched TimeRadar, constant history | Z | 0.465988 | 0.715904 | 0.721198 | 0.833369 |
| Full structure, copy-only training | Z | 0.461209 | 0.718325 | 0.738428 | 0.843314 |
| Official TimeRadar V | archive | 0.494071 | 0.714661 | 0.734178 | 0.839639 |
| Archived native continuation, native V | archive | 0.492870 | 0.717044 | 0.722847 | 0.834580 |
| Archived history, native V | archive | 0.495524 | 0.719034 | 0.728971 | 0.838661 |
| LEFT | archive | 0.577412 | 0.775419 | 0.543882 | 0.820670 |
| CATCH | archive | 0.437276 | 0.646114 | NA | NA |
| PCA | archive | 0.534686 | 0.792039 | NA | NA |
| DADA | archive | 0.396643 | 0.604112 | 0.507774 | 0.799337 |
| TimeRCD | archive | 0.303209 | 0.476468 | 0.217393 | 0.676516 |
| Level deviation | archive | 0.439256 | 0.653728 | 0.744804 | 0.831599 |

| Detector | Use | PSM VUS-PR | PSM VUS-ROC | SWaT VUS-PR | SWaT VUS-ROC |
| --- | --- | --- | --- | --- | --- |
| Full model | Z | 0.452028 | 0.661059 | 0.484196 | 0.688350 |
| Matched TimeRadar, constant history | Z | 0.457956 | 0.664754 | 0.461070 | 0.664755 |
| Full structure, copy-only training | Z | 0.455337 | 0.661593 | 0.481668 | 0.687345 |
| Official TimeRadar V | archive | 0.462378 | 0.654056 | 0.475467 | 0.671378 |
| Archived native continuation, native V | archive | 0.469319 | 0.661607 | 0.461426 | 0.664574 |
| Archived history, native V | archive | 0.468786 | 0.658618 | 0.469702 | 0.672024 |
| LEFT | archive | 0.574606 | 0.784912 | 0.534722 | 0.809097 |
| CATCH | archive | 0.527617 | 0.695567 | NA | NA |
| PCA | archive | 0.529244 | 0.765728 | NA | NA |
| DADA | archive | 0.440513 | 0.651205 | 0.434901 | 0.764781 |
| TimeRCD | archive | 0.349912 | 0.532348 | 0.208880 | 0.640861 |
| Level deviation | archive | 0.448187 | 0.655545 | 0.464239 | 0.643780 |

On PSM, the historical input improves ROC-AUC slightly relative to constant history, alongside losses in AP and both VUS measures. PSM AP also falls below the official detector, complete LEFT and PCA. On SWaT, the historical input improves all four measures relative to constant history. SWaT AP exceeds official TimeRadar by 0.0047 and falls below level deviation by 0.0059. LEFT has lower SWaT AP but higher VUS-PR and VUS-ROC. The gaps depend on which feature of the ranking is evaluated. PSM CATCH averages its three archived seeds. LEFT and CATCH are target-normal-trained offline methods; DADA and TimeRCD use pretrained offline windows and distinct target-scaling protocols. Missing common-axis rows are marked NA. [Absolute results and per-row permissions](../../docs/experiments/timeradar_history_deviation/metrics.csv)

### 5.2 Frozen, unlabeled and few-shot deployment

| Detector | Use | PSM AP | PSM ROC-AUC | SWaT AP | SWaT ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Full model | Z | 0.429132 | 0.708229 | 0.795679 | 0.860100 |
| Full model | U | 0.431287 | 0.708288 | 0.795578 | 0.860032 |
| Full model | F | 0.481993 | 0.717593 | 0.789627 | 0.851662 |
| Full model | Normal support continuation | 0.441577 | 0.710152 | 0.795795 | 0.860244 |
| Matched TimeRadar, constant history | Z | 0.450093 | 0.703217 | 0.784657 | 0.850724 |
| Matched TimeRadar, constant history | U | 0.454409 | 0.704526 | 0.784468 | 0.850880 |
| Matched TimeRadar, constant history | F | 0.493405 | 0.709734 | 0.784899 | 0.849335 |
| Full structure, copy-only training | Z | 0.437392 | 0.708944 | 0.795132 | 0.859784 |
| Official start, initial history | F | 0.443327 | 0.697501 | 0.798107 | 0.850913 |

| Detector | Use | PSM VUS-PR | PSM VUS-ROC | SWaT VUS-PR | SWaT VUS-ROC |
| --- | --- | --- | --- | --- | --- |
| Full model | Z | 0.429092 | 0.633462 | 0.577987 | 0.715078 |
| Full model | U | 0.429945 | 0.633320 | 0.577253 | 0.714856 |
| Full model | F | 0.451409 | 0.642085 | 0.566477 | 0.704144 |
| Full model | Normal support continuation | 0.435280 | 0.634257 | 0.578165 | 0.715937 |
| Matched TimeRadar, constant history | Z | 0.436570 | 0.635180 | 0.556484 | 0.697209 |
| Matched TimeRadar, constant history | U | 0.438982 | 0.635831 | 0.556311 | 0.697359 |
| Matched TimeRadar, constant history | F | 0.456560 | 0.635434 | 0.547622 | 0.691032 |
| Full structure, copy-only training | Z | 0.433455 | 0.634618 | 0.574458 | 0.712904 |
| Official start, initial history | F | 0.434849 | 0.619963 | 0.605722 | 0.738753 |

Full-model U changes AP from Z by +0.002155 on PSM and −0.000100 on SWaT. The corresponding coordinate-weight distances from the uniform initialization are 0.0484 and 0.0531. The small ranking changes occur despite the full update budget. In F, adding the support event to normal-support continuation changes AP by +0.040415 on PSM and −0.006168 on SWaT. Using trained project parameters in place of the official-start history model changes F AP by +0.038666 on PSM and −0.008480 on SWaT. Across the two domains the effect of the learned source initialization has opposite signs under otherwise matched F. [Full precision and paired differences](../../docs/experiments/timeradar_history_deviation/TABLES.md#matched-differences)

### 5.3 Representation supervision and synthetic edit specificity

On the public axis the difference in AP between the full and copy-only representation at the same new scoring rule is −0.006325 (PSM) and +0.000455 (SWaT). Both newly trained source arms reach their lowest normal validation MSE at step 240. For the full model normal validation MSE falls from 1.001370 to 0.919716. Its raw representation prefers the split edit in only 4 of the 32 held-out quartets at the selected step. Under the final calibrated detector, 18 of 32 paired means favor the split edit, but the mean advantage is negative and the pooled discrimination is near chance.

| Model | Split vs clean AUC | Common vs clean AUC | Split vs common AUC | Paired score difference | Split wins / windows |
| --- | --- | --- | --- | --- | --- |
| Full model | 0.483398 | 0.482910 | 0.498291 | -0.000034 | 18/32 |
| Matched TimeRadar, constant history | 0.490723 | 0.489746 | 0.499756 | -0.000038 | 19/32 |
| Full structure, copy-only training | 0.481445 | 0.480469 | 0.499756 | -0.000041 | 15/32 |

The three AUC comparisons test different claims. Neither reliable detection against clean inputs nor reliable preference for relative over common changes was observed. The 32 windows constitute one fixed normal-source panel; the two directions per window reuse the same background. These data leave relative-timing specificity and weak-change detection unestablished. Source fitting used 0.208 A40-hours and frozen feature extraction used 8.900 A40-hours. Two million target score positions were evaluated. Total GPU allocation including startup and idle lanes is bounded by 9.449 A40-hours. [Probe data](../../docs/experiments/timeradar_history_deviation/probe.csv) · [Measurement boundaries](../../docs/experiments/timeradar_history_deviation/cost.json)

## 6. Discussion and limitations

A scheduled update, a nonzero gradient and a change in the decoder establish that a computation took place. Its detection value depends on what it ranks above what on the target. Comparing real and constant history tests the value of past observations while controlling the parameter allocation. Comparing copy-only and joint source training at the same new readout tests the learned representation under two training objectives. Neither contrast alone identifies which particular variable interaction or scale is responsible. The balanced synthetic edits test relative timing at a fixed perturbation family; they cannot establish physical causality or sensitivity to unlabelled real fault types.

## 7. Conclusion

The same history-conditioned TimeRadar parameters support frozen detection, unlabeled consistency adaptation and one-event supervised adjustment of the score metric. Observed history improved public and isolated frozen AP on SWaT and reduced it on PSM. The added representation objective contributed little on SWaT and lowered PSM AP relative to the copy-only representation at the new readout. The controlled test did not establish preferential detection of relative shifts. PSM benefited from its labeled event relative to its own frozen model, while the constant-history F comparator retained higher PSM AP. The evidence supports task-dependent effects of historical input and target supervision. Establishing a cross-target advantage of the learning objective and confirming the claimed temporal mechanism remain open.

## References

- He, H., Qiao, H., Chen, Y., Yi, K., and Pang, G. (2026). TimeRadar: A Domain-Rotatable Foundation Model for Time Series Anomaly Detection. KDD, 1602–1613. [Paper](https://doi.org/10.1145/3770855.3818062)
- Wang, D., Chen, T., Pang, G., Chen, C., Li, S., and Yin, H. (2026). LEFT: Learnable Fusion of Tri-view Tokens for Unsupervised Time Series Anomaly Detection. KDD, 4800–4811. [Paper](https://doi.org/10.1145/3770855.3818044)
- Google Research (2026). TimesFM 3.0: A Zero-Shot Foundation Model for Multivariate Forecasting. [Technical release](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/)
- Wu, X., Qiu, X., Li, Z., Wang, Y., Hu, J., Guo, C., Xiong, H., and Yang, B. (2025). CATCH: Channel-Aware Multivariate Time Series Anomaly Detection via Frequency Patching. ICLR. [Paper](https://arxiv.org/abs/2410.12261)
- Shentu, Q., Li, B., Zhao, K., Shu, Y., Rao, Z., Pan, L., Yang, B., and Guo, C. (2025). Towards a General Time Series Anomaly Detector with Adaptive Bottlenecks and Dual Adversarial Decoders. ICLR. [Paper](https://openreview.net/forum?id=aKcd7ImG5e)
- Lan, T., Le, H. D., Li, J., He, W., Wang, M., Liu, C., and Zhang, C. (2026). Towards Foundation Models for Zero-Shot Time Series Anomaly Detection: Leveraging Synthetic Data and Relative Context Discrepancy. ICML, 62494–62529. [Paper](https://proceedings.mlr.press/v306/lan26b.html)
- Paparrizos, J., Boniol, P., Palpanas, T., Tsay, R. S., Elmore, A. J., and Franklin, M. J. (2022). Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection. PVLDB 15(11), 2774–2787. [Paper](https://doi.org/10.14778/3551793.3551830)
- eBay. Pooled Server Metrics. [Source data](https://github.com/eBay/RANSynCoders)
- iTrust, SUTD. Secure Water Treatment dataset. [Source data](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat/)
- NetManAIOps. Server Machine Dataset. [Source data](https://github.com/NetManAIOps/OmniAnomaly)
- Rieth, C. A., Amsel, B. D., Tran, R., and Cook, M. A. (2017). Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation. [Harvard Dataverse](https://doi.org/10.7910/DVN/6C3JR1)
- ICS Dataset. HAI 21.03. [Source data](https://github.com/icsdataset/hai)
