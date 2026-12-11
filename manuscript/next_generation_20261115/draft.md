# Lag-Aligned Fractional Fourier Representations for Multivariate Time-Series Anomaly Detection

## Abstract

Industrial multivariate anomaly detection requires separating weak deviations from ordinary variation in amplitude and response timing. We extend masked patch reconstruction with a receiver query over visible sender segments and integer sample lags. Candidates share a learned fractional Fourier coordinate within each patch and view. A range-restored residual ties the reconstruction head's input magnitude to the encoder reference. Against matched complete MMA, public detection improves on PSM and SMD on all four metrics in three seeds. On SMD mixed unlabeled adaptation exceeds matched source-only continuation on all four metrics in every seed. PSM loses average precision to that continuation, and SWaT exhibits metric trade-offs. With fixed event support on SMD, the proposed model exceeds complete MMA by 0.0499 AP across ten eligible devices. Adding event supervision to normal support improves mean AP by 0.0237, with gains concentrated in three devices. A group-mean control supports a sender-specific contribution on SMD and in a persistent-violation contrast. After balancing the per-channel edits in a timing experiment, system discrimination is near chance, while a known-normal conditional reference retains timing separation. The measurements delimit the model's public and transfer gains and identify a remaining gap in selective detection of weak changes and short delays.

## 1. Introduction

A sensor can remain in its ordinary amplitude range when its response is out of phase with another variable. A common operating change can also move several variables together while preserving a normal response. Matching in a single coordinate can obscure small coherent deviations. In industrial transfer, acquiring target anomaly labels to correct these ambiguities is costly. Training on a mixed unlabeled interval can improve reconstruction of ordinary and abnormal patterns together, producing a detection effect distinct from the fit to source observations.

Complementary masked reconstruction asks a predictor to use context while withholding the value it reconstructs. We retain that property and let each receiver read the same view's lag-aligned multivariate observations. A fixed-weight intervention shows why the read needs an explicit interface to the reconstruction head. The original encoder norm is near 1, while direct addition increases the mean norm to 1.83–2.23 on a fixed SWaT normal panel across three archived operating points. Restoring the encoder scale at the same weights changes the predictions. This shows that magnitude can bypass the original interface and motivates a matched training comparison with direct addition.

![Observed mean representation norms on 256 fixed SWaT normal SELECT windows. Each restored point uses the corresponding additive weights. The two adaptation snapshots used only reconstruction as the target term.](figures/range_c_motivation.svg)

We contribute a masked reconstruction detector with integer-lag alignment, shared trainable fractional coordinates, and range-restored receiver reading. We test the complete detector against matched MMA and separate mixed target exposure from matched continuation on the normal sources. Structural and fixed-input experiments assess detection gains and when those gains correspond to selective sensitivity to timing violations.

## 2. Related Work

MMA [@mma2024] uses complementary patch masking, an MLP-Mixer reconstruction backbone, and a patch contrastive objective. Our matched implementation retains its complete common-channel encoder, head and objective. The new read enters between the encoder and reconstruction head and uses lag-aligned cross-variable candidates. TFMAE [@tfmae2024] uses temporal window and frequency-amplitude masks in an adversarial contrastive detector. Here masking imposes a time-domain information boundary and frequency transformation expresses the legal sender slices within it.

TranAD [@tranad2022] uses self-conditioning and two-stage reconstruction. Anomaly Transformer [@anomalytransformer2022] scores association discrepancy alongside reconstruction. GDN [@gdn2021] learns sensor embeddings and a graph for forecasting. Our parameter sharing supports different channel counts, while visible sender slices and physical lags enter the reconstruction explicitly.

CATCH [@catch2025] learns patch-specific channel interactions in a Fourier representation through a mask generator and channel-masked attention. We define candidates on the sample axis and compare those legal slices in a shared patch-conditioned fractional coordinate. TimeRadar [@timeradar2026] learns input-dependent fractional rotation before patching and complementary masking as part of a foundation detector. We transform visible slices after time-axis masking. LEFT [@left2026] uses frequency, time and multiscale tokens, with time–frequency cycle decoding. Our frequency bands contribute to a shared receiver read and one reconstruction. Trainable fractional transforms follow prior work [@trainablefrft2024]. The discrete basis and mode indexing use the open-source torch-frft implementation.

TimeRCD [@lan2026timercd] pretrains on synthetic annotated contextual discrepancies. DADA [@dada2025] learns adaptive bottlenecks and dual adversarial decoders. Our shared source stage uses normal data and direct masked reconstruction, and the second stage compares mixed-target exposure with source replay alone. TimesFM [@timesfm2024] provides a distinct example of foundation-model forecasting. Our detector operates directly on reconstruction.

TFCAD [@tfcad2027] uses wavelet features and a learned Granger graph to guide reconstruction. Our lags are prescribed in sample units, and attention expresses conditional selection under visibility. The publication record of DCFAD [@dcfad2026] confirms overlap in fractional transforms and cross-attention. Its full operator description could not be verified. We evaluate the combination of alignment, reading and range restoration. Fractional transforms, attention and norm rescaling are established operations.

## 3. Problem Formulation

Let $x_t\in\mathbb R^{J}$ denote the standardized observation at time $t$. The available window at endpoint $t$ is $X^{(t)}_{c,u}=x_{t-W+1+u,c}$ for channel $1\le c\le J$ and $0\le u<W$. A detector maps that arrived window to a scalar $S_\theta(X^{(t)})$. The two normal source domains supply fitting and held-out selection windows. Target use separates frozen source networks, mixed unlabeled interval learning, and few labeled support observations. The designated QUERY is reserved for evaluation. Target training-prefix scale statistics are a separate permission from updating weights or reading event labels.

## 4. Proposed Method

### 4.1 Complementary masked reconstruction

We use $W=192$, patch length $P=16$, and $M=W/P=12$ patches. For each draw, $m_{c,p}\in\{0,1\}$ marks exactly six hidden patches independently per channel, with $p=0,\ldots,M-1$. The two views use masks $m$ and $1-m$. Given a view mask $m^{(h)}$, its point visibility is $\nu^{(h)}_{c,u}=1-m^{(h)}_{c,\lfloor u/P\rfloor}$. Input to every encoder and candidate operation is $\nu^{(h)}\odot X^{(t)}$. The reconstruction at a position comes from its hidden view. Internal predictions support training and the score is published only at the window endpoint.

Each view's shared encoder is the complete MMA 16-to-64 patch projection followed by three common-channel patch/feature Mixer layers. The parameters are shared across variables and channel counts, without dataset or sensor identity parameters. Let $e_{c,p}$ be its 64-dimensional output at channel $c$ and patch $p$.

![Architecture of the proposed detector. Schematic traces, coefficients and attention weights illustrate the operations. Each view independently constructs its physically aligned, visible sender tokens. Complementary predictions are joined before reducing reconstruction evidence to the endpoint score.](figures/range_c_architecture.svg)

### 4.2 A common fractional coordinate for physically aligned observations

To preserve physical timing, we align a sender at a lag in samples before changing coordinates. For patch $p$ and $\ell\in\mathcal L=\{0,1,2,4,8,16,32\}$, let $u_{p\ell j}=Pp+j-\ell$ for $0\le j<P$. The allowed pairs in view $h$ are
$$
\mathcal K_p^{(h)}=\{(d,\ell):1\le d\le J,\ \ell\in\mathcal L,\
0\le u_{p\ell 0},\ u_{p\ell,P-1}<W,\
\textstyle\sum_j\nu^{(h)}_{d,u_{p\ell j}}>0\}.
$$
Each legal candidate has values $z_{p,d,\ell,j}=\nu_{d,u_{p\ell j}}X_{d,u_{p\ell j}}$ and a complete visibility vector. We omit view superscripts below. Candidate lags remain discrete. A common trainable coordinate lets the detector represent patches between time and fixed Fourier axes while preserving comparability across senders.

The patch order is $\alpha_p=\operatorname{sigmoid}(\operatorname{MLP}(\operatorname{mean}_c e_{c,p}))$. In each view every candidate for a patch uses the same transform
$$
F_{\alpha_p}=E\operatorname{diag}(\exp(-i\pi\alpha_p n/2))E^\top,
$$
where $E$ and $n$ are the fixed discrete basis and mode indices. Real and imaginary coefficients are partitioned into four contiguous bands. This is a learnable family of representations, tested against matched time and Fourier controls.

A candidate token $t_{p,d,\ell,b}$ concatenates four real and four imaginary coefficients of band $b$, sixteen visibility entries, $\ell/32$, and the same-view sender encoding $e_{d,p}$. With band code $\beta_b$ and sixteen-dimensional affine maps $Q,K,V$, set
$$
q_{c,p,b}=Q(e_{c,p})+\beta_b,\quad
k_{p,d,\ell,b}=K(t_{p,d,\ell,b})+\beta_b,\quad
v_{p,d,\ell,b}=V(t_{p,d,\ell,b}).
$$
For receiver $c$, $a_{c,p,b,d,\ell}$ is the softmax of $q^\top k/4$ over $\mathcal K_p$. Let $\omega_{c,p}=\operatorname{softmax}(W_b e_{c,p}+b_b)$. The read is
$$
r_{c,p}=W_o\operatorname{concat}_{b=1}^{4}\left[
\omega_{c,p,b}\sum_{(d,\ell)\in\mathcal K_p}a_{c,p,b,d,\ell}v_{p,d,\ell,b}
\right].
$$
The no-bias map $W_o$ is initialized to zero. An empty allowed set gives zero read. The self-only, zero-lag and group-mean controls test which parts of the candidate flexibility contribute to detection.

### 4.3 Range-restored read and reconstruction

For each receiver and patch, the shared head takes
$$
v=e+r,\qquad h=v\sqrt{\frac{\|e\|_2^2+10^{-4}}{\|v\|_2^2+10^{-4}}}.
$$
This keeps the direction of $v$ while bounding its squared magnitude by $\|e\|^2+10^{-4}$. The numerator remains differentiable. With zero read the head receives $e$, and the matched additive baseline instead uses $v$ directly. The read can still change direction and the head can learn. Both controls use the same shared head and the original MMA architecture.

Write $X_{c,p}$ and $\widehat X_{c,p}$ for complete original and stitched predicted patches. Each position contributes once to $L_{\rm rec}=(JW)^{-1}\sum_{c,u}(X_{c,u}-\widehat X_{c,u})^2$. Let $\psi$ be the shared normalized patch projection and $z_{c,p,q}=\langle\psi(\widehat X_{c,p}),\psi(X_{c,q})\rangle/0.1$. The native contrastive objective uses the predicted patch index $p$ as its class axis:
$$
L_{\rm patch}=-\frac1{JM}\sum_{c,q}\log
\frac{\exp z_{c,q,q}}{\sum_{p=0}^{M-1}\exp z_{c,p,q}},
\qquad L=L_{\rm rec}+0.005 L_{\rm patch}.
$$
The objectives average over windows. Original hidden samples enter only after prediction, through the loss and the anomaly score.

### 4.4 From source learning to target use

Source pretraining uses equal weights on normal TEP and HAI. Each seed first learns a common MMA warm start, followed by matched 4,000-step continuations. AdamW uses a source learning rate of $10^{-3}$, weight decay $10^{-4}$, and gradient norm clipping at 1. Z freezes the normal checkpoint with the lowest balanced loss on held-out source normals, evaluated before the first update and every 200 steps thereafter. Ties retain the earlier point.

For mixed unlabeled use, $L_U=L_T+\tfrac12L_{\mathrm{TEP}}+\tfrac12L_{\mathrm{HAI}}$. The target term is the same reconstruction objective on mixed U-FIT windows. Source-only S uses the identical source indices, masks, weights, and optimizer rule with the target term removed. Both use 2,000 steps and learning rate $10^{-4}$. The archived N diagnostic updates on known-normal target FIT with source replay. To isolate initialization, we also train complete MMA and the proposed model only on known-normal target windows, once from random weights and once from the shared source checkpoint. Both use the same 2,000-step schedule and target batches. We select among step zero and the 200-step checkpoints using the native objective on an independent chronological normal validation interval. Both have zero source replay.

Few-shot F uses $L_F=L_{\mathrm{normal\ support}}+\tfrac12 L_\mathrm{TEP}+\tfrac12 L_\mathrm{HAI}+L_\mathrm{rank}$. For a support event window $X_i^+$ and matched normal $X_i^-$,
$$
L_{\mathrm{rank}}=\sum_i w_i\operatorname{softplus}\left(1+\frac{S_\theta(X_i^-)-S_\theta(X_i^+)}{a}\right).
$$
The eligible positive endpoints of the support event are partitioned chronologically into three strata with sizes $n_1,n_2,n_3$. Each step draws five positive endpoints per stratum and independent negative endpoints in the known-normal support. Pair $i$ with positive stratum $h$ uses $w_i=n_h/(5\sum_g n_g)$, preserving eligible event mass. The normal-source FIT score MAD defines $a$, with a $10^{-6}$ lower bound. Normal-support continuation omits the rank term. Random-init F retains support and replay permissions and uses its own source-normal scale. U and F independently start from Z. F and its controls use the fixed 240-step budget.

With five fixed complementary mask pairs, deployment averages the endpoint evidence
$$
S_\theta(X)=\tfrac15\sum_{j=1}^{5}\tfrac1J\sum_{c=1}^{J}
\left[|X_{c,191}-\widehat X^{(j)}_{c,191}|+
1-\cos\left(\psi(X_{c,176:192}),\psi(\widehat X^{(j)}_{c,176:192})\right)\right].
$$
The algebra and endpoint boundary are shared across Z, U, F and controls. The training panels are disjoint from scored QUERY windows. An evaluated block does not update its own deployed model.

## 5. Experiments

We report AP, ROC-AUC, VUS-PR and VUS-ROC [@vus2022; @tsbad2024] on PSM [@psm2021], SWaT [@swatdata] (the fixed 31-channel version), and SMD [@smd2019]. Public and Z/S/U panels use all 28 SMD devices with equal device weight within a seed. Replicate dispersion is sample standard deviation across three paired training seeds. Few-shot SMD and its Z/S/U comparisons use the same ten qualified devices. The remaining devices have insufficient support. The real targets and established mechanism banks have prior development exposure.

**Training permission and scale.** PSM and SWaT use archived standardization fit to their target-normal FIT plus SELECT prefixes, covering 132,481 and 495,000 samples respectively. Each SMD scaler fits the first 60% of its separate released training record. Frozen Z has source-trained weights with these target-normal scaling statistics. N uses known-normal target FIT for weight updates. U consumes the designated mixed unlabeled fit windows and normal source replay. F also uses the fixed labeled event and normal support. QUERY labels are used for retrospective evaluation. The full observed window arrives before scoring, and scores are assigned to its endpoint. [Scaling and support audit](../../docs/experiments/lag_masked/range_restoration/propagation_timing/sealed/scalers.json)

### 5.1 Complete methods on the public axis

Table 1 reports absolute performance and separates source-trained, pretrained, and target-normal permissions. Frozen public comparisons use each method's archived preprocessing. TimeRadar and DADA use 100-point windows; TimeRCD uses 5,000 points and scores only once its window is available. LEFT uses 192-point windows, and PCA scores individual samples. CATCH has a separate common coverage axis. The [full-precision public results](../../docs/experiments/lag_masked/range_restoration/paper_completion/tables/table1_long.csv) and [coverage-intersection table](../../docs/experiments/lag_masked/range_restoration/u_repeats/tables/table1_CATCH_common.md) preserve permissions and availability by row.

<!-- BEGIN GENERATED public -->

**Table 1. Public detection by training permission.**

**Frozen after shared normal-source training**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | Z         | Source           | <u>0.4424</u> | <u>0.6156</u> | <u>0.4789</u> | <u>0.6565</u> | **0.7193**    | **0.8176**     | **0.5211**    | **0.7101**     | <u>0.4542</u> | <u>0.8403</u> | <u>0.4867</u> | <u>0.8962</u> |
| Ours     | Z         | Source           | **0.4851**    | **0.6527**    | **0.5270**    | **0.6957**    | <u>0.7173</u> | **0.8176**     | <u>0.4939</u> | <u>0.6770</u>  | **0.4774**    | **0.8617**    | **0.5177**    | **0.9120**    |

**Frozen external checkpoints**

| Method    | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:----------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| DADA      | Frozen    | Released         | <u>0.3966</u> | <u>0.6041</u> | <u>0.4405</u> | <u>0.6512</u> | <u>0.5078</u> | <u>0.7993</u>  | <u>0.4349</u> | **0.7648**     | 0.4152        | <u>0.8503</u> | <u>0.4756</u> | <u>0.8987</u> |
| TimeRCD   | Frozen    | Released         | 0.3032        | 0.4765        | 0.3499        | 0.5323        | 0.2174        | 0.6765         | 0.2089        | 0.6409         | **0.4740**    | **0.8592**    | **0.5169**    | **0.9094**    |
| TimeRadar | Frozen    | Released         | **0.4941**    | **0.7147**    | **0.4624**    | **0.6541**    | **0.7342**    | **0.8396**     | **0.4755**    | <u>0.6714</u>  | <u>0.4450</u> | 0.8119        | 0.4674        | 0.8688        |

**External methods trained on target normals**

| Method              | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:--------------------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| LEFT                | Normal    | Random           | **0.5774**    | <u>0.7754</u> | **0.5746**    | **0.7849**    | <u>0.5439</u> | **0.8207**     | **0.5347**    | **0.8091**     | **0.4993**    | **0.8776**    | **0.5426**    | **0.9173**    |
| PCA                 | Normal    | n/a              | <u>0.5347</u> | **0.7920**    | <u>0.5292</u> | <u>0.7657</u> | **0.7144**    | <u>0.8118</u>  | <u>0.3501</u> | <u>0.5455</u>  | 0.3729        | 0.7387        | 0.3761        | 0.8091        |
| Anomaly Transformer | Normal    | Random           | 0.2808        | 0.4993        | 0.3067        | 0.5066        | 0.1225        | 0.4824         | 0.1193        | 0.4874         | 0.0515        | 0.5035        | 0.0662        | 0.5161        |
| GDN                 | Normal    | Random           | 0.4156        | 0.6868        | 0.4246        | 0.6610        | 0.1270        | 0.5257         | 0.1370        | 0.4610         | <u>0.4202</u> | <u>0.8204</u> | <u>0.4439</u> | <u>0.8643</u> |
| TranAD              | Normal    | Random           | 0.4592        | 0.5949        | 0.3858        | 0.5373        | 0.1191        | 0.5206         | 0.1431        | 0.4195         | 0.3962        | 0.7735        | 0.3300        | 0.8157        |

**CATCH coverage intersection**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| Ours     | Z         | Source           | **0.4851**    | **0.6527**    | <u>0.5270</u> | **0.6957**    | **0.7177**    | **0.8181**     | **0.4949**    | **0.6777**     | **0.4774**    | <u>0.8617</u> | <u>0.5177</u> | <u>0.9120</u> |
| CATCH    | Normal    | Random           | <u>0.4373</u> | <u>0.6461</u> | **0.5276**    | <u>0.6956</u> | <u>0.1512</u> | <u>0.3442</u>  | <u>0.1611</u> | <u>0.3622</u>  | <u>0.4474</u> | **0.9107**    | **0.5197**    | **0.9384**    |

**Target-only normal training**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | N         | Source           | 0.4504        | 0.6219        | 0.4915        | 0.6672        | 0.7156        | 0.8152         | **0.5288**    | **0.7193**     | 0.4548        | 0.8511        | <u>0.4894</u> | <u>0.9045</u> |
| MMA      | N         | Random           | <u>0.4879</u> | <u>0.6467</u> | <u>0.5249</u> | <u>0.6877</u> | <u>0.7371</u> | **0.8324**     | 0.5085        | <u>0.7028</u>  | 0.4417        | 0.8376        | 0.4643        | 0.8918        |
| Ours     | N         | Source           | 0.4670        | 0.6365        | 0.5129        | 0.6832        | 0.7147        | <u>0.8159</u>  | <u>0.5137</u> | 0.6975         | **0.4797**    | **0.8696**    | **0.5133**    | **0.9153**    |
| Ours     | N         | Random           | **0.4997**    | **0.6596**    | **0.5357**    | **0.6997**    | **0.7378**    | **0.8324**     | 0.5058        | 0.6970         | <u>0.4614</u> | <u>0.8525</u> | 0.4847        | 0.9025        |

Higher is better for all four metrics. MMA and Ours average three training repetitions. LEFT, Anomaly Transformer, GDN and TranAD have one run. PCA is deterministic and frozen external methods use their released weights. CATCH has three repetitions on PSM and one on each other dataset. The CATCH comparison uses its own intersection. SMD averages 28 devices within each repetition. Full-precision means, sample standard deviations, context and availability accompany the table. Bold and underline identify the best and second distinct displayed means within a panel.


<!-- END GENERATED public -->

On PSM and SMD the complete model improves all four metrics over matched complete MMA in each seed. AP means increase from 0.4424 to 0.4851 and from 0.4542 to 0.4774. SWaT exhibits costs in both VUS metrics in all three seeds. Official TimeRadar retains higher AP on PSM and SWaT. On SMD the proposed model's AP is slightly above frozen TimeRCD and below target-normal LEFT. These comparisons preserve each method's data permissions.

The three additional baselines use the authors' architectures with a fixed schedule for target-normal training and validation. GDN reaches AP 0.4156, 0.1270 and 0.4202 on PSM, SWaT and SMD; TranAD reaches 0.4592, 0.1191 and 0.3962. Anomaly Transformer scores points retrospectively at the end of each 100-point tile and reaches 0.2808, 0.1225 and 0.0515. The adapters retain the upstream objectives. Their bounded training schedules and the use of target-normal validation for scaling and selection limit comparisons to this protocol. Target-normal LEFT remains ahead of the frozen proposed model on PSM and SMD.

**Where the range advantage occurs.** Relative to official TimeRadar, mean VUS-PR increases by 0.0647, 0.0185 and 0.0503 on PSM, SWaT and SMD. The corresponding VUS-ROC changes are +0.0417, +0.0056 and +0.0433. On PSM and SWaT, point AP and ROC-AUC both favor TimeRadar. To interpret this difference we fixed event-duration bins before comparing the curves, kept all 71 PSM, 35 SWaT and 322 SMD event segments intersecting the public axis, and compared each event to its adjacent normal intervals. Averaging seeds within events, the active-versus-adjacent ranking probability increases by 0.0563 on PSM and falls by 0.0443 on SWaT. The equal-device SMD difference is −0.00003, despite its positive VUS change. Duration and phase matter. The 33 long SWaT events average −0.0627 while the two intermediate events average +0.2593. On SMD the first third of each event improves by +0.0257 when devices have equal weight. Sensor count is constant within each dataset, so these data do not isolate its effect. These comparisons use continuous scores and establish no operating threshold or time-to-alarm advantage. [Event definitions and complete records](../../docs/experiments/lag_masked/range_restoration/paper_completion/RESULTS.md)

![SWaT event at samples 498068–498510. Compared with TimeRadar, the proposed model improves active-versus-adjacent ranking probability by 0.6143. Shading marks the recorded event.](../../docs/experiments/lag_masked/range_restoration/paper_completion/events/case_SWAT_success.png)

![SWaT event at samples 667910–668521. The same comparison falls by 0.6761. Both examples are long events, selected by the preregistered extremes rule. Score percentiles use each method's entire public axis.](../../docs/experiments/lag_masked/range_restoration/paper_completion/events/case_SWAT_failure.png)

### 5.2 Same-model Z/U/F and matched source continuation

Table 2 asks whether a second training stage improves detection on the held-out target interval. The mixed-learning panel compares each model with its own frozen and source-continuation controls. The normal-training panel varies initialization while holding target-normal observations and training permissions fixed. The fixed-event panel compares event supervision with normal-support continuation and repeats training on the same support event. Each SMD comparison uses the same devices for both arms.

<!-- BEGIN GENERATED adaptation -->

**Table 2. Target learning on the isolated query interval.**

**Mixed target learning**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | Z         | Source           | 0.4356        | 0.6454        | 0.4769        | 0.6859        | **0.7861**    | 0.8520         | <u>0.6586</u> | **0.7962**     | 0.4991        | 0.8429        | 0.5275        | 0.9000        |
| MMA      | S         | Source           | 0.4328        | 0.6437        | 0.4748        | 0.6847        | <u>0.7852</u> | 0.8493         | 0.6545        | 0.7889         | 0.4995        | 0.8428        | 0.5289        | 0.8999        |
| MMA      | U         | Source           | 0.4531        | 0.6695        | 0.4963        | 0.7119        | 0.7825        | 0.8481         | **0.6588**    | <u>0.7939</u>  | 0.5100        | <u>0.8526</u> | 0.5427        | 0.9072        |
| Ours     | Z         | Source           | <u>0.4954</u> | 0.6926        | <u>0.5413</u> | 0.7332        | 0.7848        | **0.8543**     | 0.6373        | 0.7599         | <u>0.5153</u> | 0.8509        | <u>0.5485</u> | 0.9072        |
| Ours     | S         | Source           | **0.5023**    | **0.6991**    | **0.5473**    | **0.7390**    | 0.7846        | <u>0.8538</u>  | 0.6419        | 0.7623         | 0.5137        | 0.8525        | 0.5463        | <u>0.9081</u> |
| Ours     | U         | Source           | 0.4887        | <u>0.6948</u> | 0.5404        | <u>0.7378</u> | 0.7849        | 0.8494         | 0.6452        | 0.7738         | **0.5276**    | **0.8678**    | **0.5663**    | **0.9176**    |

**Target-only normal training**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | N         | Source           | 0.4590        | 0.6663        | 0.4994        | 0.7081        | 0.7818        | 0.8467         | **0.6559**    | 0.7875         | 0.5011        | 0.8474        | <u>0.5377</u> | <u>0.9047</u> |
| MMA      | N         | Random           | <u>0.5049</u> | <u>0.6934</u> | <u>0.5409</u> | <u>0.7309</u> | <u>0.8069</u> | **0.8718**     | <u>0.6517</u> | **0.8030**     | 0.4911        | 0.8389        | 0.5151        | 0.8958        |
| Ours     | N         | Source           | 0.4759        | 0.6795        | 0.5241        | 0.7223        | 0.7807        | 0.8493         | 0.6472        | 0.7707         | **0.5227**    | **0.8600**    | **0.5552**    | **0.9112**    |
| Ours     | N         | Random           | **0.5151**    | **0.7037**    | **0.5523**    | **0.7408**    | **0.8076**    | <u>0.8717</u>  | 0.6498        | <u>0.7976</u>  | <u>0.5088</u> | <u>0.8492</u> | 0.5344        | 0.9026        |

**Fixed-event support and matched references**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | Z         | Source           | 0.4356        | 0.6454        | 0.4769        | 0.6859        | 0.7861        | 0.8520         | <u>0.6586</u> | **0.7962**     | 0.5410        | 0.8354        | 0.5309        | 0.8932        |
| MMA      | S         | Source           | 0.4328        | 0.6437        | 0.4748        | 0.6847        | 0.7852        | 0.8493         | 0.6545        | 0.7889         | 0.5421        | 0.8349        | 0.5324        | 0.8927        |
| MMA      | U         | Source           | 0.4531        | 0.6695        | 0.4963        | 0.7119        | 0.7825        | 0.8481         | **0.6588**    | <u>0.7939</u>  | 0.5450        | 0.8342        | 0.5422        | 0.8952        |
| MMA      | Support   | Source           | 0.4629        | 0.6717        | 0.5041        | 0.7118        | 0.7845        | 0.8423         | 0.6373        | 0.7497         | 0.5380        | 0.8360        | 0.5267        | 0.8920        |
| MMA      | F         | Source           | **0.5532**    | **0.7352**    | **0.5969**    | **0.7739**    | 0.7774        | 0.8322         | 0.5319        | 0.6849         | 0.5329        | 0.8388        | 0.4947        | 0.8829        |
| MMA      | F         | Random           | 0.4545        | 0.6955        | 0.4674        | 0.6991        | <u>0.7884</u> | 0.8445         | 0.5435        | 0.6934         | 0.5152        | 0.8358        | 0.4745        | 0.8741        |
| Ours     | Z         | Source           | 0.4954        | 0.6926        | 0.5413        | 0.7332        | 0.7848        | <u>0.8543</u>  | 0.6373        | 0.7599         | 0.5588        | 0.8244        | 0.5638        | 0.8921        |
| Ours     | S         | Source           | 0.5023        | 0.6991        | 0.5473        | 0.7390        | 0.7846        | 0.8538         | 0.6419        | 0.7623         | 0.5579        | 0.8282        | 0.5647        | 0.8953        |
| Ours     | U         | Source           | 0.4887        | 0.6948        | 0.5404        | 0.7378        | 0.7849        | 0.8494         | 0.6452        | 0.7738         | <u>0.5766</u> | <u>0.8526</u> | **0.5917**    | **0.9095**    |
| Ours     | Support   | Source           | 0.4892        | 0.6931        | 0.5338        | 0.7337        | 0.7845        | 0.8477         | 0.5965        | 0.7238         | 0.5590        | 0.8426        | 0.5669        | 0.9006        |
| Ours     | F         | Source           | <u>0.5342</u> | <u>0.7327</u> | <u>0.5787</u> | <u>0.7701</u> | 0.7754        | 0.8390         | 0.5902        | 0.7151         | **0.5827**    | **0.8547**    | <u>0.5838</u> | <u>0.9008</u> |
| Ours     | F         | Random           | 0.4471        | 0.6602        | 0.4540        | 0.6706        | **0.8057**    | **0.8645**     | 0.5981        | 0.7555         | 0.5264        | 0.8337        | 0.4960        | 0.8766        |

Results average three matched training repetitions on the isolated query interval. Z, S and U use all 28 SMD devices in the mixed-learning panel and the same ten eligible devices as F in the fixed-event panel. Normal training uses all 28 devices, with identical target exposure for both initializations. The labeled support event stays fixed across repetitions. Sample standard deviations and device-level pairs accompany the table. Bold and underline identify the best and second distinct displayed means within a panel.


<!-- END GENERATED adaptation -->

![Paired QUERY AP effects. Error bars show sample standard deviations across training seeds.](figures/range_c_adaptation.svg)

On SMD the proposed U improves all four macro metrics against its own Z and S and against MMA U in every seed. The mean AP gains are +0.0123, +0.0139 and +0.0176, respectively. Relative to S, eighteen devices improve after averaging paired differences over seeds, ten decline and the median difference is +0.0081. Subtracting MMA's U−S effect from the proposed U−S effect leaves +0.0034 AP. One seed has a negative VUS-ROC interaction.

On PSM the proposed U exceeds MMA U by 0.0356 AP, while it loses to its own S on AP in each seed. SWaT mean AP is approximately unchanged relative to Z and S. Its VUS metrics remain below MMA U in every seed. All four contrasts, each device and seed spread are available in the [paired table](../../docs/experiments/lag_masked/range_restoration/u_repeats/tables/table2_original_effects.md) and [device distribution](../../docs/experiments/lag_masked/range_restoration/u_repeats/tables/table2_original_effects_device_distribution.md).

The difference between F and normal-support continuation measures the effect of adding the event ranking objective. Comparing the two F initializations instead measures the effect of prior normal-source learning at fixed support and replay permissions. Both estimates are conditional on the selected support events.

<!-- BEGIN GENERATED target_repeats -->

**Does multi-source initialization help target-normal training?** With the subsequent normal training held fixed, source initialization changes public AP by -0.0328, -0.0231, +0.0183 on PSM, SWaT and SMD, respectively. Complete MMA shows the same signs (-0.0376, -0.0215, +0.0131). On SMD both models benefit on all four measures. On SWaT the proposed model loses point AP and ROC-AUC while gaining slightly on both range measures.

**What does the labeled event add?** On the same three datasets, the proposed model's AP changes by +0.0450, -0.0091, +0.0237 against normal-support continuation and by +0.0388, -0.0094, +0.0240 against its frozen model. Source-initialized F changes AP by +0.0872, -0.0302, +0.0564 against random-initialized F under identical support and replay permissions. On PSM the labeled event helps the proposed model, yet its final AP (0.5342) remains below complete MMA F (0.5532). On SWaT the event lowers all four measures against normal support.

On the ten eligible SMD devices, the proposed F exceeds MMA F in 9 cases (mean AP difference +0.0499, median +0.0276). The effect of adding event supervision within the proposed model is more concentrated: 3 devices gain, 6 lose and 1 is unchanged. The median change is -0.0005 and the largest positive device contributes 56.0% of the summed gains. All repetitions share the same support event within a device. [Four-metric paired estimates](../../docs/experiments/lag_masked/range_restoration/paper_completion/STATUS.md)

<!-- END GENERATED target_repeats -->

**External mixed-learning reference.** We recovered frozen and mixed-learning LEFT banks for all 28 SMD devices and both other targets. In the archived matched-index comparison (Appendix B), source-replay LEFT and the proposed U reach AP 0.5980 versus 0.4947 on PSM, 0.7861 versus 0.7873 on SWaT, and 0.5766 versus 0.5295 on SMD. LEFT uses width-specific source models, TEP+SMD sources for PSM/SWaT and TEP+HAI for SMD. Its native scores for a nonoverlapping W192 tile arrive at the end of that tile, up to 191 samples after an indexed point. The proposed model scores each trailing window endpoint. SMD additionally uses the coverage intersection because some LEFT tiles omit a final tail. These results establish an external adaptation reference with different training and availability permissions. [Exact time axes, source exposure and four metrics](../../docs/experiments/lag_masked/range_restoration/paper_completion/left/RESULTS.md)

### 5.3 Matched structure and mechanisms

Table 3 reports absolute scores for the full model and seven matched structures. Time and Fourier controls fix the fractional order at zero or one. The self control excludes other channels from the order context and candidate access. Zero-lag keeps the temporal encoder and restricts candidates to lag zero. The group-mean control preserves Q/K and attention mass for each legal lag/visibility group, replacing values by their group average. It retains the multivariate set and group selection while removing receiver-specific weighting of different senders inside the same group. Each control uses a matched warm start and source budget.

<!-- BEGIN GENERATED structure -->

**Table 3. Absolute performance of structural ablations.**

**Matched source training**

| Method   | Setting       | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:--------------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | Backbone      | MMA warm         | 0.4424        | 0.6156        | 0.4789        | 0.6565        | 0.7193        | <u>0.8176</u>  | **0.5211**    | **0.7101**     | 0.4542        | 0.8403        | 0.4867        | 0.8962        |
| Ours     | Additive read | MMA warm         | 0.4761        | 0.6488        | <u>0.5221</u> | 0.6931        | 0.7096        | **0.8202**     | 0.4400        | 0.6613         | 0.4531        | <u>0.8609</u> | <u>0.5168</u> | 0.9064        |
| Ours     | Time          | MMA warm         | 0.4799        | 0.6496        | 0.5204        | 0.6925        | **0.7250**    | **0.8202**     | 0.4976        | 0.6833         | 0.4680        | 0.8549        | 0.5007        | 0.9053        |
| Ours     | Fourier       | MMA warm         | 0.4810        | 0.6467        | 0.5219        | 0.6899        | 0.7198        | 0.8169         | 0.5012        | 0.6816         | <u>0.4734</u> | 0.8575        | 0.5101        | <u>0.9081</u> |
| Ours     | Self only     | MMA warm         | 0.4461        | 0.6181        | 0.4817        | 0.6584        | 0.7184        | 0.8156         | <u>0.5078</u> | <u>0.6953</u>  | 0.4547        | 0.8396        | 0.4857        | 0.8958        |
| Ours     | Zero lag      | MMA warm         | <u>0.4832</u> | **0.6533**    | 0.5204        | <u>0.6942</u> | 0.7164        | 0.8149         | 0.4929        | 0.6745         | 0.4692        | 0.8506        | 0.4997        | 0.9024        |
| Ours     | Group mean    | MMA warm         | 0.4742        | 0.6374        | 0.5158        | 0.6818        | <u>0.7203</u> | 0.8132         | 0.4994        | 0.6777         | 0.4639        | 0.8504        | 0.4960        | 0.9031        |
| Ours     | Full read     | MMA warm         | **0.4851**    | <u>0.6527</u> | **0.5270**    | **0.6957**    | 0.7173        | <u>0.8176</u>  | 0.4939        | 0.6770         | **0.4774**    | **0.8617**    | **0.5177**    | **0.9120**    |

All configurations use three matched source runs, the same warm initialization within a run and the same public time indices. SMD averages its 28 devices before averaging training repetitions. Full-precision means, sample standard deviations and paired contrasts accompany the table. Bold and underline identify the best and second distinct displayed means within a panel.


**Original fixed mechanism records**

| System comparison                      | Method     | AUC             |
|:---------------------------------------|:-----------|:----------------|
| Legitimate platform vs. clean          | MMA        | 0.8784 ± 0.0311 |
| Violation vs. legitimate platform      | MMA        | 0.4854 ± 0.0028 |
| Extra delay vs. legitimate propagation | MMA        | 0.6184 ± 0.0007 |
| Legitimate propagation vs. clean       | MMA        | 0.5557 ± 0.0034 |
| Eight-point weak change vs. clean      | MMA        | 0.5017 ± 0.0003 |
| Legitimate platform vs. clean          | Proposed   | 0.8847 ± 0.1071 |
| Violation vs. legitimate platform      | Proposed   | 0.5379 ± 0.0060 |
| Extra delay vs. legitimate propagation | Proposed   | 0.6174 ± 0.0024 |
| Legitimate propagation vs. clean       | Proposed   | 0.5570 ± 0.0040 |
| Eight-point weak change vs. clean      | Proposed   | 0.5013 ± 0.0005 |
| Legitimate platform vs. clean          | Group mean | 0.8986 ± 0.1231 |
| Violation vs. legitimate platform      | Group mean | 0.4843 ± 0.0198 |
| Extra delay vs. legitimate propagation | Group mean | 0.6171 ± 0.0017 |
| Legitimate propagation vs. clean       | Group mean | 0.5561 ± 0.0030 |
| Eight-point weak change vs. clean      | Group mean | 0.5017 ± 0.0001 |

<!-- END GENERATED structure -->

Range restoration improves AP over addition in all seeds and all three targets. The improvement does not extend to every metric. Across structural controls SMD exhibits the most consistent gains. Sender-specific binding shows positive four-metric public differences in SMD across seeds, and a positive public AP difference in PSM. SWaT AP favors the group-mean control. The independently trained group control and the earlier legal value-permutation intervention answer distinct questions. Neither establishes causal relationships.

The fixed platform contrast favors the proposed method over group-mean reading for persistent violations. Both models also distinguish legitimate platforms from clean records. The eight-point $0.35\sigma$ edit produces near-chance system results. The original pulse test changes the receiver endpoint by approximately 0.589 under normal propagation and 1.503 under additional delay. Even a mean absolute endpoint magnitude score gives AUC 0.6286 and 0.6185 on the two banks. That comparison alone does not identify timing sensitivity.

<!-- TABLE PAGE -->

**Balanced timing.** For each base trajectory, we pair the sender's early or late pulse with the receiver's early or late response, offset by the normal physical lag. EE and LL preserve alignment, while EL and LE perturb relative timing in opposite directions. EL and EE reproduce the original inputs. The two classes share each channel's complete edit multiset, which also matches their endpoint magnitude and energy multisets. We use 96 base records per bank, lag 4/8/16 and noise 0.04/0.4. All variants share normal background, noise, variable order and the five masks. The within-record interaction is
$$
D_{\rm rel}=\tfrac12(S_{\rm EL}+S_{\rm LE}-S_{\rm EE}-S_{\rm LL}).
$$
Intervals resample base records jointly across conditions. We normalize with the matched model and condition's independent clean score SD. An additive channel score has zero interaction even if its AUC differs slightly from 0.5.

<!-- BEGIN GENERATED timing -->

**Table 4. Balanced timing diagnostic.** Cells show original bank / same-process repeat. Learned rows average three frozen source seeds over six conditions. Local AUC uses known receiver identity. Scaled D is the mean interaction divided within condition by independent clean SD.

| Method                      | EL vs. EE       | LE vs. LL       | Balanced system   | Balanced local   | Scaled D              |
|:----------------------------|:----------------|:----------------|:------------------|:-----------------|:----------------------|
| MMA                         | 0.6246 / 0.6139 | 0.3751 / 0.3881 | 0.4999 / 0.5005   | 0.5000 / 0.5000  | -3.24e-09 / -1.13e-09 |
| Additive read               | 0.6248 / 0.6126 | 0.3742 / 0.3887 | 0.4996 / 0.5002   | 0.4994 / 0.4994  | -3.82e-04 / -4.05e-04 |
| Proposed                    | 0.6237 / 0.6109 | 0.3749 / 0.3899 | 0.4994 / 0.5002   | 0.4993 / 0.4995  | -1.18e-04 / -3.55e-05 |
| Fixed time                  | 0.6259 / 0.6158 | 0.3728 / 0.3855 | 0.4995 / 0.5002   | 0.4996 / 0.4997  | 3.08e-04 / 1.40e-04   |
| Fixed Fourier               | 0.6264 / 0.6135 | 0.3727 / 0.3874 | 0.4997 / 0.5001   | 0.4993 / 0.4995  | -5.77e-04 / -3.35e-04 |
| Self only                   | 0.6245 / 0.6135 | 0.3748 / 0.3883 | 0.4998 / 0.5005   | 0.5000 / 0.5000  | 7.22e-09 / -2.13e-09  |
| Zero lag                    | 0.6247 / 0.6107 | 0.3750 / 0.3906 | 0.4999 / 0.5002   | 0.4993 / 0.4994  | 2.15e-04 / 2.18e-04   |
| Group mean                  | 0.6227 / 0.6131 | 0.3762 / 0.3887 | 0.4997 / 0.5005   | 0.5003 / 0.5002  | 3.21e-04 / 1.54e-04   |
| Endpoint magnitude          | 0.6286 / 0.6185 | 0.3703 / 0.3848 | 0.4996 / 0.5008   | 0.5000 / 0.5000  | 0.00e+00 / 0.00e+00   |
| Normal conditional residual | 0.6728 / 0.6650 | 0.6738 / 0.6564 | 0.6728 / 0.6605   | 0.9502 / 0.9289  | 6.49e-01 / 6.14e-01   |

<!-- END GENERATED timing -->

The endpoint magnitude, complete MMA, and self-only controls give zero interaction up to floating-point tolerance in every record. For the proposed system, mean balance AUC is 0.4994 and 0.5002 and the average clean-normalized interactions are $-1.18\times10^{-4}$ and $-3.5\times10^{-5}$. Signs vary with lag and training seed. With the same balanced inputs, an all-channel endpoint conditional residual using the known normal generator reaches 0.6728 and 0.6605, with consistently positive interactions. Its known normal pairs and lag define a diagnostic predictor. These outcomes establish that useful timing information survives the balancing.

**Localization, reading and scoring.** In the receiver-hidden views of the clean records, the true candidate is legal in about 46–81% of views, varying by bank and lag. A history-only correlation diagnostic ranks the true pair first whenever it is both legal and estimable with at least sixteen jointly visible pre-patch samples in this generator. The original attention diagnostic used the full legal candidate pool. Restricting both rankers to exactly the same non-self, legal, estimable candidates gives mean top-one attention frequencies of 0%, 3.57% and 0% at lags 4, 8 and 16. With the sender fixed and the same estimability restriction on lags, these become 0%, 31.00% and 0%. Historical correlation places the true candidate first in every comparable case. [Common-candidate ranks and denominators](../../docs/experiments/lag_masked/range_restoration/paper_completion/localization.csv) The linear-key contribution $q^\top K_e e_d/4$ is shared by all lags of sender $d$ and cancels in within-sender logit differences. Other token features can still distinguish lags. The read changes the receiver endpoint prediction by a mean absolute 0.043–0.054 across frozen seeds and banks. Per-channel interactions show small, mixed receiver effects after the unchanged score aggregation. [Paired intervals, condition strata and full decomposition](../../docs/experiments/lag_masked/range_restoration/propagation_timing/RESULTS.md)

The earlier fixed-embedding visibility test on the unbalanced inputs found +0.0353 and +0.0359 system AUC for the known-normal conditional predictor when the arrived peers were opened, with near-zero changes for the frozen detector. Its separate weak-change comparison stayed close to chance even for the conditional predictor. The balanced analysis above further isolates relative timing from marginal amplitude. [Visibility and weak-change controls](../../docs/experiments/lag_masked/range_restoration/receiver_visibility/DIAGNOSIS.md)

## 6. Discussion

The public and target evidence supports a shared lag-aligned reconstruction model with a range-restored interface under specified conditions. The repeated SMD mixed-target gain survives the matched source-only control. Its smaller interaction against MMA indicates that ordinary mixed target training also contributes without the added reading. PSM and SWaT delimit the transfer claim. Changing the initialization while keeping target-normal training identical raises AP on SMD and lowers it on PSM and SWaT. Event supervision likewise has different effects across targets. On SMD the full detector exceeds MMA F on nine of ten devices, even though the addition of a labeled event improves only three devices over normal-support continuation. These comparisons distinguish the performance of the complete detector from the incremental value of supervision.

The order network and the lag candidates permit different representations and routing. Their impact is conditional on the data and available observations. The weak-change AUC near chance, small extra-delay effect, and separation of legitimate platforms from clean records constrain the interpretation. Attention patterns alone do not demonstrate delay selectivity. Public comparisons and existing generator banks have prior development exposure. A repeat from the same generator measures sampling stability within that model.

An independent receiver-conditioned control with all arrived peer observations retained SMD detection but gave no repeatable improvement in the unbalanced delay test. It also assigned greater relative evidence to legitimate platforms. Thus missing observations are one contributor to the mechanism gap. Learning a joint relationship and making its violation visible in the final score remain distinct requirements. The original C Z/U/F evidence retains its own model and information protocol. [Receiver-conditioned control](../../docs/experiments/lag_masked/range_restoration/receiver_visibility/RESULTS.md)

## 7. Conclusion

Lag-aligned fractional Fourier reading with range restoration improves matched public detection on PSM and SMD, and the SMD gain from mixed target exposure survives a source-only control across three seeds. Fixed-event training gives a further SMD advantage over complete MMA, with concentrated gains from the event itself. The balanced timing comparison separates these empirical gains from mechanism selectivity. The learned score does not reliably distinguish lag violations after matching marginal edits, although legal history contains the generating relationship. More selective use of that relationship and robust detection of weak departures remain open.

## References

::: {#refs}
:::

## Appendix A. Reproducibility

The [method definition](../../docs/experiments/lag_masked/range_restoration/METHOD.md) and [masking and scoring contract](../../docs/experiments/lag_masked/PROTOCOL.md) give the full architecture and implementation settings. The [MMA vendor notice](../../src/hybrid_tsad/lag_masked/vendor/NOTICE.md) records the source release, MIT license and constructor differences. The fixed wrapper, lag read and range-restored interface are project code. External methods use their own pretrained or fitted assets. The [evidence archive](../../docs/experiments/lag_masked/range_restoration/u_repeats/RESULTS.md) includes exact axes, training permissions, per-seed and per-device contrasts, and results omitted from the compact tables. The [balanced experiment](../../docs/experiments/lag_masked/range_restoration/propagation_timing/RESULTS.md) provides the binding diagnostics and record-level reproduction commands.


## Appendix B. Archived development runs and external transfer reference

The development run preserves the original support comparison. The main text uses matched repetitions for inference about training variability. The archived normal-with-replay control has a different training permission from target-only normal training. On PSM, event supervision increased the proposed model's AP by 0.0322 in the development run, while complete MMA F exceeded the proposed F by 0.0522. On the ten eligible SMD devices, the corresponding event increment was 0.0262, with three gains, six losses and one tie; one device supplied 55.5% of the positive sum.

<!-- BEGIN GENERATED archive_support -->

**Table B1. Development-run query results.**

**Fixed-event cohort**

| Method   | Setting    | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:-----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | F          | Source           | **0.5720**    | **0.7465**    | **0.6168**    | **0.7846**    | 0.7815        | 0.8347         | 0.5443        | 0.6978         | 0.5353        | 0.8422        | 0.4988        | 0.8847        |
| MMA      | S          | Source           | 0.4397        | 0.6463        | 0.4807        | 0.6874        | 0.7849        | 0.8484         | 0.6420        | 0.7732         | 0.5379        | 0.8329        | 0.5271        | 0.8910        |
| MMA      | U          | Source           | 0.4545        | 0.6718        | 0.4968        | 0.7141        | 0.7828        | 0.8478         | **0.6572**    | **0.7921**     | 0.5436        | 0.8321        | 0.5397        | 0.8945        |
| MMA      | Z          | Source           | 0.4331        | 0.6418        | 0.4731        | 0.6828        | 0.7854        | 0.8499         | 0.6487        | 0.7862         | 0.5383        | 0.8346        | 0.5268        | 0.8922        |
| MMA      | Support    | Source           | 0.4640        | 0.6715        | 0.5043        | 0.7120        | 0.7849        | 0.8424         | 0.6362        | 0.7469         | 0.5364        | 0.8363        | 0.5242        | 0.8920        |
| Ours     | F          | Source           | <u>0.5198</u> | <u>0.7177</u> | <u>0.5603</u> | <u>0.7549</u> | 0.7742        | 0.8409         | 0.5752        | 0.7155         | **0.5845**    | **0.8545**    | <u>0.5855</u> | <u>0.9028</u> |
| Ours     | S          | Source           | 0.5010        | 0.7006        | 0.5484        | 0.7416        | 0.7857        | 0.8512         | 0.6439        | 0.7609         | 0.5572        | 0.8337        | 0.5660        | 0.8975        |
| Ours     | U          | Source           | 0.4947        | 0.7034        | 0.5481        | 0.7462        | 0.7873        | 0.8478         | 0.6406        | 0.7600         | <u>0.5783</u> | <u>0.8485</u> | **0.5912**    | **0.9076**    |
| Ours     | Z          | Source           | 0.4894        | 0.6907        | 0.5380        | 0.7330        | 0.7882        | <u>0.8537</u>  | 0.6438        | 0.7618         | 0.5588        | 0.8349        | 0.5680        | 0.8988        |
| Ours     | Support    | Source           | 0.4876        | 0.6925        | 0.5321        | 0.7334        | <u>0.7888</u> | 0.8499         | 0.6347        | 0.7465         | 0.5583        | 0.8435        | 0.5678        | 0.9021        |
| Ours     | F          | Random           | 0.4517        | 0.6606        | 0.4543        | 0.6661        | **0.8165**    | **0.8756**     | 0.6220        | 0.7682         | 0.5260        | 0.8374        | 0.4971        | 0.8790        |
| MMA      | N + replay | Source           | —             | —             | —             | —             | 0.7836        | 0.8475         | <u>0.6558</u> | <u>0.7897</u>  | —             | —             | —             | —             |
| Ours     | N + replay | Source           | —             | —             | —             | —             | 0.7806        | 0.8480         | 0.6374        | 0.7594         | —             | —             | —             | —             |

One development repetition, with the original support events and ten eligible SMD devices. The normal training diagnostic with source replay is available on SWaT. Its permission differs from the target-only normal training in Table 2. Bold and underline identify the best and second distinct displayed means within a panel.


<!-- END GENERATED archive_support -->

LEFT's retrospective availability, width-specific source pools and exposure are detailed in Section 5.2. All entries below use the same time indices within each device.

<!-- BEGIN GENERATED archive_left -->

**Table B2. External adaptation on common query indices.**

**Common retrospective coverage**

| Method   | Setting    | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:-----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| LEFT     | Z          | Source           | 0.5048        | 0.7248        | 0.5162        | 0.7359        | **0.7914**    | 0.8423         | 0.6308        | 0.7341         | 0.5592        | 0.8740        | 0.6034        | 0.9162        |
| LEFT     | U only     | Source           | <u>0.5825</u> | **0.7698**    | <u>0.5901</u> | <u>0.7825</u> | 0.7800        | 0.8416         | 0.6329        | 0.7446         | <u>0.5722</u> | <u>0.8893</u> | <u>0.6185</u> | <u>0.9250</u> |
| LEFT     | U + replay | Source           | **0.5980**    | <u>0.7680</u> | **0.5975**    | **0.7832**    | 0.7862        | 0.8419         | 0.6339        | 0.7402         | **0.5766**    | **0.8967**    | **0.6231**    | **0.9283**    |
| MMA      | Z          | Source           | 0.4331        | 0.6418        | 0.4731        | 0.6828        | 0.7854        | 0.8499         | <u>0.6487</u> | <u>0.7862</u>  | 0.4982        | 0.8424        | 0.5276        | 0.8997        |
| MMA      | U          | Source           | 0.4545        | 0.6718        | 0.4968        | 0.7141        | 0.7828        | 0.8478         | **0.6572**    | **0.7921**     | 0.5093        | 0.8521        | 0.5434        | 0.9073        |
| MMA      | S          | Source           | 0.4397        | 0.6463        | 0.4807        | 0.6874        | 0.7849        | 0.8484         | 0.6420        | 0.7732         | 0.4985        | 0.8415        | 0.5279        | 0.8988        |
| Ours     | Z          | Source           | 0.4894        | 0.6907        | 0.5380        | 0.7330        | <u>0.7882</u> | **0.8537**     | 0.6438        | 0.7618         | 0.5124        | 0.8519        | 0.5456        | 0.9072        |
| Ours     | U          | Source           | 0.4947        | 0.7034        | 0.5481        | 0.7462        | 0.7873        | 0.8478         | 0.6406        | 0.7600         | 0.5295        | 0.8695        | 0.5689        | 0.9201        |
| Ours     | S          | Source           | 0.5010        | 0.7006        | 0.5484        | 0.7416        | 0.7857        | <u>0.8512</u>  | 0.6439        | 0.7609         | 0.5120        | 0.8525        | 0.5456        | 0.9081        |

One archived training repetition for each method. The time indices agree within each device. LEFT scores are retrospective by up to 191 samples and its width-specific networks have different source pools and exposures. SMD uses all 28 devices on the per-device intersection. Bold and underline identify the best and second distinct displayed means within a panel.


<!-- END GENERATED archive_left -->
