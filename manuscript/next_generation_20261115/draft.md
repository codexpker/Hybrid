# Lag-Aligned Fractional Fourier Representations for Multivariate Time-Series Anomaly Detection

## Abstract

Industrial multivariate anomaly detection requires separating weak deviations from ordinary variation in amplitude and response timing. We extend masked patch reconstruction with a receiver query over visible sender segments and integer sample lags. Candidates share a learned fractional Fourier coordinate within each patch and view. A range-restored residual ties the reconstruction head's input magnitude to the encoder reference. Against matched complete MMA, public detection improves on PSM and SMD on all four metrics in three seeds. On SMD mixed unlabeled adaptation exceeds matched source-only continuation on all four metrics in every seed. PSM loses average precision to that continuation, and SWaT exhibits metric trade-offs. A group-mean control supports a sender-specific contribution on SMD and in a persistent-violation contrast. After balancing the per-channel edits in a timing experiment, system discrimination is near chance, while a known-normal conditional reference retains timing separation. The measurements delimit the model's public and transfer gains and identify a remaining gap in selective detection of weak changes and short delays.

## 1. Introduction

A sensor can remain in its ordinary amplitude range when its response is out of phase with another variable. A common operating change can also move several variables together while preserving a normal response. Matching in a single coordinate can obscure small coherent deviations. In industrial transfer, acquiring target anomaly labels to correct these ambiguities is costly. Training on a mixed unlabeled interval can improve reconstruction of ordinary and abnormal patterns together, producing a detection effect distinct from the fit to source observations.

Complementary masked reconstruction asks a predictor to use context while withholding the value it reconstructs. We retain that property and let each receiver read the same view's lag-aligned multivariate observations. A fixed-weight intervention shows why the read needs an explicit interface to the reconstruction head. The original encoder norm is near 1, while direct addition increases the mean norm to 1.83–2.23 on a fixed SWaT normal panel across three archived operating points. Restoring the encoder scale at the same weights changes the predictions. This shows that magnitude can bypass the original interface and motivates a matched training comparison with direct addition.

![Observed mean representation norms on 256 fixed SWaT normal SELECT windows. Each restored point uses the corresponding additive weights. The two adaptation snapshots used only reconstruction as the target term.](figures/range_c_motivation.svg)

We contribute a masked reconstruction detector with integer-lag alignment, shared trainable fractional coordinates, and range-restored receiver reading. We test the complete detector against matched MMA and separate mixed target exposure from matched continuation on the normal sources. Structural and fixed-input experiments assess detection gains and when those gains correspond to selective sensitivity to timing violations.

## 2. Related Work

MMA [@mma2024] uses complementary patch masking, an MLP-Mixer reconstruction backbone, and a patch contrastive objective. Our matched implementation retains its complete common-channel encoder, head and objective. The new read enters between the encoder and reconstruction head and uses lag-aligned cross-variable candidates. TFMAE [@tfmae2024] uses temporal window and frequency-amplitude masks in an adversarial contrastive detector. Here masking imposes a time-domain information boundary and frequency transformation expresses the legal sender slices within it.

CATCH [@catch2025] learns patch-specific channel interactions in a Fourier representation through a mask generator and channel-masked attention. We define candidates on the sample axis and compare those legal slices in a shared patch-conditioned fractional coordinate. TimeRadar [@timeradar2026] learns input-dependent fractional rotation before patching and complementary masking as part of a foundation detector. We transform visible slices after time-axis masking. LEFT [@left2026] uses frequency, time and multiscale tokens, with time–frequency cycle decoding. Our frequency bands contribute to a shared receiver read and one reconstruction. Trainable fractional transforms follow prior work [@trainablefrft2024]. The discrete basis and mode indexing use the open-source torch-frft implementation.

TimeRCD [@lan2026timercd] pretrains on synthetic annotated contextual discrepancies. DADA [@dada2025] learns adaptive bottlenecks and dual adversarial decoders. Our shared source stage uses normal data and direct masked reconstruction, and the second stage compares mixed-target exposure with source replay alone. TimesFM [@timesfm2024] provides a distinct example of foundation-model forecasting. Our detector operates directly on reconstruction.

TFCAD [@tfcad2027] uses wavelet features and a learned Granger graph to guide reconstruction. Our lags are prescribed in sample units, and attention expresses conditional selection under visibility. The publication record of DCFAD [@dcfad2026] confirms overlap in fractional transforms and cross-attention. Its full operator description could not be verified. We evaluate the combination of alignment, reading and range restoration. Fractional transforms, attention and norm rescaling are established operations.

## 3. Problem Formulation

Let $x_t\in\mathbb R^{J}$ denote the standardized observation at time $t$. The available window at endpoint $t$ is $X^{(t)}_{c,u}=x_{t-W+1+u,c}$ for channel $1\le c\le J$ and $0\le u<W$. A detector maps that arrived window to a scalar $S_\theta(X^{(t)})$. The two normal source domains supply fitting and held-out selection windows. Target use separates frozen source networks, mixed unlabeled interval learning, and few labeled support observations. The designated QUERY is reserved for evaluation. Target training-prefix scale statistics are a separate permission from updating weights or reading event labels.

## 4. Proposed Method

### 4.1 Complementary masked reconstruction

We use $W=192$, patch length $P=16$, and $M=W/P=12$ patches. For each draw, $m_{c,p}\in\{0,1\}$ marks exactly six hidden patches independently per channel, with $p=0,\ldots,M-1$. The two views use masks $m$ and $1-m$. Given a view mask $m^{(h)}$, its point visibility is $\nu^{(h)}_{c,u}=1-m^{(h)}_{c,\lfloor u/P\rfloor}$. Input to every encoder and candidate operation is $\nu^{(h)}\odot X^{(t)}$. The reconstruction at a position comes from its hidden view. Internal predictions support training and the score is published only at the window endpoint.

Each view's shared encoder is the complete MMA 16-to-64 patch projection followed by three common-channel patch/feature Mixer layers. The parameters are shared across variables and channel counts, without dataset or sensor identity parameters. Let $e_{c,p}$ be its 64-dimensional output at channel $c$ and patch $p$.

![Architecture of the proposed detector. Each view independently constructs its physically aligned, visible sender tokens. Complementary predictions are joined before reducing reconstruction evidence to the endpoint score.](figures/range_c_architecture.svg)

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

Source pretraining uses equal weights on normal TEP and HAI. Each seed first learns a common MMA warm start, followed by matched 4,000-step continuations. AdamW uses a source learning rate of $10^{-3}$, weight decay $10^{-4}$, and gradient norm clipping at 1. Z freezes the normal SOURCE SELECT checkpoint, selected at step 0 and every 200 steps on the balanced normal objective. Ties retain the earlier point.

For mixed unlabeled use, $L_U=L_T+\tfrac12L_{\mathrm{TEP}}+\tfrac12L_{\mathrm{HAI}}$. The target term is the same reconstruction objective on mixed U-FIT windows. Source-only S uses the identical source indices, masks, weights, and optimizer rule with the target term removed. Both use 2,000 steps and learning rate $10^{-4}$. N uses known-normal target FIT with the source replay retained. These permissions are distinct.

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

Table 1 reports absolute performance and separates source-trained, pretrained, and target-normal permissions. Frozen public comparisons use each method's archived preprocessing. TimeRadar and DADA use 100-point windows; TimeRCD uses 5,000 points and scores only once its window is available. LEFT uses 192-point windows, and PCA scores individual samples. CATCH has a separate common coverage axis. The [full public table](../../docs/experiments/lag_masked/range_restoration/u_repeats/tables/table1_original.md) and [coverage-intersection table](../../docs/experiments/lag_masked/range_restoration/u_repeats/tables/table1_CATCH_common.md) preserve permissions and availability by row.

<!-- BEGIN GENERATED public -->

<!-- TABLE PAGE -->

**Table 1a. Public detection by training permission.**

**Normal source training, original public axis**

| Data   | Method       | Units   | AP              | ROC-AUC         | VUS-PR          | VUS-ROC         |
|:-------|:-------------|:--------|:----------------|:----------------|:----------------|:----------------|
| PSM    | Complete MMA | 1       | 0.4424 ± 0.0036 | 0.6156 ± 0.0055 | 0.4789 ± 0.0038 | 0.6565 ± 0.0047 |
| PSM    | Proposed     | 1       | 0.4851 ± 0.0014 | 0.6527 ± 0.0033 | 0.5270 ± 0.0040 | 0.6957 ± 0.0026 |
| SMD    | Complete MMA | 28      | 0.4542 ± 0.0008 | 0.8403 ± 0.0005 | 0.4867 ± 0.0016 | 0.8962 ± 0.0004 |
| SMD    | Proposed     | 28      | 0.4774 ± 0.0027 | 0.8617 ± 0.0025 | 0.5177 ± 0.0036 | 0.9120 ± 0.0024 |
| SWaT   | Complete MMA | 1       | 0.7193 ± 0.0017 | 0.8176 ± 0.0017 | 0.5211 ± 0.0091 | 0.7101 ± 0.0076 |
| SWaT   | Proposed     | 1       | 0.7173 ± 0.0043 | 0.8176 ± 0.0061 | 0.4939 ± 0.0067 | 0.6770 ± 0.0078 |

**Frozen external pretraining, original public axis**

| Data   | Method    | Units   | AP     | ROC-AUC   | VUS-PR   | VUS-ROC   |
|:-------|:----------|:--------|:-------|:----------|:---------|:----------|
| PSM    | DADA      | 1       | 0.3966 | 0.6041    | 0.4405   | 0.6512    |
| PSM    | TimeRCD   | 1       | 0.3032 | 0.4765    | 0.3499   | 0.5323    |
| PSM    | TimeRadar | 1       | 0.4941 | 0.7147    | 0.4624   | 0.6541    |
| SMD    | DADA      | 28      | 0.4152 | 0.8503    | 0.4756   | 0.8987    |
| SMD    | TimeRCD   | 28      | 0.4740 | 0.8592    | 0.5169   | 0.9094    |
| SMD    | TimeRadar | 28      | 0.4450 | 0.8119    | 0.4674   | 0.8688    |
| SWaT   | DADA      | 1       | 0.5078 | 0.7993    | 0.4349   | 0.7648    |
| SWaT   | TimeRCD   | 1       | 0.2174 | 0.6765    | 0.2089   | 0.6409    |
| SWaT   | TimeRadar | 1       | 0.7342 | 0.8396    | 0.4755   | 0.6714    |

**Target-normal training, original public axis**

| Data   | Method   | Units   | AP     | ROC-AUC   | VUS-PR   | VUS-ROC   |
|:-------|:---------|:--------|:-------|:----------|:---------|:----------|
| PSM    | LEFT     | 1       | 0.5774 | 0.7754    | 0.5746   | 0.7849    |
| PSM    | PCA      | 1       | 0.5347 | 0.7920    | 0.5292   | 0.7657    |
| SMD    | LEFT     | 28      | 0.4993 | 0.8776    | 0.5426   | 0.9173    |
| SMD    | PCA      | 28      | 0.3729 | 0.7387    | 0.3761   | 0.8091    |
| SWaT   | LEFT     | 1       | 0.5439 | 0.8207    | 0.5347   | 0.8091    |
| SWaT   | PCA      | 1       | 0.7144 | 0.8118    | 0.3501   | 0.5455    |

<!-- TABLE PAGE -->

**Table 1b. CATCH common-axis comparison.**

**CATCH coverage intersection, separate public axis**

| Data   | Method   | Units   | Permission    | AP              | ROC-AUC         | VUS-PR          | VUS-ROC         |
|:-------|:---------|:--------|:--------------|:----------------|:----------------|:----------------|:----------------|
| PSM    | CATCH    | 1       | Target normal | 0.4373 ± 0.0084 | 0.6461 ± 0.0061 | 0.5276 ± 0.0087 | 0.6956 ± 0.0067 |
| PSM    | Proposed | 1       | Normal source | 0.4851 ± 0.0014 | 0.6527 ± 0.0033 | 0.5270 ± 0.0040 | 0.6957 ± 0.0026 |
| SMD    | CATCH    | 28      | Target normal | 0.4474          | 0.9107          | 0.5197          | 0.9384          |
| SMD    | Proposed | 28      | Normal source | 0.4774 ± 0.0027 | 0.8617 ± 0.0025 | 0.5177 ± 0.0036 | 0.9120 ± 0.0024 |
| SWaT   | CATCH    | 1       | Target normal | 0.1512          | 0.3442          | 0.1611          | 0.3622          |
| SWaT   | Proposed | 1       | Normal source | 0.7177 ± 0.0043 | 0.8181 ± 0.0060 | 0.4949 ± 0.0071 | 0.6777 ± 0.0079 |

<!-- END GENERATED public -->

On PSM and SMD the complete model improves all four metrics over matched complete MMA in each seed. AP means increase from 0.4424 to 0.4851 and from 0.4542 to 0.4774. SWaT exhibits costs in both VUS metrics in all three seeds. Official TimeRadar retains higher AP on PSM and SWaT. On SMD the proposed model's AP is slightly above frozen TimeRCD and below target-normal LEFT. These comparisons preserve each method's data permissions.

### 5.2 Same-model Z/U/F and matched source continuation

Table 2 reports target learning on the isolated QUERY. N and the few-shot comparisons use one paired seed. The accompanying figure compares target exposure against frozen and source-only settings.

<!-- BEGIN GENERATED adaptation -->

<!-- TABLE PAGE -->

**Table 2. Same-QUERY Z/S/U, three paired seeds.**

| Data   | Model    | Setting   | Units   | AP              | ROC-AUC         | VUS-PR          | VUS-ROC         |
|:-------|:---------|:----------|:--------|:----------------|:----------------|:----------------|:----------------|
| PSM    | MMA      | S         | 1       | 0.4328 ± 0.0060 | 0.6437 ± 0.0029 | 0.4748 ± 0.0052 | 0.6847 ± 0.0026 |
| PSM    | MMA      | U         | 1       | 0.4531 ± 0.0013 | 0.6695 ± 0.0022 | 0.4963 ± 0.0007 | 0.7119 ± 0.0023 |
| PSM    | MMA      | Z         | 1       | 0.4356 ± 0.0023 | 0.6454 ± 0.0047 | 0.4769 ± 0.0038 | 0.6859 ± 0.0037 |
| PSM    | Proposed | S         | 1       | 0.5023 ± 0.0045 | 0.6991 ± 0.0013 | 0.5473 ± 0.0107 | 0.7390 ± 0.0030 |
| PSM    | Proposed | U         | 1       | 0.4887 ± 0.0054 | 0.6948 ± 0.0075 | 0.5404 ± 0.0079 | 0.7378 ± 0.0074 |
| PSM    | Proposed | Z         | 1       | 0.4954 ± 0.0056 | 0.6926 ± 0.0020 | 0.5413 ± 0.0082 | 0.7332 ± 0.0030 |
| SMD    | MMA      | S         | 28      | 0.4995 ± 0.0022 | 0.8428 ± 0.0014 | 0.5289 ± 0.0025 | 0.8999 ± 0.0012 |
| SMD    | MMA      | U         | 28      | 0.5100 ± 0.0017 | 0.8526 ± 0.0014 | 0.5427 ± 0.0014 | 0.9072 ± 0.0005 |
| SMD    | MMA      | Z         | 28      | 0.4991 ± 0.0022 | 0.8429 ± 0.0006 | 0.5275 ± 0.0011 | 0.9000 ± 0.0005 |
| SMD    | Proposed | S         | 28      | 0.5137 ± 0.0022 | 0.8525 ± 0.0040 | 0.5463 ± 0.0026 | 0.9081 ± 0.0017 |
| SMD    | Proposed | U         | 28      | 0.5276 ± 0.0018 | 0.8678 ± 0.0012 | 0.5663 ± 0.0017 | 0.9176 ± 0.0020 |
| SMD    | Proposed | Z         | 28      | 0.5153 ± 0.0034 | 0.8509 ± 0.0030 | 0.5485 ± 0.0045 | 0.9072 ± 0.0014 |
| SWaT   | MMA      | S         | 1       | 0.7852 ± 0.0006 | 0.8493 ± 0.0011 | 0.6545 ± 0.0110 | 0.7889 ± 0.0139 |
| SWaT   | MMA      | U         | 1       | 0.7825 ± 0.0004 | 0.8481 ± 0.0005 | 0.6588 ± 0.0016 | 0.7939 ± 0.0021 |
| SWaT   | MMA      | Z         | 1       | 0.7861 ± 0.0021 | 0.8520 ± 0.0040 | 0.6586 ± 0.0090 | 0.7962 ± 0.0095 |
| SWaT   | Proposed | S         | 1       | 0.7846 ± 0.0033 | 0.8538 ± 0.0075 | 0.6419 ± 0.0018 | 0.7623 ± 0.0056 |
| SWaT   | Proposed | U         | 1       | 0.7849 ± 0.0038 | 0.8494 ± 0.0014 | 0.6452 ± 0.0063 | 0.7738 ± 0.0142 |
| SWaT   | Proposed | Z         | 1       | 0.7848 ± 0.0047 | 0.8543 ± 0.0085 | 0.6373 ± 0.0062 | 0.7599 ± 0.0083 |

**Few-shot cohort and known-normal diagnostic, seed 2025.**

| Data   | Setting        | Units   | AP     | ROC-AUC   | VUS-PR   | VUS-ROC   |
|:-------|:---------------|:--------|:-------|:----------|:---------|:----------|
| PSM    | F              | 1       | 0.5198 | 0.7177    | 0.5603   | 0.7549    |
| PSM    | S              | 1       | 0.5010 | 0.7006    | 0.5484   | 0.7416    |
| PSM    | U              | 1       | 0.4947 | 0.7034    | 0.5481   | 0.7462    |
| PSM    | Z              | 1       | 0.4894 | 0.6907    | 0.5380   | 0.7330    |
| PSM    | Normal support | 1       | 0.4876 | 0.6925    | 0.5321   | 0.7334    |
| PSM    | Random-init F  | 1       | 0.4517 | 0.6606    | 0.4543   | 0.6661    |
| SMD    | F              | 10      | 0.5845 | 0.8545    | 0.5855   | 0.9028    |
| SMD    | S              | 10      | 0.5572 | 0.8337    | 0.5660   | 0.8975    |
| SMD    | U              | 10      | 0.5783 | 0.8485    | 0.5912   | 0.9076    |
| SMD    | Z              | 10      | 0.5588 | 0.8349    | 0.5680   | 0.8988    |
| SMD    | Normal support | 10      | 0.5583 | 0.8435    | 0.5678   | 0.9021    |
| SMD    | Random-init F  | 10      | 0.5260 | 0.8374    | 0.4971   | 0.8790    |
| SWaT   | F              | 1       | 0.7742 | 0.8409    | 0.5752   | 0.7155    |
| SWaT   | N              | 1       | 0.7806 | 0.8480    | 0.6374   | 0.7594    |
| SWaT   | S              | 1       | 0.7857 | 0.8512    | 0.6439   | 0.7609    |
| SWaT   | U              | 1       | 0.7873 | 0.8478    | 0.6406   | 0.7600    |
| SWaT   | Z              | 1       | 0.7882 | 0.8537    | 0.6438   | 0.7618    |
| SWaT   | Normal support | 1       | 0.7888 | 0.8499    | 0.6347   | 0.7465    |
| SWaT   | Random-init F  | 1       | 0.8165 | 0.8756    | 0.6220   | 0.7682    |

<!-- END GENERATED adaptation -->

![Paired QUERY AP effects. Error bars show sample standard deviations across training seeds.](figures/range_c_adaptation.svg)

On SMD the proposed U improves all four macro metrics against its own Z and S and against MMA U in every seed. The mean AP gains are +0.0123, +0.0139 and +0.0176, respectively. Relative to S, eighteen devices improve after averaging paired differences over seeds, ten decline and the median difference is +0.0081. Subtracting MMA's U−S effect from the proposed U−S effect leaves +0.0034 AP. One seed has a negative VUS-ROC interaction.

On PSM the proposed U exceeds MMA U by 0.0356 AP, while it loses to its own S on AP in each seed. SWaT mean AP is approximately unchanged relative to Z and S. Its VUS metrics remain below MMA U in every seed. All four contrasts, each device and seed spread are available in the [paired table](../../docs/experiments/lag_masked/range_restoration/u_repeats/tables/table2_original_effects.md) and [device distribution](../../docs/experiments/lag_masked/range_restoration/u_repeats/tables/table2_original_effects_device_distribution.md).

SMD's event F improves macro AP against normal support by 0.0262, with three increases, six decreases and one tie. The maximum device accounts for 55.5% of the positive sum. Source initialization improves 0.0585 AP against its own matched random-init F, with eight increases. The effects answer separate questions. PSM shows positive few-shot comparisons and SWaT shows negative ones. All refer to one training seed. The [full few-shot and qualified-cohort table](../../docs/experiments/lag_masked/range_restoration/u_repeats/tables/table2_query_seed2025.md) provides the same-axis references and the SWaT N diagnosis.

### 5.3 Matched structure and mechanisms

Table 3 uses source-matched controls with C denoting the full model. Time and Fourier controls fix the fractional order at zero or one. The self control excludes other channels from the order context and candidate access. Zero-lag keeps the temporal encoder and restricts candidates to lag zero. The group-mean control preserves Q/K and attention mass for each legal lag/visibility group, replacing values by their group average. It retains the multivariate set and group selection while removing receiver-specific weighting of different senders inside the same group. Each control uses a matched warm start and source budget.

<!-- BEGIN GENERATED structure -->

<!-- TABLE PAGE -->

**Table 3. Source-matched structural controls and system mechanism checks.**

| Data   | Source-matched contrast   | AP               | ROC-AUC          | VUS-PR           | VUS-ROC          |
|:-------|:--------------------------|:-----------------|:-----------------|:-----------------|:-----------------|
| PSM    | C − MMA                   | 0.0427 ± 0.0022  | 0.0371 ± 0.0063  | 0.0481 ± 0.0042  | 0.0392 ± 0.0058  |
| PSM    | C − add                   | 0.0090 ± 0.0080  | 0.0039 ± 0.0007  | 0.0049 ± 0.0091  | 0.0026 ± 0.0012  |
| PSM    | C − time                  | 0.0051 ± 0.0121  | 0.0031 ± 0.0087  | 0.0067 ± 0.0170  | 0.0032 ± 0.0090  |
| PSM    | C − Fourier               | 0.0041 ± 0.0016  | 0.0060 ± 0.0048  | 0.0051 ± 0.0021  | 0.0059 ± 0.0044  |
| PSM    | C − self                  | 0.0390 ± 0.0032  | 0.0346 ± 0.0074  | 0.0453 ± 0.0043  | 0.0373 ± 0.0069  |
| PSM    | C − lag 0                 | 0.0019 ± 0.0055  | -0.0006 ± 0.0039 | 0.0067 ± 0.0021  | 0.0015 ± 0.0045  |
| SMD    | C − MMA                   | 0.0232 ± 0.0021  | 0.0214 ± 0.0021  | 0.0311 ± 0.0046  | 0.0158 ± 0.0020  |
| SMD    | C − add                   | 0.0242 ± 0.0053  | 0.0009 ± 0.0044  | 0.0010 ± 0.0098  | 0.0056 ± 0.0054  |
| SMD    | C − time                  | 0.0094 ± 0.0012  | 0.0069 ± 0.0027  | 0.0170 ± 0.0046  | 0.0067 ± 0.0019  |
| SMD    | C − Fourier               | 0.0039 ± 0.0049  | 0.0042 ± 0.0017  | 0.0076 ± 0.0080  | 0.0040 ± 0.0021  |
| SMD    | C − self                  | 0.0227 ± 0.0021  | 0.0221 ± 0.0026  | 0.0321 ± 0.0051  | 0.0162 ± 0.0023  |
| SMD    | C − lag 0                 | 0.0082 ± 0.0043  | 0.0112 ± 0.0007  | 0.0180 ± 0.0084  | 0.0096 ± 0.0015  |
| SWaT   | C − MMA                   | -0.0021 ± 0.0037 | 0.0000 ± 0.0045  | -0.0271 ± 0.0155 | -0.0332 ± 0.0138 |
| SWaT   | C − add                   | 0.0077 ± 0.0033  | -0.0026 ± 0.0072 | 0.0540 ± 0.0116  | 0.0157 ± 0.0074  |
| SWaT   | C − time                  | -0.0077 ± 0.0037 | -0.0025 ± 0.0029 | -0.0037 ± 0.0074 | -0.0064 ± 0.0066 |
| SWaT   | C − Fourier               | -0.0025 ± 0.0072 | 0.0008 ± 0.0103  | -0.0073 ± 0.0057 | -0.0047 ± 0.0129 |
| SWaT   | C − self                  | -0.0012 ± 0.0040 | 0.0020 ± 0.0062  | -0.0139 ± 0.0093 | -0.0183 ± 0.0116 |
| SWaT   | C − lag 0                 | 0.0009 ± 0.0018  | 0.0028 ± 0.0076  | 0.0010 ± 0.0058  | 0.0025 ± 0.0052  |
| PSM    | C − group mean            | 0.0109 ± 0.0085  | 0.0153 ± 0.0097  | 0.0113 ± 0.0124  | 0.0139 ± 0.0094  |
| SMD    | C − group mean            | 0.0135 ± 0.0028  | 0.0113 ± 0.0038  | 0.0218 ± 0.0074  | 0.0089 ± 0.0036  |
| SWaT   | C − group mean            | -0.0031 ± 0.0033 | 0.0044 ± 0.0061  | -0.0054 ± 0.0109 | -0.0008 ± 0.0169 |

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

**Localization, reading and scoring.** In the receiver-hidden views of the clean records, the true candidate is legal in about 46–81% of views, varying by bank and lag. A history-only correlation diagnostic ranks the true pair first whenever it is both legal and estimable with at least sixteen jointly visible pre-patch samples in this generator. The trained weighted attention ranks it first in 0–3.3% of the same jointly comparable views. The linear-key contribution $q^\top K_e e_d/4$ is shared by all lags of sender $d$ and cancels in within-sender logit differences. Other token features can still distinguish lags. The read changes the receiver endpoint prediction by a mean absolute 0.043–0.054 across frozen seeds and banks. Per-channel interactions show small, mixed receiver effects after the unchanged score aggregation. [Paired intervals, condition strata and full decomposition](../../docs/experiments/lag_masked/range_restoration/propagation_timing/RESULTS.md)

The earlier fixed-embedding visibility test on the unbalanced inputs found +0.0353 and +0.0359 system AUC for the known-normal conditional predictor when the arrived peers were opened, with near-zero changes for the frozen detector. Its separate weak-change comparison stayed close to chance even for the conditional predictor. The balanced analysis above further isolates relative timing from marginal amplitude. [Visibility and weak-change controls](../../docs/experiments/lag_masked/range_restoration/receiver_visibility/DIAGNOSIS.md)

## 6. Discussion

The public and target evidence supports a shared lag-aligned reconstruction model with a range-restored interface under specified conditions. The repeated SMD mixed-target gain survives the matched source-only control. Its smaller interaction against MMA indicates that ordinary mixed target training also contributes without the added reading. PSM and SWaT delimit the transfer claim. The normal target diagnostic and the device concentration in F preclude a general conclusion that adaptation is uniformly helpful.

The order network and the lag candidates permit different representations and routing. Their impact is conditional on the data and available observations. The weak-change AUC near chance, small extra-delay effect, and separation of legitimate platforms from clean records constrain the interpretation. Attention patterns alone do not demonstrate delay selectivity. Public comparisons and existing generator banks have prior development exposure. A repeat from the same generator measures sampling stability within that model.

An independent receiver-conditioned control with all arrived peer observations retained SMD detection but gave no repeatable improvement in the unbalanced delay test. It also assigned greater relative evidence to legitimate platforms. Thus missing observations are one contributor to the mechanism gap. Learning a joint relationship and making its violation visible in the final score remain distinct requirements. The original C Z/U/F evidence retains its own model and information protocol. [Receiver-conditioned control](../../docs/experiments/lag_masked/range_restoration/receiver_visibility/RESULTS.md)

## 7. Conclusion

Lag-aligned fractional Fourier reading with range restoration improves matched public detection on PSM and SMD, and the SMD gain from mixed target exposure survives a source-only control across three seeds. The timing balance separates those empirical gains from mechanism selectivity. The learned score does not reliably distinguish lag violations after matching marginal edits, although legal history contains the generating relationship. More selective use of that relationship and robust detection of weak departures remain open.

## References

::: {#refs}
:::

## Appendix A. Reproducibility

The [method definition](../../docs/experiments/lag_masked/range_restoration/METHOD.md) and [masking and scoring contract](../../docs/experiments/lag_masked/PROTOCOL.md) give the full architecture and implementation settings. The [MMA vendor notice](../../src/hybrid_tsad/lag_masked/vendor/NOTICE.md) records the source release, MIT license and constructor differences. The fixed wrapper, lag read and range-restored interface are project code. External methods use their own pretrained or fitted assets. The [evidence archive](../../docs/experiments/lag_masked/range_restoration/u_repeats/RESULTS.md) includes exact axes, training permissions, per-seed and per-device contrasts, and results omitted from the compact tables. The [balanced experiment](../../docs/experiments/lag_masked/range_restoration/propagation_timing/RESULTS.md) provides the binding diagnostics and record-level reproduction commands.
