# Range-restored fractional lag reading for multivariate time-series anomaly detection

## Abstract

Multivariate anomaly detectors must distinguish unexpected deviations from ordinary variation in amplitude and response timing. We extend masked patch reconstruction with a read over visible, physically lag-aligned sender segments. A shared fractional Fourier coordinate permits comparison of candidate segments within the same view. Before reconstruction, a range-restored residual keeps the representation presented to the reconstruction head on the scale of the original encoder. Evaluation on PSM, SWaT, and SMD separates frozen detection, target learning, and controlled mechanism checks. Relative to a complete matched MMA baseline, public detection improves on PSM and SMD on all four metrics in three seeds. The normal-source-only continuation explains part of the final target-stage advantage. On SMD the ordinary mixed-target update exceeds this continuation on all four metrics in each seed. Effects on SWaT depend on the metric, and PSM AP is lower after mixed-target training than after the matched source-only continuation. Group-mean controls support a role for sender-specific value binding on SMD and selected conditions. The original weak changes and short additional delays remain unresolved at the system level.

## 1. Problem and motivation

A sensor's marginal amplitude can look normal when its response occurs at an unexpected lag or when it departs slightly from related channels. Time-domain matching can miss distributed changes, and choosing a single Fourier view may hide the transient structure that matters for reconstruction. Correlations across windows can also be driven by common regimes. A detector should first state what samples its predictor can observe, then distinguish improved prediction from improved anomaly ranking.

The proposed detector retains MMA's complementary masked reconstruction and learns to read the same view's lag-aligned multivariate observations. The addition changes the information available to the reconstruction head. A plain residual addition also changes the head's input magnitude, giving it another way to fit normal and abnormal windows. We study range restoration to hold that scale to the encoder reference while allowing the directions to change. A matched add-only arm separates this interface change from the whole readout. Mixed adaptation is compared against a continuation that receives precisely the same normal sources without the target term.

## 2. Related methods and implementation provenance

[MMA](https://www.vldb.org/pvldb/vol18/p798-qideng.pdf) uses complementary patch masking, an MLP-Mixer reconstruction backbone, and a patch contrastive objective. Our complete baseline uses its common-channel path. The added read enters between the encoder and reconstruction head and supplies lag-aligned cross-variable evidence. The project uses the MIT release pinned at [01ab368](https://github.com/richard-tang199/MMA/tree/01ab3687f620e04fd47dba2b8d2d6a345d237c47). The license, upstream hashes, and constructor differences are documented in the [vendor notice](../../src/hybrid_tsad/lag_masked/vendor/NOTICE.md). The mask plans, endpoint wrapper, and fractional lag reading are project code. The shared source program and endpoint score differ from the paper's benchmark workflow.

[CATCH](https://arxiv.org/abs/2410.12261) learns patch-specific channel interactions in a Fourier representation with a channel fusion module and masked attention. Our attention candidates are defined by original-coordinate sample lags within the observed view, then expressed in the same patch-conditioned fractional coordinate. [TimeRadar](https://arxiv.org/abs/2602.19068) uses learnable fractional rotation for time-frequency reconstruction in a foundation-model design. Here the fractional transform operates on visible lag slices before the shared head. The discrete basis and mode indexing come from [torch-frft](https://github.com/tunakasif/torch-frft) and trainable fractional transforms have prior treatment in [Koç et al.](https://doi.org/10.1109/LSP.2024.3372779).

[TFCAD](https://doi.org/10.1016/j.ipm.2026.105120) uses wavelet features and a learned Granger graph to guide reconstruction. Here the candidate lags are prescribed in sample units and grouped by actual visibility. The attention weights express conditional selection within the architecture. [DCFAD](https://doi.org/10.1145/3799682.3840774) is a related fractional-transform and cross-attention approach. The available public record establishes that overlap; a detailed operator comparison requires a verified full description. The claims below concern the measured combination of alignment, reading, and the range-restored interface. Fractional transforms, attention, and norm rescaling are established operations.

[TFMAE](https://zheng-kai.com/paper/icde_2024_fang.pdf) applies temporal window masking and frequency-amplitude masking with an adversarial contrastive criterion. Here masking defines the time-domain information boundary for a single reconstruction score, and the transform expresses each legal sender–lag slice within that boundary.

## 3. Method

### 3.1 Window, masking, and information boundary

For an endpoint $t$, let $X\in\mathbb R^{192\times C}$ contain the 192 most recently arrived samples. Each channel has twelve non-overlapping patches of sixteen samples. Each draw hides six patches independently per variable. Two complementary views cover every position. The hidden samples of the current view are set to zero in the original time coordinates before encoding. A reconstruction at a position comes from its hidden view. Internal positions can contribute to learning and conditioning, and only the score at $t$ is published.

Each view's shared encoder is the complete MMA 16-to-64 patch projection followed by three common-channel patch/feature Mixer layers. The parameters are shared across variables and channel counts, without dataset or sensor identity parameters. Let $e_{c,p}$ be its 64-dimensional output at channel $c$ and patch $p$.

![Figure 1. Complementary views, physical delay alignment, and range restoration in the C definition.](figures/range_c_architecture.png)

### 3.2 A common fractional coordinate for physically aligned observations

The measurement problem motivates two operations. First, a sender response at lag $\ell$ should be compared in the sample domain before any rotation. Second, related candidate segments should be compared in the same coordinate. For a patch with receiver coordinates $16p+j$, the sender candidate uses $16p+j-\ell$, with $j=0,\ldots,15$ and $\ell\in\{0,1,2,4,8,16,32\}$. A slice starting before the window is invalid. A fully hidden slice is also invalid. Other slices retain the visible samples, zeros at hidden points, and the complete 16-bit visibility vector.

The patch order is $\alpha_p=\operatorname{sigmoid}(\operatorname{MLP}(\operatorname{mean}_c e_{c,p}))$. In each view every candidate for a patch uses the same transform
$$
F_{\alpha_p}=E\operatorname{diag}(\exp(-i\pi\alpha_p n/2))E^\top,
$$
where $E$ and $n$ are the fixed discrete basis and mode indices. Real and imaginary coefficients are partitioned into four contiguous bands. This is a learnable family of representations, tested against matched time and Fourier controls.

A candidate token in each band concatenates the eight real and imaginary band features, sixteen visibility entries, $\ell/32$, and the sender's encoded context. Shared linear maps produce a sixteen-dimensional key and value. The receiver query is computed from $e_{c,p}$. Scaled dot-product attention normalizes over all legal sender–lag candidates within the band. A receiver-conditioned softmax weights the bands. Their weighted vectors are concatenated and projected by a zero-initialized output map to give $r_{c,p}$. With an empty legal set, the read is zero.

### 3.3 Range-restored read and reconstruction

For each receiver and patch, the shared head takes
$$
v=e+r,\qquad h=v\sqrt{\frac{\|e\|_2^2+10^{-4}}{\|v\|_2^2+10^{-4}}}.
$$
This keeps the direction of $v$ while bounding its squared magnitude by $\|e\|^2+10^{-4}$. The numerator remains differentiable. With zero read the head receives $e$, and the matched additive baseline instead uses $v$ directly. The read can still change direction and the head can learn. Both controls use the same shared head and the original MMA architecture.

Let $\psi$ be the shared normalized patch projection. The reconstruction loss $L_{\mathrm{rec}}$ is the mean squared error of the hidden-view reconstruction. The native $L_{\mathrm{patch}}$ classifies the matching reconstructed patch against the twelve reconstructed patches for each original query patch, using dot-product similarity at temperature 0.1 and the native normalization. This is the same class axis as the code. The window objective is $L=L_{\mathrm{rec}}+0.005L_{\mathrm{patch}}$. Original hidden samples are used in this objective and in scoring after prediction.

### 3.4 From source learning to target use

Source pretraining uses equal weights on normal TEP and HAI. Each seed first learns a common MMA warm start, followed by matched 4,000-step continuations. AdamW uses a source learning rate of $10^{-3}$, weight decay $10^{-4}$, and gradient norm clipping at 1. Z freezes the normal SOURCE SELECT checkpoint, selected at step 0 and every 200 steps on the balanced normal objective. Ties retain the earlier point.

For mixed unlabeled use, $L_U=L_T+\tfrac12L_{\mathrm{TEP}}+\tfrac12L_{\mathrm{HAI}}$. The target term is the same reconstruction objective on mixed U-FIT windows. Source-only S uses the identical source indices, masks, weights, and optimizer rule with the target term removed. Both use 2,000 steps and learning rate $10^{-4}$. N uses known-normal target FIT with the source replay retained. These permissions are distinct.

Few-shot F adds a rank loss to normal support reconstruction and source replay. For a support event window $X_i^+$ and matched normal $X_i^-$,
$$
L_{\mathrm{rank}}=\sum_i w_i\operatorname{softplus}\left(1+\frac{S_\theta(X_i^-)-S_\theta(X_i^+)}{a}\right).
$$
The normal-source FIT score MAD defines $a$, with a $10^{-6}$ lower bound. Normal-support continuation omits the rank term. The random-init F control retains support and replay permissions and uses its own source-normal scale. U and F independently start from Z. F and its controls use the fixed 240-step budget.

With five fixed complementary mask pairs, deployment averages the endpoint evidence
$$
S_\theta(X)=\tfrac15\sum_{j=1}^{5}\tfrac1C\sum_{c=1}^{C}
\left[|X_{c,191}-\widehat X^{(j)}_{c,191}|+
1-\cos\left(\psi(X_{c,176:192}),\psi(\widehat X^{(j)}_{c,176:192})\right)\right].
$$
The algebra and endpoint boundary are shared across Z, U, F and controls. The training panels are disjoint from scored QUERY windows. An evaluated block does not update its own deployed model.

## 4. Evaluation

We report AP, ROC-AUC, VUS-PR and VUS-ROC on PSM, fixed SWaT31, and SMD. SMD includes all 28 devices on public and Z/S/U panels; each metric is averaged equally across devices within a seed. Repeat uncertainty is the sample standard deviation across the three paired network seeds. Few-shot SMD uses the original ten qualified devices and its Z/S/U comparisons use the same cohort. The other eighteen devices retain insufficient-support status. Historical targets and mechanism banks have prior development exposure.

### 4.1 Complete methods on the public axis

Table 1 reports absolute performance and splits source, pretrained, and target-normal permissions. Project Z uses ordinary target preprocessing, including the archived target-normal scaling statistics. The CATCH coverage intersection has its own axis. Windows and score availability differ across external methods and are retained with each result in the [full public table](../../docs/experiments/lag_masked/range_restoration/u_repeats/tables/table1_original.md) and [coverage-intersection table](../../docs/experiments/lag_masked/range_restoration/u_repeats/tables/table1_CATCH_common.md).

<!-- BEGIN GENERATED public -->

**Normal source training, original public axis**

| Data   | Method                      | Units   | Permission             | AP              | ROC-AUC         | VUS-PR          | VUS-ROC         |
|:-------|:----------------------------|:--------|:-----------------------|:----------------|:----------------|:----------------|:----------------|
| PSM    | Complete MMA (A)            | 1       | Normal source training | 0.4424 ± 0.0036 | 0.6156 ± 0.0055 | 0.4789 ± 0.0038 | 0.6565 ± 0.0047 |
| PSM    | Range-restored detector (C) | 1       | Normal source training | 0.4851 ± 0.0014 | 0.6527 ± 0.0033 | 0.5270 ± 0.0040 | 0.6957 ± 0.0026 |
| SMD    | Complete MMA (A)            | 28      | Normal source training | 0.4542 ± 0.0008 | 0.8403 ± 0.0005 | 0.4867 ± 0.0016 | 0.8962 ± 0.0004 |
| SMD    | Range-restored detector (C) | 28      | Normal source training | 0.4774 ± 0.0027 | 0.8617 ± 0.0025 | 0.5177 ± 0.0036 | 0.9120 ± 0.0024 |
| SWaT   | Complete MMA (A)            | 1       | Normal source training | 0.7193 ± 0.0017 | 0.8176 ± 0.0017 | 0.5211 ± 0.0091 | 0.7101 ± 0.0076 |
| SWaT   | Range-restored detector (C) | 1       | Normal source training | 0.7173 ± 0.0043 | 0.8176 ± 0.0061 | 0.4939 ± 0.0067 | 0.6770 ± 0.0078 |

**Frozen external pretraining, original public axis**

| Data   | Method    | Units   | Permission                  | AP     | ROC-AUC   | VUS-PR   | VUS-ROC   |
|:-------|:----------|:--------|:----------------------------|:-------|:----------|:---------|:----------|
| PSM    | DADA      | 1       | Frozen external pretraining | 0.3966 | 0.6041    | 0.4405   | 0.6512    |
| PSM    | TimeRCD   | 1       | Frozen external pretraining | 0.3032 | 0.4765    | 0.3499   | 0.5323    |
| PSM    | TimeRadar | 1       | Frozen external pretraining | 0.4941 | 0.7147    | 0.4624   | 0.6541    |
| SMD    | DADA      | 28      | Frozen external pretraining | 0.4152 | 0.8503    | 0.4756   | 0.8987    |
| SMD    | TimeRCD   | 28      | Frozen external pretraining | 0.4740 | 0.8592    | 0.5169   | 0.9094    |
| SMD    | TimeRadar | 28      | Frozen external pretraining | 0.4450 | 0.8119    | 0.4674   | 0.8688    |
| SWaT   | DADA      | 1       | Frozen external pretraining | 0.5078 | 0.7993    | 0.4349   | 0.7648    |
| SWaT   | TimeRCD   | 1       | Frozen external pretraining | 0.2174 | 0.6765    | 0.2089   | 0.6409    |
| SWaT   | TimeRadar | 1       | Frozen external pretraining | 0.7342 | 0.8396    | 0.4755   | 0.6714    |

**Target-normal training, original public axis**

| Data   | Method   | Units   | Permission             | AP     | ROC-AUC   | VUS-PR   | VUS-ROC   |
|:-------|:---------|:--------|:-----------------------|:-------|:----------|:---------|:----------|
| PSM    | LEFT     | 1       | Target-normal training | 0.5774 | 0.7754    | 0.5746   | 0.7849    |
| PSM    | PCA      | 1       | Target-normal training | 0.5347 | 0.7920    | 0.5292   | 0.7657    |
| SMD    | LEFT     | 28      | Target-normal training | 0.4993 | 0.8776    | 0.5426   | 0.9173    |
| SMD    | PCA      | 28      | Target-normal training | 0.3729 | 0.7387    | 0.3761   | 0.8091    |
| SWaT   | LEFT     | 1       | Target-normal training | 0.5439 | 0.8207    | 0.5347   | 0.8091    |
| SWaT   | PCA      | 1       | Target-normal training | 0.7144 | 0.8118    | 0.3501   | 0.5455    |

**CATCH coverage intersection, separate public axis**

| Data   | Method                      | Units   | Permission    | AP              | ROC-AUC         | VUS-PR          | VUS-ROC         |
|:-------|:----------------------------|:--------|:--------------|:----------------|:----------------|:----------------|:----------------|
| PSM    | CATCH                       | 1       | Target normal | 0.4373 ± 0.0084 | 0.6461 ± 0.0061 | 0.5276 ± 0.0087 | 0.6956 ± 0.0067 |
| PSM    | Range-restored detector (C) | 1       | Normal source | 0.4851 ± 0.0014 | 0.6527 ± 0.0033 | 0.5270 ± 0.0040 | 0.6957 ± 0.0026 |
| SMD    | CATCH                       | 28      | Target normal | 0.4474          | 0.9107          | 0.5197          | 0.9384          |
| SMD    | Range-restored detector (C) | 28      | Normal source | 0.4774 ± 0.0027 | 0.8617 ± 0.0025 | 0.5177 ± 0.0036 | 0.9120 ± 0.0024 |
| SWaT   | CATCH                       | 1       | Target normal | 0.1512          | 0.3442          | 0.1611          | 0.3622          |
| SWaT   | Range-restored detector (C) | 1       | Normal source | 0.7177 ± 0.0043 | 0.8181 ± 0.0060 | 0.4949 ± 0.0071 | 0.6777 ± 0.0079 |

<!-- END GENERATED public -->

On PSM and SMD the complete model improves all four metrics over matched complete MMA in each seed. AP means increase from 0.4424 to 0.4851 and from 0.4542 to 0.4774. SWaT exhibits costs in both VUS metrics in all three seeds. Official TimeRadar retains higher AP on PSM and SWaT. The SMD AP of C is slightly above frozen TimeRCD and below target-normal LEFT. These comparisons retain each method's data permissions.

### 4.2 Same-model Z/U/F and matched source continuation

Table 2 separates public detection from the isolated learning QUERY. N and few-shot C retain seed 2025. Model A means complete MMA. Model C means range-restored reading.

<!-- BEGIN GENERATED adaptation -->

**Same-QUERY Z/S/U, three paired seeds**

| Data   | Model   | Setting   | Units   | AP              | ROC-AUC         | VUS-PR          | VUS-ROC         |
|:-------|:--------|:----------|:--------|:----------------|:----------------|:----------------|:----------------|
| PSM    | A       | S         | 1       | 0.4328 ± 0.0060 | 0.6437 ± 0.0029 | 0.4748 ± 0.0052 | 0.6847 ± 0.0026 |
| PSM    | A       | U         | 1       | 0.4531 ± 0.0013 | 0.6695 ± 0.0022 | 0.4963 ± 0.0007 | 0.7119 ± 0.0023 |
| PSM    | A       | Z         | 1       | 0.4356 ± 0.0023 | 0.6454 ± 0.0047 | 0.4769 ± 0.0038 | 0.6859 ± 0.0037 |
| PSM    | C       | S         | 1       | 0.5023 ± 0.0045 | 0.6991 ± 0.0013 | 0.5473 ± 0.0107 | 0.7390 ± 0.0030 |
| PSM    | C       | U         | 1       | 0.4887 ± 0.0054 | 0.6948 ± 0.0075 | 0.5404 ± 0.0079 | 0.7378 ± 0.0074 |
| PSM    | C       | Z         | 1       | 0.4954 ± 0.0056 | 0.6926 ± 0.0020 | 0.5413 ± 0.0082 | 0.7332 ± 0.0030 |
| SMD    | A       | S         | 28      | 0.4995 ± 0.0022 | 0.8428 ± 0.0014 | 0.5289 ± 0.0025 | 0.8999 ± 0.0012 |
| SMD    | A       | U         | 28      | 0.5100 ± 0.0017 | 0.8526 ± 0.0014 | 0.5427 ± 0.0014 | 0.9072 ± 0.0005 |
| SMD    | A       | Z         | 28      | 0.4991 ± 0.0022 | 0.8429 ± 0.0006 | 0.5275 ± 0.0011 | 0.9000 ± 0.0005 |
| SMD    | C       | S         | 28      | 0.5137 ± 0.0022 | 0.8525 ± 0.0040 | 0.5463 ± 0.0026 | 0.9081 ± 0.0017 |
| SMD    | C       | U         | 28      | 0.5276 ± 0.0018 | 0.8678 ± 0.0012 | 0.5663 ± 0.0017 | 0.9176 ± 0.0020 |
| SMD    | C       | Z         | 28      | 0.5153 ± 0.0034 | 0.8509 ± 0.0030 | 0.5485 ± 0.0045 | 0.9072 ± 0.0014 |
| SWaT   | A       | S         | 1       | 0.7852 ± 0.0006 | 0.8493 ± 0.0011 | 0.6545 ± 0.0110 | 0.7889 ± 0.0139 |
| SWaT   | A       | U         | 1       | 0.7825 ± 0.0004 | 0.8481 ± 0.0005 | 0.6588 ± 0.0016 | 0.7939 ± 0.0021 |
| SWaT   | A       | Z         | 1       | 0.7861 ± 0.0021 | 0.8520 ± 0.0040 | 0.6586 ± 0.0090 | 0.7962 ± 0.0095 |
| SWaT   | C       | S         | 1       | 0.7846 ± 0.0033 | 0.8538 ± 0.0075 | 0.6419 ± 0.0018 | 0.7623 ± 0.0056 |
| SWaT   | C       | U         | 1       | 0.7849 ± 0.0038 | 0.8494 ± 0.0014 | 0.6452 ± 0.0063 | 0.7738 ± 0.0142 |
| SWaT   | C       | Z         | 1       | 0.7848 ± 0.0047 | 0.8543 ± 0.0085 | 0.6373 ± 0.0062 | 0.7599 ± 0.0083 |

**C on the few-shot cohort and its known-normal diagnostic, seed 2025**

| Data   | Setting        | Units   | AP     | ROC-AUC   | VUS-PR   | VUS-ROC   |
|:-------|:---------------|:--------|:-------|:----------|:---------|:----------|
| PSM    | F              | 1       | 0.5198 | 0.7177    | 0.5603   | 0.7549    |
| PSM    | Z              | 1       | 0.4894 | 0.6907    | 0.5380   | 0.7330    |
| PSM    | Normal support | 1       | 0.4876 | 0.6925    | 0.5321   | 0.7334    |
| PSM    | Random-init F  | 1       | 0.4517 | 0.6606    | 0.4543   | 0.6661    |
| SMD    | F              | 10      | 0.5845 | 0.8545    | 0.5855   | 0.9028    |
| SMD    | Z              | 10      | 0.5588 | 0.8349    | 0.5680   | 0.8988    |
| SMD    | Normal support | 10      | 0.5583 | 0.8435    | 0.5678   | 0.9021    |
| SMD    | Random-init F  | 10      | 0.5260 | 0.8374    | 0.4971   | 0.8790    |
| SWaT   | F              | 1       | 0.7742 | 0.8409    | 0.5752   | 0.7155    |
| SWaT   | N              | 1       | 0.7806 | 0.8480    | 0.6374   | 0.7594    |
| SWaT   | Z              | 1       | 0.7882 | 0.8537    | 0.6438   | 0.7618    |
| SWaT   | Normal support | 1       | 0.7888 | 0.8499    | 0.6347   | 0.7465    |
| SWaT   | Random-init F  | 1       | 0.8165 | 0.8756    | 0.6220   | 0.7682    |

<!-- END GENERATED adaptation -->

![Figure 2. Paired QUERY AP effects. Error bars show sample standard deviations across training seeds.](figures/range_c_adaptation.png)

On SMD the four macro metrics of C-U improve against C-Z, C-S and A-U in every seed. The mean AP gains are +0.0123, +0.0139 and +0.0176, respectively. Relative to S, eighteen devices improve after averaging paired differences over seeds, ten decline, and the median difference is +0.0081. The additional target data effect relative to A, $(C\!-\!U-C\!-\!S)-(A\!-\!U-A\!-\!S)$ with model/setting notation, is +0.0034 AP on SMD. One seed has a negative VUS-ROC interaction.

On PSM the final C-U exceeds A-U by 0.0356 AP, while C-U loses to C-S on AP in each seed. SWaT's C-U mean AP is approximately unchanged relative to Z and S. Its VUS metrics remain below A-U in every seed. All four contrasts, each device and the seed spread are available in the [paired table](../../docs/experiments/lag_masked/range_restoration/u_repeats/tables/table2_original_effects.md) and [device distribution](../../docs/experiments/lag_masked/range_restoration/u_repeats/tables/table2_original_effects_device_distribution.md).

SMD's event F improves macro AP against normal support by 0.0262, with three increases, six decreases and one tie. The maximum device accounts for 55.5% of the positive sum. Source initialization improves 0.0585 AP against its own matched random-init F, with eight increases. The effects answer separate questions. PSM shows positive few-shot comparisons and SWaT shows negative ones. All refer to one training seed. The [full few-shot and qualified-cohort table](../../docs/experiments/lag_masked/range_restoration/u_repeats/tables/table2_query_seed2025.md) provides the same-axis references and the SWaT N diagnosis.

### 4.3 Matched structure and mechanisms

Table 3 uses source-matched controls. Time and Fourier controls fix the fractional order at zero or one. The self control excludes other channels from both order context and candidate access. Zero-lag keeps the original temporal encoder but removes nonzero lag candidates. The group-mean control preserves Q/K and attention mass for each legal lag/visibility group, replacing values by their group average. It therefore retains the multivariate set and group selection. It removes receiver-specific weighting of different senders inside the same group. Each control uses a matched warm start and source budget.

<!-- BEGIN GENERATED structure -->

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
| SWAT   | C − group mean            | -0.0031 ± 0.0033 | 0.0044 ± 0.0061  | -0.0054 ± 0.0109 | -0.0008 ± 0.0169 |

**Fixed mechanism records**

| System comparison                      | Method     | AUC             |
|:---------------------------------------|:-----------|:----------------|
| Legitimate platform vs. clean          | C          | 0.8847 ± 0.1071 |
| Violation vs. legitimate platform      | C          | 0.5379 ± 0.0060 |
| Extra delay vs. legitimate propagation | C          | 0.6174 ± 0.0024 |
| Legitimate propagation vs. clean       | C          | 0.5570 ± 0.0040 |
| Eight-point weak change vs. clean      | C          | 0.5013 ± 0.0005 |
| Legitimate platform vs. clean          | Group mean | 0.8986 ± 0.1231 |
| Violation vs. legitimate platform      | Group mean | 0.4843 ± 0.0198 |
| Extra delay vs. legitimate propagation | Group mean | 0.6171 ± 0.0017 |
| Legitimate propagation vs. clean       | Group mean | 0.5561 ± 0.0030 |
| Eight-point weak change vs. clean      | Group mean | 0.5017 ± 0.0001 |

<!-- END GENERATED structure -->

Range restoration improves AP over addition in all seeds and all three targets. The improvement does not extend to every metric. Across structural controls SMD exhibits the most consistent gains. Sender-specific binding shows positive four-metric public differences in SMD across seeds, and a positive public AP difference in PSM. SWaT AP favors the group-mean control. The independently trained group control and the earlier legal value-permutation intervention answer distinct questions. Neither establishes causal relationships.

The fixed normal/violation platform contrast shows a system-level C advantage over the group mean, while both models also distinguish legitimate platforms from clean records. Weak edits and short additional delays show almost no positive system difference against the group mean. The original pulse delay bank has unequal endpoint amplitudes across edits. We retain complete MMA and group-mean references and interpret this evaluation as separation under these generator settings.

With the C scoring embedding fixed, a known-normal generative conditional reference gains 0.0353 and 0.0359 in system AUC when permitted peer samples become visible, on the prior and same-process repeat records respectively. Both paired record-bootstrap intervals exclude zero. Frozen C has approximately zero change in either bank. The weak-edit system AUC stays close to chance even for the conditional reference. This separates available information from how the learned predictor uses it. These scores describe fixed generators and mask views. [Four-cell visibility diagnosis](../../docs/experiments/lag_masked/range_restoration/receiver_visibility/DIAGNOSIS.md)

## 5. Discussion and capability boundaries

The public and target evidence supports a shared lag-aligned reconstruction model with a range-restored interface under specified conditions. The repeated SMD mixed-target gain survives the matched source-only control. Its smaller interaction against MMA indicates that ordinary mixed target training also contributes without the added reading. PSM and SWaT delimit the transfer claim. The normal target diagnostic and the device concentration in F preclude a general conclusion that adaptation is uniformly helpful.

The order network and the lag candidates permit different representations and routing. Their impact is conditional on the data and available observations. The weak-change AUC near chance, small extra-delay effect, and separation of legitimate platforms from clean records constrain the interpretation. Attention patterns alone do not demonstrate delay selectivity. Public comparisons and existing generator banks have prior development exposure. A repeat from the same generator measures sampling stability within that model.

An independent seed-2025 receiver-conditioned training used all arrived peer observations. It retained SMD public detection, with macro AP 0.4780 versus 0.4744 for matched C. The system delay AUC difference was +0.0008 on the original 384-to-192 bank and −0.0090 on the repeat. The model also separated legitimate platforms from clean windows more strongly. The independently trained detector therefore leaves the mechanism gap open. Its public and diagnostic results retain their separate identity. The Z/U/F evidence in this draft continues to describe C. [Receiver-conditioned development results](../../docs/experiments/lag_masked/range_restoration/receiver_visibility/RESULTS.md)

## Reproducibility and references

The measured model, permitted inputs, upstream code credits, and execution records are in the [range restoration definition](../../docs/experiments/lag_masked/range_restoration/METHOD.md), [frozen masking and scoring contract](../../docs/experiments/lag_masked/PROTOCOL.md), and [repeat results and identities](../../docs/experiments/lag_masked/range_restoration/u_repeats/RESULTS.md). Public tables, target contrasts and figures are regenerated from the sealed full-precision CSVs.
