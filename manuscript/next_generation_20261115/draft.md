# Lag-Aligned Fractional Fourier Representations for Multivariate Time-Series Anomaly Detection

## Abstract

A sensor response can have a familiar amplitude and still arrive at the wrong time. Detecting such departures requires a representation of how one channel should behave given the surrounding signals. We study a masked reconstruction model that aligns candidate sender segments at physical sampling delays, maps them into a shared fractional Fourier coordinate, and lets each receiver attend to visible evidence in each band. The reconstruction head consumes the direction of the combined features at approximately the original encoder scale. Across three matched training repetitions, the detector raises average precision over a complete masked MLP-Mixer from 0.4424 to 0.4851 on PSM and from 0.4542 to 0.4774 on SMD. On SWaT it loses 0.0021 AP. Relative to synchronous time-domain reading, the full model improves all four metrics in each repetition only on SMD. On SMD, adding mixed unlabeled target windows improves average precision by 0.0139 over source-only continuation. On PSM the same comparison favors source-only learning. With fixed event support, the detector exceeds the backbone on nine of ten eligible SMD machines, although adding the labeled event helps only three relative to normal support. Two controls narrow the interpretation. The encoder already produces nearly unit vectors, and standard unit normalization changes dataset-level average precision by less than 0.000023 after retraining. Moreover, balancing the marginal edits in a delay test leaves system discrimination near chance. On a separate pump testbed, the model trails synchronous time-domain reading by 0.0061 average precision. The results support contextual reconstruction in specific transfer settings while isolating limits in weak-signal and timing selectivity.

## 1. Introduction

Consider an actuated process in which a change in flow normally precedes a change in pressure. A late response can have the right shape and magnitude. Conversely, a large coordinated change may follow the expected response pattern. The distinction depends on which measurements are available, their relative timing and the background against which the detector evaluates them. In industrial telemetry these judgments must often be made with few labeled faults and a target history containing unverified operating periods.

A channel-wise reconstruction model can exploit a sensor's own regularity but has no direct access to a deviation from its relation with another sensor. Adding channels does not by itself solve the problem. Matching contemporaneous values can compare different phases of the same response. Matching global spectra can obscure where a short response occurred. A system that learns to reconstruct everything it sees in a new environment may also reduce residuals on the very events it should distinguish. These issues motivate three questions. Which observations should a receiver compare? In which coordinate should it compare them? When does learning from the target help beyond additional training on the sources?

We start from a complete complementary-mask detector [@mma2024]. The model must predict each patch in a view from which that patch has been removed. To preserve this constraint, we extract sender segments from the masked sample axis *before* transforming them. Several candidate delays may explain the same receiver patch. A shared order places these candidates in a common coordinate between time and Fourier representations. A receiver query then determines which visible fragments to read in each band. The shared weights allow one model to operate across sensor arrays of different sizes.

An interface problem arises when this read is added to a normalized encoder. Raw coefficients carry amplitude, so a large read can change the magnitude presented to the reconstruction head even if it adds little directional information. In a diagnostic on normal SWaT windows, direct addition raises the mean feature norm from approximately one to between 1.83 and 2.23. We preserve the direction of the combined representation while tying its scale to the receiver encoding. Ordinary normalization is a natural competing explanation for the benefit of this operation.

![Mean feature norms on 256 normal SWaT windows. Each restored value uses the same weights as the corresponding additive model. The two target-trained models in this diagnostic use only reconstruction for the target loss.](figures/range_c_motivation.svg)

This work makes three empirical and methodological contributions. First, we specify a visibility-preserving read that couples physical alignment to a patch-conditioned basis and a receiver-specific distribution over sender segments. We test the resulting detector against its complete backbone under frozen, target-trained and source-initialized conditions. Second, we separate the effect of mixed target exposure from the effects of initialization and continued source optimization. We likewise distinguish event supervision from the benefit of the architecture given the same event. Third, we cross the choice of coordinate with the availability of delayed segments, keeping the cross-channel pathway in all four models. We examine sender specificity within groups of equally visible candidates and test timing discrimination after matching the marginal waveforms across classes. These controls explain why higher public ranking scores alone cannot establish selective detection of a delay.

## 2. Related work

**Reconstruction and channel dependence.** Complementary masks and patch discrimination in MMA [@mma2024] provide a channel-shared way to reconstruct a time series. TranAD [@tranad2022] conditions a second reconstruction on an earlier error, while Anomaly Transformer [@anomalytransformer2022] exploits discrepancy between temporal associations. GDN [@gdn2021] learns a dependency graph using sensor embeddings for forecasting. Here the available sender set changes with the mask and patch. A shared query over the candidate set avoids a learned identity table and makes explicit which observations could contribute to a prediction.

**Representation and physical alignment.** Trainable fractional Fourier transforms allow gradients through the order parameter [@trainablefrft2024]. TimeRadar [@timeradar2026] rotates the input before patching and masking. LEFT [@left2026] combines frequency, temporal and multiscale tokens with cycle decoding, and TFMAE [@tfmae2024] uses time and frequency masks. CATCH [@catch2025] constructs channel interactions within frequency patches. TFCAD [@tfcad2027] combines lifting-based wavelet features and Granger graph learning. DCFAD [@dcfad2026] also studies learnable fractional transforms with cross-attention. Our question concerns the order of operations under a missing-data constraint. Time-axis masking defines the information set, physical slicing defines a candidate, and a common rotation defines the coordinates in which receivers read it. This differs from aggregating periodically rolled representations at autocorrelation-selected delays in forecasting [@autoformer2021]. Our slices never wrap around a window boundary.

**Scale after residual fusion.** Layer normalization centers and rescales features [@ba2016]. ScaleNorm normalizes a vector to a scalar radius [@scalenorm2019]. Magnitude-preserving residual combinations have also been studied in generative networks [@edm2024]. Their implementation can compensate for the mixing weights of two paths. We instead use the measured pre-read radius of each receiver patch. This choice preserves a zero residual exactly, but its numerical distinction from unit normalization depends on the backbone. We examine that distinction directly.

**Transfer under limited labels.** TimeRCD [@lan2026timercd] exploits synthetic contextual discrepancies, whereas DADA [@dada2025] uses adaptive bottlenecks and adversarial decoding. CANDI [@candi2026] curates observations for adaptation under distribution shift. MOSAD [@mosad2024] uses labeled anomaly examples with multiple specialized heads. We ask what ordinary mixed-data learning can add with a fixed score and no target filtering. When a labeled event is available, we train the same score to rank it above normal support. The controls hold source exposure fixed so that continued optimization alone cannot be mistaken for the effect of target observations.

## 3. Problem Formulation

Let $x_t\in\mathbb R^{J}$ denote the standardized observation at time $t$. The available window at endpoint $t$ is $X^{(t)}_{c,u}=x_{t-W+1+u,c}$ for channel $1\le c\le J$ and $0\le u<W$. A detector maps that arrived window to a scalar $S_\theta(X^{(t)})$. The two normal source domains supply disjoint fitting and selection windows. Target use separates frozen source networks, mixed unlabeled interval learning, and few labeled support observations. The designated query is reserved for evaluation. Target training-prefix scale statistics are a separate permission from updating weights or reading event labels.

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
Each legal candidate has values $z_{p,d,\ell,j}=\nu_{d,u_{p\ell j}}X_{d,u_{p\ell j}}$ and a complete visibility vector. We omit view superscripts below. Candidate lags remain discrete. A pulse may spread across many Fourier coefficients, whereas a sustained oscillation may occupy only a few. A common trainable coordinate lets the detector compare senders with different delays in one basis for the current patch.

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

### 4.3 Restoring the receiver scale

The original patch projection and each of the three Mixer layers normalize their output along the feature axis. In particular the last layer maps a vector $u$ to $e=u/\sqrt{\|u\|^2+\varepsilon}$, where $\varepsilon=10^{-4}$. The value projection also sees raw transform coefficients, whose magnitudes need not satisfy this constraint. A large residual can therefore give the linear reconstruction head a larger effective gain in a particular window. We use the encoder as a scale reference separately for each receiver, patch and masked view. Define
$$
v=e+r,\quad a_e=\sqrt{\|e\|^2+\varepsilon},\quad b_v=\sqrt{\|v\|^2+\varepsilon},\qquad
h=(a_e/b_v)v.
$$
A zero read returns exactly $e$. Otherwise the head sees the direction of the combined vector, with $\|h\|^2=a_e^2(1-\varepsilon/b_v^2)\leq \|e\|^2+\varepsilon$. The bound applies to the head input. The head can still amplify its output, and a direction change can still help reconstruct an abnormal response.

**Relation to ordinary normalization.** Write $n=v/\max(\|v\|,10^{-12})$. Above the denominator floor,
$$
\|h-n\|=\left|a_e\|v\|/b_v-1\right|.
$$
Hence a nearly unit encoder and a sum well away from cancellation yield almost the same forward pass. If the two vectors nearly cancel, $h$ contracts continuously towards zero. To identify the difference during training, let $g$ be the incoming gradient at $h$. The partial derivatives at fixed read and at fixed encoding are
$$
g_r=\frac{a_e}{b_v}\left(I-\frac{vv^\top}{b_v^2}\right)g,\qquad
g_{e\mid r}=g_r+\frac{e(v^\top g)}{a_e b_v}.
$$
Ordinary normalization gives $(I-nn^\top)g/\|v\|$ on both direct paths. For the actual read, the encoding also receives $J_{r,e}^{\top}g_r$, including paths through other channels. The extra direct term is radial in $e$. The last Mixer normalization has Jacobian $(I-ee^\top)/\sqrt{\|u\|^2+\varepsilon}$, which attenuates radial sensitivity by a factor $1-\|e\|^2$ relative to tangential sensitivity. A difference in gradients at $e$ can therefore shrink before reaching encoder weights. For head output $y=Wh+b$, the weight gradient is $g_y h^\top$ per patch. Both the input and $g_y$ can change when we replace the normalization. Section 5 measures the complete gradients, including shared embeddings, and separately compares retrained models.

### 4.4 Learning the reconstruction and deciding when to score

Write $X_{c,p}$ and $\widehat X_{c,p}$ for complete original and stitched predicted patches. Each position contributes once to $L_{\rm rec}=(JW)^{-1}\sum_{c,u}(X_{c,u}-\widehat X_{c,u})^2$. Let $\psi$ be the shared normalized patch projection and $z_{c,p,q}=\langle\psi(\widehat X_{c,p}),\psi(X_{c,q})\rangle/0.1$. The native contrastive objective uses the predicted patch index $p$ as its class axis:
$$
L_{\rm patch}=-\frac1{JM}\sum_{c,q}\log
\frac{\exp z_{c,q,q}}{\sum_{p=0}^{M-1}\exp z_{c,p,q}},
\qquad L=L_{\rm rec}+0.005 L_{\rm patch}.
$$
The objectives average over windows. Original hidden samples enter only after prediction, through the loss and the anomaly score.

### 4.5 Learning with different target information

Source pretraining uses equal weights on fault-free Tennessee Eastman Process (TEP) simulations [@tep1993] and normal records from HAI 21.03 [@hai2021]. Each window lies within a single record and data role. Each repetition starts with 4,000 steps of backbone training. We initialize each extension from the same normally validated backbone within that repetition. The next 4,000 steps use 16 windows per source per step, with dropout disabled and all parameters trainable. AdamW uses a source learning rate of $10^{-3}$, weight decay $10^{-4}$, and gradient norm clipping at 1. Z freezes the normal checkpoint with the lowest balanced loss on held-out source normals, evaluated before the first update and every 200 steps thereafter. Ties retain the earlier point.

For mixed unlabeled use, $L_U=L_T+\tfrac12L_{\mathrm{TEP}}+\tfrac12L_{\mathrm{HAI}}$. The target term is the same reconstruction objective on unlabeled target windows. Source-only S uses the identical source indices, masks, weights, and optimizer rule with the target term removed. Both use 2,000 steps at learning rate $10^{-4}$ with eight replay windows per source and, for U, sixteen mixed target windows per step. The target term can also improve the fit to unrecognized anomalies. The comparison with S estimates the effect of mixed data under this risk. To isolate initialization, we also train complete MMA and the proposed model only on known-normal target windows, once from random weights and once from the shared source checkpoint. Both use the same 2,000-step schedule and target batches. We select among step zero and the 200-step checkpoints using the native objective on an independent chronological normal validation interval. Both have zero source replay.

Few-shot F uses $L_F=L_{\mathrm{normal\ support}}+\tfrac12 L_\mathrm{TEP}+\tfrac12 L_\mathrm{HAI}+L_\mathrm{rank}$. For a support event window $X_i^+$ and matched normal $X_i^-$,
$$
L_{\mathrm{rank}}=\sum_i w_i\operatorname{softplus}\left(1+\frac{S_\theta(X_i^-)-S_\theta(X_i^+)}{a}\right).
$$
The eligible positive endpoints of the support event are partitioned chronologically into three strata with sizes $n_1,n_2,n_3$. Each step draws five positive endpoints per stratum and independent negative endpoints in the known-normal support. Pair $i$ with positive stratum $h$ uses $w_i=n_h/(5\sum_g n_g)$, preserving eligible event mass. The median absolute deviation of training scores on the normal sources defines $a$, with a $10^{-6}$ lower bound. Normal-support continuation omits the rank term. Random-init F retains support and replay permissions and uses its own source-normal scale. U and F independently start from Z. F and its controls use the fixed 240-step budget.

The absolute error measures the immediate innovation. A cosine distance compares the shape of the final patch in the same embedding used for training. Neither score requires the identity of a failed sensor. With five fixed complementary mask pairs, deployment averages the endpoint evidence
$$
S_\theta(X)=\tfrac15\sum_{j=1}^{5}\tfrac1J\sum_{c=1}^{J}
\left[|X_{c,191}-\widehat X^{(j)}_{c,191}|+
1-\cos\left(\psi(X_{c,176:192}),\psi(\widehat X^{(j)}_{c,176:192})\right)\right].
$$
The algebra and endpoint boundary are shared across Z, U, F and controls. The training panels are disjoint from scored query windows. An evaluated block does not update its own deployed model.

**Algorithm 1. Training and endpoint scoring**

1. **Function** $\mathrm{Reconstruct}(X,m)$. **For** $b\in\{m,1-m\}$, compute $e_b=\mathrm{Mixer}((1-b)\odot X)$ with patch masks expanded over time. Slice legal senders, rotate by the order from $e_b$, compute $r_b$ by band attention and decode the rescaled $e_b+r_b$ to $Y_b$. **Return** $m\odot Y_m+(1-m)\odot Y_{1-m}$.
2. **Function** $\mathrm{Score}(X)$. **For** $j=1,\dots,5$, set $\widehat X_j=\mathrm{Reconstruct}(X,m_j)$ with fixed mask pairs. **Return** $S_\theta(X)$ by averaging endpoint and patch evidence across channels and draws.
3. **Source training**. **For** stage in {backbone, full model}, initialize the stage from scratch or the selected backbone, respectively. **For** 4,000 steps, draw equal-size normal batches, draw complementary masks and call **Reconstruct**. Update all parameters by AdamW on $(L_\mathrm{TEP}+L_\mathrm{HAI})/2$. **Return** the earliest minimum of validation loss over steps $0,200,\ldots,4000$ for each stage.
4. **Transfer**. **For each** permitted setting, reset to the full model's selected weights and a fresh optimizer. **If** S or U, replay normal sources for 2,000 steps, adding mixed-target $L$ only for U. **If** support or F, replay sources and reconstruct normal support for 240 steps, adding **Score**-based ranking only for F. **If** N, train on target normals only and select by normal validation. Repeat N and F with random initialization as controls.
5. **Evaluation**. Freeze the resulting weights. **For each** eligible timestamp $t$, publish $\mathrm{Score}(X^{(t)})$ once the last observation arrives.

## 5. Experiments

We report AP, ROC-AUC, VUS-PR and VUS-ROC [@vus2022; @tsbad2024] on PSM [@psm2021], SWaT [@swatdata] (the fixed 31-channel version), and SMD [@smd2019]. Public and Z/S/U panels use all 28 SMD devices with equal device weight within a seed. Replicate dispersion is sample standard deviation across three paired training seeds. Few-shot SMD and its Z/S/U comparisons use the same ten qualified devices. The remaining devices have insufficient support. Public evaluation includes 87,133 PSM points, 449,245 SWaT points and 688,660 SMD points. The corresponding isolated query intervals contain 64,629, 336,222 and 439,946 points across these same devices. All three targets and the mechanism tests have prior development exposure.

**Training permission and scale.** PSM and SWaT use standardization fitted to the combined normal training and validation prefixes, covering 132,481 and 495,000 samples respectively. Each SMD scaler fits the first 60% of its separate released training record. Frozen Z has source-trained weights with these target-normal scaling statistics. N uses known-normal target data for weight updates. U consumes the designated mixed unlabeled fit windows and normal source replay. F also uses the fixed labeled event and normal support. Query labels are used for retrospective evaluation. The full observed window arrives before scoring, and scores are assigned to its endpoint.

### 5.1 Complete methods on the public axis

Table 1 separates the training permissions. TimeRadar uses a trailing window of 100 points. DADA and TimeRCD require their complete 100- and 5,000-point windows, respectively. LEFT uses 192-point tiles and PCA scores individual samples. CATCH is compared only at the indices it covers. The distinction matters for alarms because the end of a retrospective tile can occur well after the timestamp of its first score.

<!-- BEGIN GENERATED public -->

**Table 1. Public detection by training permission.**

**Frozen after shared normal-source training**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | Z         | Source           | <u>0.4424</u> | <u>0.6156</u> | <u>0.4789</u> | <u>0.6565</u> | **0.7193**    | **0.8176**     | **0.5211**    | **0.7101**     | <u>0.4542</u> | <u>0.8403</u> | <u>0.4867</u> | <u>0.8962</u> |
| Ours     | Z         | Source           | **0.4851**    | **0.6527**    | **0.5270**    | **0.6957**    | <u>0.7173</u> | **0.8176**     | <u>0.4939</u> | <u>0.6770</u>  | **0.4774**    | **0.8617**    | **0.5177**    | **0.9120**    |

**Frozen external checkpoints**

| Method    | Setting   | Initialization   | PSM AP   | PSM ROC-AUC   | PSM VUS-PR   | PSM VUS-ROC   | SWaT AP   | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP   | SMD ROC-AUC   | SMD VUS-PR   | SMD VUS-ROC   |
|:----------|:----------|:-----------------|:---------|:--------------|:-------------|:--------------|:----------|:---------------|:--------------|:---------------|:---------|:--------------|:-------------|:--------------|
| DADA      | Frozen    | Released         | 0.3966   | 0.6041        | 0.4405       | 0.6512        | 0.5078    | 0.7993         | 0.4349        | 0.7648         | 0.4152   | 0.8503        | 0.4756       | 0.8987        |
| TimeRCD   | Frozen    | Released         | 0.3032   | 0.4765        | 0.3499       | 0.5323        | 0.2174    | 0.6765         | 0.2089        | 0.6409         | 0.4740   | 0.8592        | 0.5169       | 0.9094        |
| TimeRadar | Frozen    | Released         | 0.4941   | 0.7147        | 0.4624       | 0.6541        | 0.7342    | 0.8396         | 0.4755        | 0.6714         | 0.4450   | 0.8119        | 0.4674       | 0.8688        |

**External methods trained on target normals**

| Method              | Setting   | Initialization   | PSM AP   | PSM ROC-AUC   | PSM VUS-PR   | PSM VUS-ROC   | SWaT AP   | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP   | SMD ROC-AUC   | SMD VUS-PR   | SMD VUS-ROC   |
|:--------------------|:----------|:-----------------|:---------|:--------------|:-------------|:--------------|:----------|:---------------|:--------------|:---------------|:---------|:--------------|:-------------|:--------------|
| LEFT                | Normal    | Random           | 0.5774   | 0.7754        | 0.5746       | 0.7849        | 0.5439    | 0.8207         | 0.5347        | 0.8091         | 0.4993   | 0.8776        | 0.5426       | 0.9173        |
| PCA                 | Normal    | n/a              | 0.5347   | 0.7920        | 0.5292       | 0.7657        | 0.7144    | 0.8118         | 0.3501        | 0.5455         | 0.3729   | 0.7387        | 0.3761       | 0.8091        |
| Anomaly Transformer | Normal    | Random           | 0.2808   | 0.4993        | 0.3067       | 0.5066        | 0.1225    | 0.4824         | 0.1193        | 0.4874         | 0.0515   | 0.5035        | 0.0662       | 0.5161        |
| GDN                 | Normal    | Random           | 0.4156   | 0.6868        | 0.4246       | 0.6610        | 0.1270    | 0.5257         | 0.1370        | 0.4610         | 0.4202   | 0.8204        | 0.4439       | 0.8643        |
| TranAD              | Normal    | Random           | 0.4592   | 0.5949        | 0.3858       | 0.5373        | 0.1191    | 0.5206         | 0.1431        | 0.4195         | 0.3962   | 0.7735        | 0.3300       | 0.8157        |

**CATCH coverage intersection**

| Method   | Setting   | Initialization   | PSM AP   | PSM ROC-AUC   | PSM VUS-PR   | PSM VUS-ROC   | SWaT AP   | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP   | SMD ROC-AUC   | SMD VUS-PR   | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:---------|:--------------|:-------------|:--------------|:----------|:---------------|:--------------|:---------------|:---------|:--------------|:-------------|:--------------|
| Ours     | Z         | Source           | 0.4851   | 0.6527        | 0.5270       | 0.6957        | 0.7177    | 0.8181         | 0.4949        | 0.6777         | 0.4774   | 0.8617        | 0.5177       | 0.9120        |
| CATCH    | Normal    | Random           | 0.4373   | 0.6461        | 0.5276       | 0.6956        | 0.1512    | 0.3442         | 0.1611        | 0.3622         | 0.4474   | 0.9107        | 0.5197       | 0.9384        |

**Target-only normal training**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | N         | Source           | <u>0.4504</u> | <u>0.6219</u> | <u>0.4915</u> | <u>0.6672</u> | **0.7156**    | <u>0.8152</u>  | **0.5288**    | **0.7193**     | <u>0.4548</u> | <u>0.8511</u> | <u>0.4894</u> | <u>0.9045</u> |
| MMA      | N         | Random           | <u>0.4879</u> | <u>0.6467</u> | <u>0.5249</u> | <u>0.6877</u> | <u>0.7371</u> | **0.8324**     | **0.5085**    | **0.7028**     | <u>0.4417</u> | <u>0.8376</u> | <u>0.4643</u> | <u>0.8918</u> |
| Ours     | N         | Source           | **0.4670**    | **0.6365**    | **0.5129**    | **0.6832**    | <u>0.7147</u> | **0.8159**     | <u>0.5137</u> | <u>0.6975</u>  | **0.4797**    | **0.8696**    | **0.5133**    | **0.9153**    |
| Ours     | N         | Random           | **0.4997**    | **0.6596**    | **0.5357**    | **0.6997**    | **0.7378**    | **0.8324**     | <u>0.5058</u> | <u>0.6970</u>  | **0.4614**    | **0.8525**    | **0.4847**    | **0.9025**    |

Higher is better for all four metrics. MMA and Ours average three training repetitions. LEFT, Anomaly Transformer, GDN and TranAD have one run. PCA is deterministic and frozen external methods use their released weights. CATCH has three repetitions on PSM and one on each other dataset. The CATCH comparison uses its own intersection. SMD averages 28 devices within each repetition. Full-precision means, sample standard deviations, context and availability accompany the table. Bold and underline mark the best and second distinct displayed means only for MMA and Ours at matched permissions and initialization.


<!-- END GENERATED public -->

With frozen source weights, the model improves all four metrics over matched MMA on PSM and SMD in each repetition. AP means increase from 0.4424 to 0.4851 and from 0.4542 to 0.4774. On SMD, 21 of 28 machines gain AP, with a median paired change of +0.0144 after averaging repetitions within machines. On SWaT, both VUS metrics decrease in all three repetitions. Official TimeRadar retains higher AP on PSM and SWaT. On SMD the proposed model's AP is slightly above frozen TimeRCD and below target-normal LEFT. On PSM and SMD the advantage over MMA extends to both normal-training regimes. From random initialization, the AP changes relative to MMA are +0.0118 and +0.0197. With source initialization they are +0.0166 and +0.0249. All four means improve in both comparisons. Architectural and initialization effects can have opposite signs, as the PSM transfer results below illustrate.

The three additional baselines use the authors' architectures with a fixed schedule for target-normal training and validation. GDN reaches AP 0.4156, 0.1270 and 0.4202 on PSM, SWaT and SMD; TranAD reaches 0.4592, 0.1191 and 0.3962. Anomaly Transformer scores points retrospectively at the end of each 100-point tile and reaches 0.2808, 0.1225 and 0.0515. The adapters retain the upstream objectives. Their bounded training schedules and the use of target-normal validation for scaling and selection limit comparisons to this protocol. Target-normal LEFT remains ahead of the frozen proposed model on PSM and SMD.

**Point rankings and event ranges.** Relative to official TimeRadar, mean VUS-PR increases by 0.0647, 0.0185 and 0.0503 on PSM, SWaT and SMD. The corresponding VUS-ROC changes are +0.0417, +0.0056 and +0.0433. Conversely, the AP changes are −0.0090, −0.0169 and +0.0323. On PSM and SWaT, point AP and ROC-AUC both favor TimeRadar. Before comparing the curves, we fixed event-duration bins (under 32, 32–191 and at least 192 samples), kept all 71 PSM, 35 SWaT and 322 SMD event segments intersecting the public axis, and compared each event to its adjacent normal intervals. Each side contributes at most the shorter of the event length and 192 samples, stopping at neighboring events. The phase analysis splits each event into thirds. Averaging seeds within events, the active-versus-adjacent ranking probability increases by 0.0563 on PSM and falls by 0.0443 on SWaT. The equal-device SMD difference is −0.00003, despite its positive VUS change. Duration and phase matter. The 33 long SWaT events average −0.0627 while the two intermediate events average +0.2593. On SMD the first third of each event improves by +0.0257 when devices have equal weight. Sensor count is constant within each dataset, so these data do not isolate its effect. These comparisons use continuous scores and establish no operating threshold or time-to-alarm advantage.

![SWaT event at samples 498068–498510. Compared with TimeRadar, the proposed model improves active-versus-adjacent ranking probability by 0.6143. Shading marks the recorded event.](../../docs/experiments/lag_masked/range_restoration/paper_completion/events/case_SWAT_success.png)

![SWaT event at samples 667910–668521. The same comparison falls by 0.6761. Both examples are long events, selected by the preregistered extremes rule. Score percentiles use each method's entire public axis.](../../docs/experiments/lag_masked/range_restoration/paper_completion/events/case_SWAT_failure.png)

<!-- TABLE PAGE -->

**Transfer to an additional physical system.** We fixed the evaluation protocol before scoring the eight-channel Skoltech Anomaly Benchmark v0.9 [@skab]. We found no prior use for model development. Scaling used the 8,833 normal readings before testing, excluding 572 overlapping rows. We assigned duplicate timestamps to the earliest starting test file and restarted windows at file boundaries, deletions and gaps exceeding two seconds. Remaining intervals span one or two seconds. Lags therefore measure samples.

**Table 1a. Frozen transfer on SKAB.** Each entry gives a mean and sample standard deviation over three training repetitions.

<!-- BEGIN GENERATED transfer -->

| Frozen detector | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | ---: | ---: | ---: | ---: |
| MMA | 0.6749 (0.0010) | 0.7353 (0.0019) | 0.7047 (0.0010) | 0.7687 (0.0018) |
| Synchronous time | 0.6782 (0.0009) | 0.7429 (0.0016) | 0.7088 (0.0005) | 0.7761 (0.0020) |
| Full model | 0.6721 (0.0106) | 0.7375 (0.0129) | 0.7043 (0.0105) | 0.7723 (0.0122) |
| Full minus MMA | -0.0027 (0.0109) | 0.0023 (0.0137) | -0.0003 (0.0107) | 0.0036 (0.0130) |
| Full minus synchronous | -0.0061 (0.0097) | -0.0054 (0.0144) | -0.0044 (0.0102) | -0.0038 (0.0142) |

<!-- END GENERATED transfer -->

We averaged metrics over two-class segments within each experiment and then equally over 33 experiments on the same testbed. Of 28,684 window endpoints, 453 occurred in single-class segments, including all 44 endpoints of the remaining experiment. The 28,231 ranked endpoints include 11,949 positives. The full detector loses 0.0027 AP to MMA while gaining 0.0023 ROC-AUC. Synchronous reading has higher means on all four metrics. The full model exceeds it on AP in one of three repetitions and in 13 of 33 experiments after averaging repetitions.

### 5.2 Same-model Z/U/F and matched source continuation

Table 2 isolates the effects of mixed target observations, initialization and event supervision. Within each panel both methods use identical query indices. The source-only comparison matches the source exposure of mixed adaptation. The normal-support control removes only the event ranking loss.

<!-- BEGIN GENERATED adaptation -->

**Table 2. Target learning on the isolated query interval.**

**Mixed target learning**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | Z         | Source           | <u>0.4356</u> | <u>0.6454</u> | <u>0.4769</u> | <u>0.6859</u> | **0.7861**    | <u>0.8520</u>  | **0.6586**    | **0.7962**     | <u>0.4991</u> | <u>0.8429</u> | <u>0.5275</u> | <u>0.9000</u> |
| MMA      | S         | Source           | <u>0.4328</u> | <u>0.6437</u> | <u>0.4748</u> | <u>0.6847</u> | **0.7852**    | <u>0.8493</u>  | **0.6545**    | **0.7889**     | <u>0.4995</u> | <u>0.8428</u> | <u>0.5289</u> | <u>0.8999</u> |
| MMA      | U         | Source           | <u>0.4531</u> | <u>0.6695</u> | <u>0.4963</u> | <u>0.7119</u> | <u>0.7825</u> | <u>0.8481</u>  | **0.6588**    | **0.7939**     | <u>0.5100</u> | <u>0.8526</u> | <u>0.5427</u> | <u>0.9072</u> |
| Ours     | Z         | Source           | **0.4954**    | **0.6926**    | **0.5413**    | **0.7332**    | <u>0.7848</u> | **0.8543**     | <u>0.6373</u> | <u>0.7599</u>  | **0.5153**    | **0.8509**    | **0.5485**    | **0.9072**    |
| Ours     | S         | Source           | **0.5023**    | **0.6991**    | **0.5473**    | **0.7390**    | <u>0.7846</u> | **0.8538**     | <u>0.6419</u> | <u>0.7623</u>  | **0.5137**    | **0.8525**    | **0.5463**    | **0.9081**    |
| Ours     | U         | Source           | **0.4887**    | **0.6948**    | **0.5404**    | **0.7378**    | **0.7849**    | **0.8494**     | <u>0.6452</u> | <u>0.7738</u>  | **0.5276**    | **0.8678**    | **0.5663**    | **0.9176**    |

**Target-only normal training**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | N         | Source           | <u>0.4590</u> | <u>0.6663</u> | <u>0.4994</u> | <u>0.7081</u> | **0.7818**    | <u>0.8467</u>  | **0.6559**    | **0.7875**     | <u>0.5011</u> | <u>0.8474</u> | <u>0.5377</u> | <u>0.9047</u> |
| MMA      | N         | Random           | <u>0.5049</u> | <u>0.6934</u> | <u>0.5409</u> | <u>0.7309</u> | <u>0.8069</u> | **0.8718**     | **0.6517**    | **0.8030**     | <u>0.4911</u> | <u>0.8389</u> | <u>0.5151</u> | <u>0.8958</u> |
| Ours     | N         | Source           | **0.4759**    | **0.6795**    | **0.5241**    | **0.7223**    | <u>0.7807</u> | **0.8493**     | <u>0.6472</u> | <u>0.7707</u>  | **0.5227**    | **0.8600**    | **0.5552**    | **0.9112**    |
| Ours     | N         | Random           | **0.5151**    | **0.7037**    | **0.5523**    | **0.7408**    | **0.8076**    | <u>0.8717</u>  | <u>0.6498</u> | <u>0.7976</u>  | **0.5088**    | **0.8492**    | **0.5344**    | **0.9026**    |

**Fixed-event support and matched references**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | Z         | Source           | <u>0.4356</u> | <u>0.6454</u> | <u>0.4769</u> | <u>0.6859</u> | **0.7861**    | <u>0.8520</u>  | **0.6586**    | **0.7962**     | <u>0.5410</u> | **0.8354**    | <u>0.5309</u> | **0.8932**    |
| MMA      | S         | Source           | <u>0.4328</u> | <u>0.6437</u> | <u>0.4748</u> | <u>0.6847</u> | **0.7852**    | <u>0.8493</u>  | **0.6545**    | **0.7889**     | <u>0.5421</u> | **0.8349**    | <u>0.5324</u> | <u>0.8927</u> |
| MMA      | U         | Source           | <u>0.4531</u> | <u>0.6695</u> | <u>0.4963</u> | <u>0.7119</u> | <u>0.7825</u> | <u>0.8481</u>  | **0.6588**    | **0.7939**     | <u>0.5450</u> | <u>0.8342</u> | <u>0.5422</u> | <u>0.8952</u> |
| MMA      | Support   | Source           | <u>0.4629</u> | <u>0.6717</u> | <u>0.5041</u> | <u>0.7118</u> | **0.7845**    | <u>0.8423</u>  | **0.6373**    | **0.7497**     | <u>0.5380</u> | <u>0.8360</u> | <u>0.5267</u> | <u>0.8920</u> |
| MMA      | F         | Source           | **0.5532**    | **0.7352**    | **0.5969**    | **0.7739**    | **0.7774**    | <u>0.8322</u>  | <u>0.5319</u> | <u>0.6849</u>  | <u>0.5329</u> | <u>0.8388</u> | <u>0.4947</u> | <u>0.8829</u> |
| MMA      | F         | Random           | **0.4545**    | **0.6955**    | **0.4674**    | **0.6991**    | <u>0.7884</u> | <u>0.8445</u>  | <u>0.5435</u> | <u>0.6934</u>  | <u>0.5152</u> | **0.8358**    | <u>0.4745</u> | <u>0.8741</u> |
| Ours     | Z         | Source           | **0.4954**    | **0.6926**    | **0.5413**    | **0.7332**    | <u>0.7848</u> | **0.8543**     | <u>0.6373</u> | <u>0.7599</u>  | **0.5588**    | <u>0.8244</u> | **0.5638**    | <u>0.8921</u> |
| Ours     | S         | Source           | **0.5023**    | **0.6991**    | **0.5473**    | **0.7390**    | <u>0.7846</u> | **0.8538**     | <u>0.6419</u> | <u>0.7623</u>  | **0.5579**    | <u>0.8282</u> | **0.5647**    | **0.8953**    |
| Ours     | U         | Source           | **0.4887**    | **0.6948**    | **0.5404**    | **0.7378**    | **0.7849**    | **0.8494**     | <u>0.6452</u> | <u>0.7738</u>  | **0.5766**    | **0.8526**    | **0.5917**    | **0.9095**    |
| Ours     | Support   | Source           | **0.4892**    | **0.6931**    | **0.5338**    | **0.7337**    | **0.7845**    | **0.8477**     | <u>0.5965</u> | <u>0.7238</u>  | **0.5590**    | **0.8426**    | **0.5669**    | **0.9006**    |
| Ours     | F         | Source           | <u>0.5342</u> | <u>0.7327</u> | <u>0.5787</u> | <u>0.7701</u> | <u>0.7754</u> | **0.8390**     | **0.5902**    | **0.7151**     | **0.5827**    | **0.8547**    | **0.5838**    | **0.9008**    |
| Ours     | F         | Random           | <u>0.4471</u> | <u>0.6602</u> | <u>0.4540</u> | <u>0.6706</u> | **0.8057**    | **0.8645**     | **0.5981**    | **0.7555**     | **0.5264**    | <u>0.8337</u> | **0.4960**    | **0.8766**    |

Results average three matched training repetitions on the isolated query interval. Z, S and U use all 28 SMD devices in the mixed-learning panel and the same ten eligible devices as F in the fixed-event panel. Normal training uses all 28 devices, with identical target exposure for both initializations. The labeled support event stays fixed across repetitions. Sample standard deviations and device-level pairs accompany the table. Bold and underline mark the best and second distinct displayed means only for MMA and Ours at matched permissions and initialization.


<!-- END GENERATED adaptation -->

![Paired query AP effects. Error bars show sample standard deviations across training seeds.](figures/range_c_adaptation.svg)

On SMD the proposed U improves all four macro metrics against its own Z and S and against MMA U in every seed. The mean AP gains are +0.0123, +0.0139 and +0.0176, respectively. Relative to S, eighteen devices improve after averaging paired differences over seeds, ten decline and the median difference is +0.0081. Subtracting MMA's U−S effect from the proposed U−S effect leaves +0.0034 AP. One seed has a negative VUS-ROC interaction.

On PSM the proposed U exceeds MMA U by 0.0356 AP, while it loses to its own S on AP in each seed. SWaT mean AP is approximately unchanged relative to Z and S. Its VUS metrics remain below MMA U in every seed.

The difference between F and normal-support continuation measures the effect of adding the event ranking objective. Comparing the two F initializations instead measures the effect of prior normal-source learning at fixed support and replay permissions. Both estimates are conditional on the selected support events.

<!-- BEGIN GENERATED target_repeats -->

**Does multi-source initialization help target-normal training?** With the subsequent normal training held fixed, source initialization changes public AP by -0.0328, -0.0231, +0.0183 on PSM, SWaT and SMD, respectively. Complete MMA shows the same signs (-0.0376, -0.0215, +0.0131). On SMD both models benefit on all four measures. On SWaT the proposed model loses point AP and ROC-AUC while gaining slightly on both range measures.

**What does the labeled event add?** On the same three datasets, the proposed model's AP changes by +0.0450, -0.0091, +0.0237 against normal-support continuation and by +0.0388, -0.0094, +0.0240 against its frozen model. Source-initialized F changes AP by +0.0872, -0.0302, +0.0564 against random-initialized F under identical support and replay permissions. On PSM the labeled event helps the proposed model, yet its final AP (0.5342) remains below complete MMA F (0.5532). On SWaT the event lowers all four measures against normal support.

On the ten eligible SMD devices, the proposed F exceeds MMA F in 9 cases (mean AP difference +0.0499, median +0.0276). The effect of adding event supervision within the proposed model is more concentrated: 3 devices gain, 6 lose and 1 is unchanged. The median change is -0.0005 and the largest positive device contributes 56.0% of the summed gains. All repetitions share the same support event within a device.

<!-- END GENERATED target_repeats -->

**External mixed-learning reference.** We also compare frozen and mixed-learning LEFT scores for all 28 SMD devices and both other targets. In the single-run matched-index comparison (Appendix B), source-replay LEFT and the proposed U reach AP 0.5980 versus 0.4947 on PSM, 0.7861 versus 0.7873 on SWaT, and 0.5766 versus 0.5295 on SMD. LEFT uses width-specific source models, TEP+SMD sources for PSM/SWaT and TEP+HAI for SMD. Its native scores for a nonoverlapping W192 tile arrive at the end of that tile, up to 191 samples after an indexed point. The proposed model scores each trailing window endpoint. SMD additionally uses the coverage intersection because some LEFT tiles omit a final tail. These results establish an external adaptation reference with different training and availability permissions.

### 5.3 Matched structure and mechanisms

Table 3 compares the full model with ten matched alternatives. The time and Fourier controls fix the order at zero or one. The synchronous time control fixes both the order and the candidate delay at zero. It still learns a multivariate read with the same encoder, projections, normalization and loss. Its difference from the full model measures what adaptive coordinates and delayed access add beyond synchronous context. The self control excludes other channels from the order context and candidate access. Zero-lag keeps the temporal encoder and restricts candidates to lag zero. The group-mean control preserves Q/K and attention mass for each legal lag/visibility group, replacing values by their group average. It retains the multivariate set and group selection while removing receiver-specific weighting of different senders inside the same group. Two additional controls apply standard unit normalization or LayerNorm immediately after addition. Both operate on the 64 features of each patch. LayerNorm uses the population variance, a denominator offset of $10^{-5}$ inside the square root and no learned affine parameters. Unit normalization uses a norm floor of $10^{-12}$. Neither adds parameters. All read variants share the same initial trainable tensors, source schedule and validation criterion within a repetition. LayerNorm changes the scale at initialization even with zero read.

<!-- BEGIN GENERATED structure -->

**Table 3. Absolute performance of structural ablations.**

**Matched source training**

| Method   | Setting       | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:--------------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | Backbone      | MMA              | 0.4424        | 0.6156        | 0.4789        | 0.6565        | 0.7193        | 0.8176         | **0.5211**    | **0.7101**     | 0.4542        | 0.8403        | 0.4867        | 0.8962        |
| Ours     | Additive read | MMA              | 0.4761        | 0.6488        | 0.5221        | 0.6931        | 0.7096        | <u>0.8202</u>  | 0.4400        | 0.6613         | 0.4531        | <u>0.8609</u> | 0.5168        | 0.9064        |
| Ours     | Sync. time    | MMA              | 0.4815        | <u>0.6528</u> | 0.5236        | **0.6960**    | <u>0.7220</u> | **0.8217**     | <u>0.5123</u> | <u>0.6995</u>  | 0.4672        | 0.8493        | 0.4997        | 0.9013        |
| Ours     | Time          | MMA              | 0.4799        | 0.6496        | 0.5204        | 0.6925        | **0.7250**    | <u>0.8202</u>  | 0.4976        | 0.6833         | 0.4680        | 0.8549        | 0.5007        | 0.9053        |
| Ours     | Fourier       | MMA              | 0.4810        | 0.6467        | 0.5219        | 0.6899        | 0.7198        | 0.8169         | 0.5012        | 0.6816         | 0.4734        | 0.8575        | 0.5101        | 0.9081        |
| Ours     | Self only     | MMA              | 0.4461        | 0.6181        | 0.4817        | 0.6584        | 0.7184        | 0.8156         | 0.5078        | 0.6953         | 0.4547        | 0.8396        | 0.4857        | 0.8958        |
| Ours     | Zero lag      | MMA              | <u>0.4832</u> | **0.6533**    | 0.5204        | 0.6942        | 0.7164        | 0.8149         | 0.4929        | 0.6745         | 0.4692        | 0.8506        | 0.4997        | 0.9024        |
| Ours     | Group mean    | MMA              | 0.4742        | 0.6374        | 0.5158        | 0.6818        | 0.7203        | 0.8132         | 0.4994        | 0.6777         | 0.4639        | 0.8504        | 0.4960        | 0.9031        |
| Ours     | L2 norm       | MMA              | **0.4851**    | 0.6527        | **0.5271**    | <u>0.6957</u> | 0.7173        | 0.8176         | 0.4937        | 0.6769         | <u>0.4773</u> | **0.8617**    | 0.5176        | **0.9120**    |
| Ours     | LayerNorm     | MMA              | 0.4554        | 0.6386        | 0.4985        | 0.6812        | 0.7152        | 0.8143         | 0.4924        | 0.6803         | 0.4759        | 0.8601        | **0.5228**    | <u>0.9092</u> |
| Ours     | Full read     | MMA              | **0.4851**    | 0.6527        | <u>0.5270</u> | <u>0.6957</u> | 0.7173        | 0.8176         | 0.4939        | 0.6770         | **0.4774**    | **0.8617**    | <u>0.5177</u> | **0.9120**    |

All configurations use three matched source runs, the same pretrained backbone within a run and the same public time indices. SMD averages its 28 devices before averaging training repetitions. Full-precision means, sample standard deviations and paired contrasts accompany the table. Bold and underline mark the best and second distinct displayed means per column.


**System AUC on controlled perturbations**

| System comparison                      | MMA             | Group mean      | Proposed        |
|:---------------------------------------|:----------------|:----------------|:----------------|
| Eight-point weak change vs. clean      | 0.5017 ± 0.0003 | 0.5017 ± 0.0001 | 0.5013 ± 0.0005 |
| Extra delay vs. legitimate propagation | 0.6184 ± 0.0007 | 0.6171 ± 0.0017 | 0.6174 ± 0.0024 |
| Legitimate platform vs. clean          | 0.8784 ± 0.0311 | 0.8986 ± 0.1231 | 0.8847 ± 0.1071 |
| Legitimate propagation vs. clean       | 0.5557 ± 0.0034 | 0.5561 ± 0.0030 | 0.5570 ± 0.0040 |
| Violation vs. legitimate platform      | 0.4854 ± 0.0028 | 0.4843 ± 0.0198 | 0.5379 ± 0.0060 |

<!-- END GENERATED structure -->

Range restoration improves AP over addition in all nine dataset-by-repetition comparisons, with mean gains of 0.0090, 0.0077 and 0.0242 on PSM, SWaT and SMD. Relative to the fixed time and Fourier coordinates, the adaptive order improves mean AP on PSM and SMD but loses on SWaT. Restricting the read to zero lag reduces mean AP by 0.0019 on PSM and 0.0082 on SMD. Self-only reading sacrifices more on these datasets than removing candidate lags. The self control also removes the shared order context, so it measures joint access to other channels. The improvement does not extend to every metric. Across structural controls SMD exhibits the most consistent gains. Sender-specific binding shows positive four-metric public differences in SMD across seeds, and a positive public AP difference in PSM. SWaT AP favors the group-mean control. The independently trained group control and the earlier legal value-permutation intervention answer distinct questions. Neither establishes causal relationships.

**Testing the combined design.** Let $M_{ij}$ be a ranking metric with $i$ indicating adaptive order and $j$ indicating access to nonzero lags. All four cells retain multivariate reading. The total gain $M_{11}-M_{00}$ compares against synchronous time-domain reading. The interaction $(M_{11}-M_{01})-(M_{10}-M_{00})$ measures how much access to delayed candidates changes the effect of learning the coordinate. We pair observations within the same machine and training repetition before averaging. An interaction on a ranking metric need not imply a physical interaction between sensors. Appendix C reports the contrasts.

On SMD the full model exceeds the synchronous time-domain control in all four metrics in each repetition. The AP gain is 0.0101. The conditional gains are 0.0094 from adapting the coordinate when delays are available and 0.0082 from admitting delays under the adaptive coordinate. Both are positive in every repetition. The AP interaction averages 0.0074 but ranges from $-0.0007$ to $+0.0134$. The two conditional gains cannot simply be added. Across machines, 15 of 28 improve, the median change is 0.0034 and the three largest gains account for 56.9% of the sum of positive changes.

The contrast with PSM is informative. Synchronous reading already raises mean AP from 0.4424 to 0.4815. The additional 0.0036 from the full design changes sign across repetitions. On SWaT the full model loses 0.0048 AP and 0.0184 VUS-PR relative to synchronous reading. The VUS-PR interaction is positive there even though the combined change is negative. A positive interaction can therefore arise when combining two individually costly choices attenuates their losses.

The fixed platform contrast favors the proposed method over group-mean reading for persistent violations. Both models also score legitimate platforms above clean records. This last AUC measures sensitivity to a permitted change and cannot be interpreted as a false alarm rate. The eight-point $0.35\sigma$ edit produces near-chance system results. The original pulse test changes the receiver endpoint by approximately 0.589 under normal propagation and 1.503 under additional delay. Even a mean absolute endpoint magnitude score gives AUC 0.6286 and 0.6185 on the two banks. That comparison alone does not identify timing sensitivity.



**Balanced timing.** For each base trajectory, we pair the sender's early or late pulse with the receiver's early or late response, offset by the normal physical lag. EE and LL preserve alignment, while EL and LE perturb relative timing in opposite directions. EL and EE reproduce the original inputs. The two classes share each channel's complete edit multiset, which also matches their endpoint magnitude and energy multisets. We use 96 base records per bank, lag 4/8/16 and noise 0.04/0.4. All variants share normal background, noise, variable order and the five masks. The within-record interaction is
$$
D_{\rm rel}=\tfrac12(S_{\rm EL}+S_{\rm LE}-S_{\rm EE}-S_{\rm LL}).
$$
Intervals resample base records jointly across conditions. We normalize with the matched model and condition's independent clean score SD. An additive channel score has zero interaction even if its AUC differs slightly from 0.5.

<!-- BEGIN GENERATED timing -->

**Table 3a. Balanced timing diagnostic.** Cells show original bank / same-process repeat. Learned rows average three frozen source seeds over six conditions. Local AUC uses known receiver identity. Scaled D is the mean interaction divided within condition by independent clean SD.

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

**Localization, reading and scoring.** In the receiver-hidden views of the clean records, the true candidate is legal in about 46–81% of views, varying by bank and lag. A history-only correlation diagnostic ranks the true pair first whenever it is both legal and estimable with at least sixteen jointly visible pre-patch samples in this generator. The original attention diagnostic used the full legal candidate pool. Restricting both rankers to exactly the same non-self, legal, estimable candidates gives mean top-one attention frequencies of 0%, 3.57% and 0% at lags 4, 8 and 16. With the sender fixed and the same estimability restriction on lags, these become 0%, 31.00% and 0%. Historical correlation places the true candidate first in every comparable case. The linear-key contribution $q^\top K_e e_d/4$ is shared by all lags of sender $d$ and cancels in within-sender logit differences. Other token features can still distinguish lags. The read changes the receiver endpoint prediction by a mean absolute 0.043–0.054 across frozen seeds and banks. Per-channel interactions show small, mixed receiver effects after the unchanged score aggregation.

A fixed-embedding visibility test on the unbalanced inputs found +0.0353 and +0.0359 system AUC for the known-normal conditional predictor when the arrived peers were opened, with near-zero changes for the frozen detector. Its separate weak-change comparison stayed close to chance even for the conditional predictor. The balanced analysis above further isolates relative timing from marginal amplitude.

**What is specific to the restoration rule?** We replaced only the head input in the trained model on held-out normal source windows. Across 1,471,680 patch vectors from the two views and five masks, the mean encoder norm was 0.9999844 (minimum 0.9996833). These are repeated views of 62 windows per training run. Unit normalization changed the final score by $2.27\times10^{-6}$ on average and at most $1.49\times10^{-5}$. LayerNorm changed it by 2.65 on average, consistent with centering and a typical radius near $\sqrt{64}$.

For each minibatch we computed $\|g_{\rm alternative}-g_{\rm full}\|/\|g_{\rm full}\|$ for the entire training objective averaged over the five masks. The median for unit normalization was 0.119 at the encoder output and 0.000062 at the read output. The medians for encoder, read and head parameters were 0.000202, 0.000281 and 0.000146. This attenuation agrees with the radial derivative in Section 4.3. Small differences at fixed weights do not determine the outcome of retraining.

<!-- BEGIN GENERATED postread -->

Relative to unit normalization, restoring the encoder radius changes mean AP by -0.000006, +0.000006, +0.000022 on PSM, SWaT and SMD, with 6 of nine paired differences positive. Relative to LayerNorm, restoring the encoder radius changes mean AP by +0.029687, +0.002049, +0.001472 on PSM, SWaT and SMD, with 7 of nine paired differences positive.

**Table 4. Full read minus each trained normalization control.** Means and sample standard deviations use the three paired source runs.

| Comparator   | Dataset   | AP                   | ROC-AUC              | VUS-PR               | VUS-ROC              |
|:-------------|:----------|:---------------------|:---------------------|:---------------------|:---------------------|
| Unit norm    | PSM       | -0.000006 ± 0.000106 | -0.000005 ± 0.000063 | -0.000047 ± 0.000243 | -0.000021 ± 0.000100 |
| Unit norm    | SWaT      | +0.000006 ± 0.000040 | -0.000007 ± 0.000049 | +0.000220 ± 0.000419 | +0.000017 ± 0.000118 |
| Unit norm    | SMD       | +0.000022 ± 0.000059 | +0.000017 ± 0.000019 | +0.000093 ± 0.000274 | +0.000015 ± 0.000026 |
| LayerNorm    | PSM       | +0.029687 ± 0.004753 | +0.014099 ± 0.006912 | +0.028519 ± 0.001499 | +0.014559 ± 0.005567 |
| LayerNorm    | SWaT      | +0.002049 ± 0.008176 | +0.003353 ± 0.006997 | +0.001564 ± 0.020066 | -0.003356 ± 0.016061 |
| LayerNorm    | SMD       | +0.001472 ± 0.009983 | +0.001649 ± 0.005919 | -0.005039 ± 0.009523 | +0.002827 ± 0.004907 |

<!-- END GENERATED postread -->

The AP difference from unit normalization changes sign across repetitions in every dataset. The largest absolute single-run AP difference is below 0.00013. Across SMD machines, the mean paired AP differences span approximately −0.00042 to +0.00024. These data support scale control relative to unrestricted addition, with no material evidence that adapting the radius to the encoder adds detection value over unit normalization. This is an empirical comparison at the tested widths and training budget, without a formal equivalence margin. LayerNorm also changes the feature mean and typical radius. Its PSM AP deficit coexists with a higher SMD VUS-PR and a higher SWaT VUS-ROC.

### 5.4 Cost of the read

The sensor count affects the number of candidate comparisons even though it does not affect parameter count. Write $L=|\mathcal L|$, $B=4$ for the number of bands, $d=16$ for the query width, $D=64$ for the encoder width, and $d_t=89$ for the token width. For each of ten views, the model builds a shared transform per patch, applies it to $JL$ slices, projects the sender tokens and compares $J$ receivers to $JL$ keys in each band. The additional dense arithmetic scales as
$$
O\!\left(10M\left[P^3+JLP^2+BJLd_t d+BJ^2Ld+JD^2\right]\right).
$$
The $J^2$ term distinguishes this computation from the channel-shared backbone, whose work grows linearly in $J$ for fixed patch count and width. The explicit candidate tokens occupy $O(MBJLd_t)$ space per view per example. Materializing all attention weights would require $O(MBJ^2L)$ more space. The implementation uses scaled dot-product attention, which need not store the full matrix.

<!-- BEGIN GENERATED efficiency -->

**Table 5. Inference at native context lengths.** FP32 on one NVIDIA A40, with 20 warm-up and 100 synchronized timed calls. Median and P95 are milliseconds per batch, rate is input windows per second and MiB is peak allocated device memory. MMAC counts selected dense products in millions per window. Dashes indicate missing comparable arithmetic counts.

| Method    | Length   | J   | Batch   | Params    | MMAC   | Median   | P95   | Rate    | MiB    |
|:----------|:---------|:----|:--------|:----------|:-------|:---------|:------|:--------|:-------|
| MMA       | 192      | 25  | 1       | 170,080   | 578.3  | 27.73    | 28.60 | 35.83   | 10.02  |
| MMA       | 192      | 25  | 32      | 170,080   | 578.3  | 27.63    | 28.26 | 1174.52 | 48.21  |
| MMA       | 192      | 31  | 1       | 170,080   | 717.1  | 17.23    | 17.84 | 57.70   | 10.31  |
| MMA       | 192      | 31  | 32      | 170,080   | 717.1  | 31.37    | 31.54 | 1018.74 | 58.85  |
| MMA       | 192      | 38  | 1       | 170,080   | 879.0  | 17.15    | 17.45 | 58.03   | 10.65  |
| MMA       | 192      | 38  | 32      | 170,080   | 879.0  | 38.25    | 38.54 | 835.38  | 69.73  |
| Ours      | 192      | 25  | 1       | 180,533   | 912.8  | 51.51    | 58.85 | 19.06   | 16.31  |
| Ours      | 192      | 25  | 32      | 180,533   | 912.8  | 61.14    | 61.47 | 522.73  | 249.87 |
| Ours      | 192      | 31  | 1       | 180,533   | 1151.6 | 54.76    | 55.99 | 18.20   | 18.87  |
| Ours      | 192      | 31  | 32      | 180,533   | 1151.6 | 75.12    | 75.50 | 425.98  | 332.69 |
| Ours      | 192      | 38  | 1       | 180,533   | 1440.0 | 54.55    | 59.27 | 18.02   | 22.23  |
| Ours      | 192      | 38  | 32      | 180,533   | 1440.0 | 93.87    | 94.71 | 340.65  | 440.39 |
| TimeRadar | 100      | 25  | 1       | 1,636,043 | —      | 15.81    | 16.66 | 62.76   | 86.63  |
| LEFT      | 192      | 25  | 1       | 4,519,985 | —      | 12.09    | 12.44 | 82.57   | 37.61  |
| LEFT      | 192      | 25  | 32      | 4,519,985 | —      | 9.12     | 14.03 | 3118.06 | 114.67 |

At 25 channels and batch size one the full read costs 1.58 times the backbone's counted arithmetic and 1.86 times its median latency. The detector and MMA each score one endpoint per window using five mask pairs. TimeRadar uses ten reconstructions for its variance statistic. LEFT returns a retrospective tile of scores and includes its host reduction. These timing units cannot be converted directly to a ranking of online alarm rates.

<!-- END GENERATED efficiency -->



<!-- TABLE PAGE -->

## 6. Discussion

The most consistent public gains on PSM and SMD come from the complete contextual read relative to the channel-shared backbone. Unit normalization reproduces nearly the same gains. The evidence therefore favors controlling the scale of the read while preserving its direction, with little basis for attributing the improvement to the precise radius formula. The repeated SMD mixed-target gain survives the matched source-only control. Its smaller interaction against MMA indicates that ordinary mixed target training also contributes without the added reading. PSM and SWaT delimit the transfer claim. Changing the initialization while keeping target-normal training identical raises AP on SMD and lowers it on PSM and SWaT. Event supervision likewise has different effects across targets. On SMD the full detector exceeds MMA F on nine of ten devices, even though the addition of a labeled event improves only three devices over normal-support continuation. These comparisons distinguish the performance of the complete detector from the incremental value of supervision.

Fractional order and candidate lag affect different operations. The former changes which coefficients share a band. The latter changes which observations can be compared. A unitary rotation alone creates no information. The limited band projections, masked attention and learned head are what can make a change of coordinates consequential. SMD supports using both operations beyond synchronous context. The contrast is small on PSM and reverses on SWaT and SKAB. Earlier processing of an observation in the encoder can still convey temporal context in the zero-lag models. The factorial comparison isolates explicit candidate delays, not all temporal information. The weak-change AUC near chance, small extra-delay effect, and separation of legitimate platforms from clean records constrain the interpretation. Attention patterns alone do not demonstrate delay selectivity. PSM, SWaT, SMD and the generator banks have prior development exposure. The transfer protocol for SKAB was fixed before any model scores were computed. A repeat from the same generator measures sampling stability within that model.

A separate receiver-conditioned control with all arrived peer observations retained SMD detection but gave no repeatable improvement in the unbalanced delay test. It also assigned greater relative evidence to legitimate platforms. Thus missing observations are one contributor to the mechanism gap. Learning a joint relationship and making its violation visible in the final score remain distinct requirements. All transfer results in Table 2 retain the original complementary masks.

## 7. Conclusion

Lag-aligned fractional Fourier reading with range restoration improves matched public detection on PSM and SMD, and the SMD gain from mixed target exposure survives a source-only control across three seeds. Fixed-event training gives a further SMD advantage over complete MMA, with concentrated gains from the event itself. The advantage over the backbone does not persist in average precision on SKAB. The balanced timing comparison separates these empirical gains from mechanism selectivity. The learned score does not reliably distinguish lag violations after matching marginal edits, although legal history contains the generating relationship. More selective use of that relationship and robust detection of weak departures remain open.

## References

::: {#refs}
:::

## Appendix A. Implementation and interpretation

The encoder, reconstruction head design and patch contrast follow the authors' MMA implementation [@mma2024]. We use its common-channel configuration without within-window instance normalization or dynamic anomaly removal. The discrete eigenbasis and order indices follow the torch-frft implementation [@trainablefrft2024]. The view-specific extraction, visibility restrictions, lag and band tokens, receiver read, and rescaling are implemented around that backbone. The reported MMA numbers use the same preprocessing, evaluation masks and score as our detector.

We treat a device as the unit of aggregation in SMD. Within each training repetition, we compute metrics independently and take their unweighted mean before comparing repetitions. We use a sample standard deviation across three repetitions, including for paired differences. Fixed-event repetition assesses optimization variability conditional on one support selection. The public results use the common test indices. The query comparisons exclude adaptation and support footprints, so their absolute values generally differ from those in the public comparison.

**Arithmetic conventions.** We count a real multiply-accumulate as one MAC. We count every invoked linear map from its actual output size times its input width, including the original and reconstructed embeddings used in scoring. To this we add
$$
10M(2P^3+2JLP^2+2BJ^2Ld)
$$
for real and imaginary basis products, transform applications, and attention logits and weighted values. This is a dense-equivalent count including padded candidate slots. Phase evaluation, elementwise scaling of the basis, nonlinearities, softmax, normalization, masks and memory transfers are excluded. The count is not total floating-point work. Times include synchronization, using device-resident inputs. The three widths correspond to PSM, SWaT and SMD. We measure external implementations at PSM width only. For TimeRadar, the order calculation pools the input batch, so we use one window at a time. Latencies are measured on a shared host with the timed GPU free of competing jobs at the start and end. Small-batch latencies can vary with host scheduling.

<!-- TABLE PAGE -->

## Appendix B. Single-run sensitivity and external transfer

For sensitivity, Table B1 gives one of the three repetitions separately. The main text uses matched repetitions for inference about training variability. The normal-training control with replay has a different training permission from target-only normal training. On PSM, event supervision increased the proposed model's AP by 0.0322 in this repetition, while complete MMA F exceeded the proposed F by 0.0522. On the ten eligible SMD devices, the corresponding event increment was 0.0262, with three gains, six losses and one tie; one device supplied 55.5% of the positive sum.

<!-- BEGIN GENERATED archive_support -->

**Table B1. Fixed support and normal training with replay in one repetition.**

**Fixed-event cohort**

| Method   | Setting    | Initialization   | PSM AP   | PSM ROC-AUC   | PSM VUS-PR   | PSM VUS-ROC   | SWaT AP   | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP   | SMD ROC-AUC   | SMD VUS-PR   | SMD VUS-ROC   |
|:---------|:-----------|:-----------------|:---------|:--------------|:-------------|:--------------|:----------|:---------------|:--------------|:---------------|:---------|:--------------|:-------------|:--------------|
| MMA      | F          | Source           | 0.5720   | 0.7465        | 0.6168       | 0.7846        | 0.7815    | 0.8347         | 0.5443        | 0.6978         | 0.5353   | 0.8422        | 0.4988       | 0.8847        |
| MMA      | S          | Source           | 0.4397   | 0.6463        | 0.4807       | 0.6874        | 0.7849    | 0.8484         | 0.6420        | 0.7732         | 0.5379   | 0.8329        | 0.5271       | 0.8910        |
| MMA      | U          | Source           | 0.4545   | 0.6718        | 0.4968       | 0.7141        | 0.7828    | 0.8478         | 0.6572        | 0.7921         | 0.5436   | 0.8321        | 0.5397       | 0.8945        |
| MMA      | Z          | Source           | 0.4331   | 0.6418        | 0.4731       | 0.6828        | 0.7854    | 0.8499         | 0.6487        | 0.7862         | 0.5383   | 0.8346        | 0.5268       | 0.8922        |
| MMA      | Support    | Source           | 0.4640   | 0.6715        | 0.5043       | 0.7120        | 0.7849    | 0.8424         | 0.6362        | 0.7469         | 0.5364   | 0.8363        | 0.5242       | 0.8920        |
| Ours     | F          | Source           | 0.5198   | 0.7177        | 0.5603       | 0.7549        | 0.7742    | 0.8409         | 0.5752        | 0.7155         | 0.5845   | 0.8545        | 0.5855       | 0.9028        |
| Ours     | S          | Source           | 0.5010   | 0.7006        | 0.5484       | 0.7416        | 0.7857    | 0.8512         | 0.6439        | 0.7609         | 0.5572   | 0.8337        | 0.5660       | 0.8975        |
| Ours     | U          | Source           | 0.4947   | 0.7034        | 0.5481       | 0.7462        | 0.7873    | 0.8478         | 0.6406        | 0.7600         | 0.5783   | 0.8485        | 0.5912       | 0.9076        |
| Ours     | Z          | Source           | 0.4894   | 0.6907        | 0.5380       | 0.7330        | 0.7882    | 0.8537         | 0.6438        | 0.7618         | 0.5588   | 0.8349        | 0.5680       | 0.8988        |
| Ours     | Support    | Source           | 0.4876   | 0.6925        | 0.5321       | 0.7334        | 0.7888    | 0.8499         | 0.6347        | 0.7465         | 0.5583   | 0.8435        | 0.5678       | 0.9021        |
| Ours     | F          | Random           | 0.4517   | 0.6606        | 0.4543       | 0.6661        | 0.8165    | 0.8756         | 0.6220        | 0.7682         | 0.5260   | 0.8374        | 0.4971       | 0.8790        |
| MMA      | N + replay | Source           | —        | —             | —            | —             | 0.7836    | 0.8475         | 0.6558        | 0.7897         | —        | —             | —            | —             |
| Ours     | N + replay | Source           | —        | —             | —            | —             | 0.7806    | 0.8480         | 0.6374        | 0.7594         | —        | —             | —            | —             |

One development repetition, with the original support events and ten eligible SMD devices. The normal training diagnostic with source replay is available on SWaT. Its permission differs from the target-only normal training in Table 2.


<!-- END GENERATED archive_support -->

LEFT's retrospective availability, width-specific source pools and exposure are detailed in Section 5.2. All entries below use the same time indices within each device.

<!-- BEGIN GENERATED archive_left -->

**Table B2. External adaptation on common query indices.**

**Common retrospective coverage**

| Method   | Setting    | Initialization   | PSM AP   | PSM ROC-AUC   | PSM VUS-PR   | PSM VUS-ROC   | SWaT AP   | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP   | SMD ROC-AUC   | SMD VUS-PR   | SMD VUS-ROC   |
|:---------|:-----------|:-----------------|:---------|:--------------|:-------------|:--------------|:----------|:---------------|:--------------|:---------------|:---------|:--------------|:-------------|:--------------|
| LEFT     | Z          | Source           | 0.5048   | 0.7248        | 0.5162       | 0.7359        | 0.7914    | 0.8423         | 0.6308        | 0.7341         | 0.5592   | 0.8740        | 0.6034       | 0.9162        |
| LEFT     | U only     | Source           | 0.5825   | 0.7698        | 0.5901       | 0.7825        | 0.7800    | 0.8416         | 0.6329        | 0.7446         | 0.5722   | 0.8893        | 0.6185       | 0.9250        |
| LEFT     | U + replay | Source           | 0.5980   | 0.7680        | 0.5975       | 0.7832        | 0.7862    | 0.8419         | 0.6339        | 0.7402         | 0.5766   | 0.8967        | 0.6231       | 0.9283        |
| MMA      | Z          | Source           | 0.4331   | 0.6418        | 0.4731       | 0.6828        | 0.7854    | 0.8499         | 0.6487        | 0.7862         | 0.4982   | 0.8424        | 0.5276       | 0.8997        |
| MMA      | U          | Source           | 0.4545   | 0.6718        | 0.4968       | 0.7141        | 0.7828    | 0.8478         | 0.6572        | 0.7921         | 0.5093   | 0.8521        | 0.5434       | 0.9073        |
| MMA      | S          | Source           | 0.4397   | 0.6463        | 0.4807       | 0.6874        | 0.7849    | 0.8484         | 0.6420        | 0.7732         | 0.4985   | 0.8415        | 0.5279       | 0.8988        |
| Ours     | Z          | Source           | 0.4894   | 0.6907        | 0.5380       | 0.7330        | 0.7882    | 0.8537         | 0.6438        | 0.7618         | 0.5124   | 0.8519        | 0.5456       | 0.9072        |
| Ours     | U          | Source           | 0.4947   | 0.7034        | 0.5481       | 0.7462        | 0.7873    | 0.8478         | 0.6406        | 0.7600         | 0.5295   | 0.8695        | 0.5689       | 0.9201        |
| Ours     | S          | Source           | 0.5010   | 0.7006        | 0.5484       | 0.7416        | 0.7857    | 0.8512         | 0.6439        | 0.7609         | 0.5120   | 0.8525        | 0.5456       | 0.9081        |

One training repetition for each method. The time indices agree within each device. LEFT scores are retrospective by up to 191 samples and its width-specific networks have different source pools and exposures. SMD uses all 28 devices on the per-device intersection.


<!-- END GENERATED archive_left -->

<!-- TABLE PAGE -->

## Appendix C. Paired structural comparisons

**Table C1. Effects of the coordinate and the delay set.** Entries are paired changes in the original metric units, followed by sample standard deviations over three training repetitions. Positive changes favor the addition named in the row. Each SMD estimate first averages the differences for all 28 machines. The full model and the three restricted reads use the same normal-source selection rule. Table 3 gives their absolute scores.

<!-- BEGIN GENERATED paired -->

| Dataset / contrast | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | ---: | ---: | ---: | ---: |
| PSM / Coordinate at zero lag | +0.0017 (0.0110) | +0.0005 (0.0058) | -0.0033 (0.0091) | -0.0018 (0.0058) |
| PSM / Coordinate with lags | +0.0051 (0.0121) | +0.0031 (0.0087) | +0.0067 (0.0170) | +0.0032 (0.0090) |
| PSM / Lags in time | -0.0016 (0.0057) | -0.0032 (0.0040) | -0.0033 (0.0093) | -0.0035 (0.0048) |
| PSM / Lags with adaptive order | +0.0019 (0.0055) | -0.0006 (0.0039) | +0.0067 (0.0021) | +0.0015 (0.0045) |
| PSM / Joint gain | +0.0036 (0.0064) | -0.0001 (0.0068) | +0.0034 (0.0079) | -0.0003 (0.0062) |
| PSM / Interaction | +0.0035 (0.0031) | +0.0026 (0.0078) | +0.0099 (0.0079) | +0.0050 (0.0093) |
| SWaT / Coordinate at zero lag | -0.0056 (0.0015) | -0.0068 (0.0043) | -0.0194 (0.0008) | -0.0250 (0.0091) |
| SWaT / Coordinate with lags | -0.0077 (0.0037) | -0.0025 (0.0029) | -0.0037 (0.0074) | -0.0064 (0.0066) |
| SWaT / Lags in time | +0.0030 (0.0044) | -0.0015 (0.0042) | -0.0147 (0.0116) | -0.0162 (0.0112) |
| SWaT / Lags with adaptive order | +0.0009 (0.0018) | +0.0028 (0.0076) | +0.0010 (0.0058) | +0.0025 (0.0052) |
| SWaT / Joint gain | -0.0048 (0.0017) | -0.0041 (0.0047) | -0.0184 (0.0051) | -0.0226 (0.0046) |
| SWaT / Interaction | -0.0021 (0.0053) | +0.0043 (0.0071) | +0.0157 (0.0072) | +0.0187 (0.0154) |
| SMD / Coordinate at zero lag | +0.0020 (0.0061) | +0.0013 (0.0028) | +0.0000 (0.0092) | +0.0011 (0.0011) |
| SMD / Coordinate with lags | +0.0094 (0.0012) | +0.0069 (0.0027) | +0.0170 (0.0046) | +0.0067 (0.0019) |
| SMD / Lags in time | +0.0007 (0.0048) | +0.0056 (0.0058) | +0.0010 (0.0072) | +0.0041 (0.0036) |
| SMD / Lags with adaptive order | +0.0082 (0.0043) | +0.0112 (0.0007) | +0.0180 (0.0084) | +0.0096 (0.0015) |
| SMD / Joint gain | +0.0101 (0.0038) | +0.0125 (0.0033) | +0.0180 (0.0031) | +0.0108 (0.0022) |
| SMD / Interaction | +0.0074 (0.0073) | +0.0056 (0.0054) | +0.0170 (0.0136) | +0.0056 (0.0030) |

<!-- END GENERATED paired -->

The first two rows for each dataset change only the coordinate. The next two change only the available delays. The joint gain compares the two diagonal cells. The interaction is the second coordinate effect minus the first, equivalently the second delay effect minus the first. Standard deviations describe run-to-run variation with the datasets held fixed. These contrasts do not partition the detector's average precision into additive contributions.

![Paired AP effects. Circles show the three individual repetitions and diamonds give their means. The horizontal lines span the observed range. Each bar in the last panel gives the mean paired difference for one SMD machine. Devices are ordered by that difference.](figures/range_c_factorial.svg)
