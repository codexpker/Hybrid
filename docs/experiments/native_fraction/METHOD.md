# A native multivariate fractional-coordinate predictive density

## Why estimate a density?

A small displacement can carry different evidence in a normally quiet direction and a direction with large natural variation. A unitary fractional Fourier transform preserves Euclidean energy. Rotation alone therefore cannot make a residual larger in Euclidean norm. We learn the conditional mean and directional precision of the next eight observations. The detection statistic is their Gaussian surprisal under that prediction. This yields a testable consequence: a learned rotation should improve detection relative to both fixed coordinate systems under an otherwise matched learning procedure. A second test removes directional precision while retaining the adaptive encoder.

The network is implemented independently of the official TimeRadar, LEFT, TimesFM and Monash+ checkpoints. It uses the eigensystem and mode-index constructors from **torch-frft 0.8.1** for the unitary discrete FRFT. The order predictor, multivariate attention, predictive density and adaptation protocol are project implementations. The archived data, role and evaluation implementations supply the experimental infrastructure. [Design precedents](RELATED.md) · [Executable model](../../../src/hybrid_tsad/native_fraction/model.py)

## Conditioning information and coordinates

For endpoint \(t\) the observation to score is \(y_{c}=x_{t-7:t,c}\). History is the preceding 64 observations \(x_{t-71:t-8,c}\) in the same record and role. Fit-derived archived standardization is applied before window extraction. Each channel's history is centered at its own mean \(m_c\) and divided by \(s_c=(\operatorname{var}_0(x_c)+0.01)^{1/2}\). The embedding also receives \(\operatorname{asinh}(m_c)\) and \(\log s_c\). Predictions return to these input units. The eight-point score first becomes available at \(t\); it supplies one score at this endpoint. History and scored blocks overlap between successive endpoints.

Candidate contexts use lengths \(n\in\{8,16,32\}\) and offsets \(\ell\in\{0,4,8\}\) before the history boundary. Contiguous averaging gives eight bins per token. These offsets refer to **input samples**. For length 32, each bin averages four observations, so token coordinates represent different durations across scales. Scale and offset embeddings distinguish these contexts.

A two-layer network maps four permutation-invariant history summaries to \(a=.05+.90\sigma(f)\). The summaries average channel-level transformed mean, log scale, final-eight normalized mean and mean absolute first difference. All channels and patches in that window use the same \(a\). With the library's real orthonormal eigenvectors \(E\) and mode indices \(m_k\),
\[
D_a=E\,\mathrm{diag}(\exp(-i\pi a m_k/2))E^\top=R_a+iI_a.
\]
Each token projects its eight real and eight imaginary coefficients and its two level features into 24 dimensions. A receiver query from its own immediate eight-point token attends to keys and values over every sender, scale and offset. Softmax normalizes their joint dot products, with a learned same-channel bias. There are no fixed channel IDs. This implements directed predictive dependence; the weights alone do not identify a physical link or a lag.

## Observation model, objective and score

From the receiver's immediate token and attention output, a shared decoder predicts eight innovations \(v_c\) and eight spectral coefficients \(d_c\). Set \(\mu_c=x_{t-8,c}+s_cv_c\) and \(\lambda_{ck}=\exp(3\tanh(d_{ck}/3))\). For real \(r_c=(y_c-\mu_c)/s_c\), use
\[
P_c=R_a^\top\operatorname{diag}(\lambda_c)R_a+
     I_a^\top\operatorname{diag}(\lambda_c)I_a,\quad
L_c=\frac{r_c^\top P_cr_c-\log\det P_c}{16}+\log s_c .
\]
Positive weights and unitarity give \(e^{-3}\|u\|^2\le u^\top P_cu\le e^3\|u\|^2\). This is a normalized eight-dimensional real Gaussian negative log likelihood per coordinate, omitting the common \(\frac12\log(2\pi)\). The determinant belongs to the real precision, and the input-scale Jacobian is retained. Correlation across the eight future positions is modeled within each receiver. Channel dependence enters through history conditioning; the density does not estimate a full contemporary cross-channel covariance.

Source learning minimizes the mean \(L_c\) over windows and receivers. Deployment scores \(S_t=\max_c L_c\). This makes the receiver aggregation explicit, with sensitivity to variable count and changing background volatility. A segment that remains abnormal but becomes predictable from its recent history can receive low surprisal. The order has gradient paths through history tokens and through the precision quadratic and determinant. When all \(\lambda\) agree, the precision rotation cancels exactly. [Numerical checks](density_checks.json)

## Normal training and transfer

| Mode | Initialization and data | Update and selection |
|---|---|---|
| Source / Z | Fresh parameters. TEP fault-free and HAI normal FIT with disjoint normal SELECT, all original channels | 480 AdamW steps, logical batch 32 with 16 windows from each source. Uniform record then uniform legal start. Earliest minimum normal SELECT NLL at 0, 80, …, 480. Z uses these weights unchanged. |
| N | Either fresh or source-selected weights. Target normal training data | 240 full-network steps, batch 32, earliest minimum at 0, 80, 160, 240. Paired plans and SELECT. PSM/SWaT reuse their archived normal FIT/SELECT/scaler. SMD trains one shared normal model per seed with uniform machine sampling, first 60% of each normal training record for FIT/scaler and next 20% for SELECT. |
| U | Independently from Z. Archived mixed target U-FIT, 16 numerical windows per step | 2,000 steps of bounded location/precision adaptation. No target labels. Fixed final state. |
| F | Independently from Z. Archived single labeled event and normal support | 240 fixed steps, same four coefficients. Gaussian normal fit, event/normal ranking and source retention. Includes normal-only continuation and a seed-2025 random-network F control. |

Normal training uses learning rate .001, 10% linear warmup, weight decay .0001 and gradient norm limit 3. All source/normal comparisons share parameter construction, the per-seed normal window stream and the fixed normal SELECT panel (64 windows per domain). Seeds 2025–2027 independently vary initialization and training window draws. Normal validation may select step zero. N uses independent normal FIT/SELECT roles and discloses the archived scaler's scope. Public baseline permissions can differ. Target QUERY labels are read only by the evaluator after fitting. All three public domains have earlier development exposure.

For U/F define \(u_c=\tanh(\log s_c)\), \(b_c=\tanh(\theta_0+\theta_1u_c)\), \(g_c=2\tanh(\theta_2+\theta_3u_c)\). The adapted mean is \(\mu'_c=\mu_c+s_cb_c\mathbf1\), precision is \(e^{g_c}P_c/s_c^2\); \(\theta=0\) recovers the parent. These four parameters are shared over receivers. All other parameters remain frozen. Let \(k_c=\mathbf1^\top P_c\mathbf1\) and \(Q'_c=e^{g_c}(r_c-b_c\mathbf1)^\top P_c(r_c-b_c\mathbf1)\). Deployment always uses the same Gaussian score. Mixed U learns conditional location and precision using the heavy-tailed surrogate
\[
L_U=(12\log(1+Q'_c/4)-\log\det P_c-8g_c)/16+\log s_c .
\]
The source-preservation penalty in both U and F is the exact per-coordinate Gaussian KL from frozen to adapted prediction,
\([8(e^{g_c}-1-g_c)+e^{g_c}b_c^2 k_c]/16\).
A reproducible normal FIT bank contains 256 windows per source. Eight windows per source are sampled with replacement per step. Moderate or persistent anomalies can still change the fitted target distribution.

F minimizes adapted Gaussian NLL on normal support plus the source KL and the existing weighted mean of \(\mathrm{softplus}(1+S_{\rm neg}-S_{\rm pos})\). Removing the ranking term yields the normal-support control. Random-network F uses the same normal-source replay permissions for the KL but receives no source parameter training. Both adaptive modes use four-coefficient Adam, .003 learning rate, 10% linear warmup, final endpoint. Closed-form gradients on sufficient statistics are verified against finite differences. [Adaptation code](../../../src/hybrid_tsad/native_fraction/adapt.py)

## Comparisons and inferential scope

Pure time and fixed Fourier hold \(a=0,1\) throughout the token encoder and density. They retain the same network layout and normal window budget. Their order MLP is inactive, and the pure-time imaginary inputs vanish. Source arms are retrained independently under their constraints. Single fine scale, immediate offset, receiver-only attention and isotropic precision controls use seed 2025 on PSM and SWaT. The receiver-only control retains the variable-pooled order predictor. All three coordinate systems run on every machine at all three seeds. Sealed weak edits, strict propagation, extra response delay and changed self recurrence enter controlled evaluation only. The complete models score all receivers with no generator IDs.

The public common panel, isolated QUERY, and support-eligible QUERY subset have separate identities. In SMD these include 28, 28 and 10 machines respectively; no F scores are imputed for the other 18. Tables average devices first and repeat statistics second. There is one legal support event per eligible task. The recurrent public targets and controlled bank are development evidence. No new operational thresholds were fitted. [Three groups of results](RESULTS.md)
