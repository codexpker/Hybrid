# A common operating state for receiver response and conditional uncertainty

## What changes

At a scoring endpoint the receiver's last eight observations are hidden. Sixty-four preceding points are visible for every variable. Already arrived values of other channels can serve as senders. The old receiver added a state-dependent recipient level while subtracting only the sender's source origin from the observed sender. Even a sender at its own state-conditioned normal level could trigger a response. The old precision also had no direct input describing the relations used by the forecast. We train a single composite conditional distribution that addresses both discrepancies. We keep the physical lag bank and a single system score.

## Common conditional reference

An unmixed per-channel historical encoder reads mean-centered multiscale time patches (8, 16 and 32), preserves receiver scale, and maps each channel to a role \(h_j\). Its source-trained origin \(o_j\) and loading \(a_j\in\mathbb R^4\) are invariant to a constant shift of that channel over the entire history. The independent peer descriptors additionally receive historical absolute level and scale. Before cross-variable pooling, exclude \(c\). The common state for this entire conditional forecast is
\[
 z=z_{-c}+\tanh B[z_{-c};1],\qquad L_{j|-c}=o_j+a_j^\top z.
\]
The receiver uses \(L_{c|-c}\); every candidate sender in its equation uses \(L_{j|-c}\) with **that same** \(z\). No sender-specific \(z_{-j}\) enters the calculation. Source-learned maps are stable across windows, while their context-dependent values are evaluated anew at the endpoint. For an aligned sample at \(i-\ell\) the reference is the operating level for the same forecast block. This assumes the slow state can be held constant over the eight leads and the offsets 0, 4, 8 and 16. It is an endpoint conditional reference, not a separately observed state at each earlier lag.

At each lag, use the strongest distinct historical sender and its signed affine slope \(k_\ell\). Estimate the slope on receiver indices 16–47 and validate it on indices 48–63 using the aligned sender. Let \(r_\ell\) be the validation MSE of the centered response divided by the receiver history variance plus .01. Let \(u_\ell\) be the corresponding energy with zero peer prediction. Ties and candidates with \(r_\ell\ge u_\ell\) are ineligible. Past sender leverage is \(v_\ell=(1+\mathrm{mean}_{\mathrm{valid}}[(x_j-\bar x_{j,\mathrm{fit}})/s_{j,\mathrm{fit}}]^2)/32\). Define \(k'_\ell=k_\ell/(1+r_\ell(1+v_\ell))\) on eligible edges and zero otherwise. These quantities use history alone. Unlike the previous design, endpoint amplitude cannot change this reliability when an aligned sender value is substituted.

A learned softmax competes across the eligible lag descriptors and an explicit zero-response option with a receiver-role logit. Let \(\alpha_\ell\) denote the resulting edge mass. If all edges abstain, the null option receives all mass. Let \(g\) be the signed, bounded receiver response gain. The normal forecast and innovation are
\[
 \mu_{ci}=L_{c|-c}+d_{ci}+g\sum_\ell\alpha_\ell k'_\ell(x_{j,i-\ell}-L_{j|-c}),
 \qquad e_c=Y_c-\mu_c .
\]
The own-history path \(d_c\) is centered over the eight leads. Normal sender substitution at fixed history gives the complete own-dynamics forecast \(L_{c|-c}+d_c\), with block mean exactly \(L_{c|-c}\). This is a testable identity for every receiver, even after a target state update. A null decision gives the same fallback. Neither operation discards the mean of a nonzero sender innovation.

## Precision, objective and deployment

The baseline physical precision \(P_{0c}\) combines the history-conditioned fractional-coordinate directional precision with a role- and history-scale-dependent physical variance. A source-trained network maps each actually eligible relation's validation error, zero-peer error, historical leverage, adjusted slope and lag to \(t_\ell,h_\ell\). The live covariance adjustment is
\[
 b_c=3\tanh\left[\sum_\ell\alpha_\ell(t_\ell+g^2 h_\ell)/3\right],\quad
 P_c=e^{-b_c}P_{0c},\quad Q_c=e_c^\top P_c e_c.
\]
The null case recovers \(P_{0c}\). Direction and conditional scale train on residuals of the **deployed mean**. Normal TEP and HAI FIT observations minimize the receiver-average \((Q_c-\log\det P_c)/16\), a composite conditional Gaussian loss on eight-dimensional real blocks. A compatible normalized whole-system joint density is not asserted. The block energy measures absolute level and shape in one test. Define \(a\) as the fixed normal source FIT 95th percentile of \(\log(1+Q/8)\), floored at \(10^{-6}\). Deployment averages the largest \(\lceil\sqrt C\rceil\) values of \(\log(1+Q_c/8)/a\). No top-set identity comes from generator metadata.

## Learning rights

All matched source arms use the established normal TEP + HAI roles, three seed-specific source schedules, earliest lowest normal SELECT NLL, 80-step checks, an upper limit of 1,920 steps and the archived 400-step patience after 480 updates. Targets retain only the existing preprocessing and context permissions. Z uses source weights. Mixed U and event F start independently at Z. As in the prior experiment, 20 entries of \(B\) and 16 gain weights can change the operating reference and physical responses. They now also change the precision through actual edge mass and gain. No direct unconstrained target variance parameter is introduced.

Robust U uses \([12\log(1+Q_c/4)-\log\det P_c]/16\) on mixed data and Gaussian normal source replay. Gaussian replay uses the same 2,000 steps with 16 target and eight windows from each source; the target-only Gaussian comparator uses 32 target windows. The matched fixed-state robust arm allows gain updates and fixes \(B=0\). F uses 240 steps, normal support likelihood, Gaussian source replay and one-event ranking on the final score. Normal-support continuation omits ranking only. Random-network F skips project network training and has its own normal-source statistics, calibration and replay. A persistent or frequent mixed input has no trusted normal label. A reusable response law and informative peer observations are assumptions.

For exact cached adaptation store the four adjusted sender directions relative to their origins and the constant direction. A changing sender level adds a constant across the aligned block; its coefficient is recomputed from the same live \(z\), \(\alpha\) and gain. Recompute the quadratic from its cross and Gram terms under \(P_0\), then multiply by \(e^{-b_c}\). Use \(\log\det P_c=\log\det P_0-8b_c\) in **every** normal and robust update, including replay. Source and target precision are evaluated at the actual coefficients. Tests compare direct and cached deployment scores, Gaussian NLL and robust loss, with their gradients before and after nonzero updates.

## Fixed comparisons

The five source-retrained controls change the following operations separately. Origin-only omits the sender state offset. Role-only precision sets \(b_c=0\). Forced-peer removes validation abstention and the competing null option while retaining historical reliability shrinkage and the tie safeguards. Time-encoding feeds real time coefficients and zero imaginary components to the encoder with adaptive precision coordinates. Time-precision uses a diagonal time-domain shape with the adaptive encoder intact. The supervised policies and source windows are matched. The forced comparison concerns the combination of explicit abstention and null competition. The same-weight complete-peer bypass is descriptive, with the full precision retained. No target chooses its own control. Public and mixed SMD cover 28 machines; F and its same-axis controls use the previously eligible ten. All public targets and controlled banks have historical development exposure.
