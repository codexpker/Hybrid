# Operating-state adaptation constrained by normal peer responses

## Question and information set

A follower can undergo the same smooth level shift as a driver with a known delay, or fail to follow while remaining smooth and persistent. The previous operating-state model discarded the mean of every sender response. Its target offset could alter the predicted level, but the level had exactly zero gradient to current peer values. In the fixed source bank the directional receiver attained system delay AUC .8122, against .5388 for the operating-state receiver. Swapping only the old detector's precision for the operating-state precision gave .5070 under matched conditional calibration. Restoring DC to the latter at fixed coefficients improved local discrimination but reduced system AUC. These observations motivate joint normal training of the mean and precision actually used for detection. They do not identify a universally preferable precision or calibration.

Use a 72-observation window. The receiver's last 8 values are withheld for prediction; every variable's 64 preceding values and already arrived peer values are available. Release one block decision at the endpoint. Each record, role, endpoint, scaler and support remains as in the archived experiment. No additional target training or earlier record prefix is needed for Z. Test domains have historical development exposure.

## Origin, operating state and response

For each channel, independently subtract its 64-point history mean and apply the source-trained multiscale encoder to the centered history. Patch widths are 8, 16 and 32, with offsets 0, 4 and 8. The fractional order is inferred separately from each channel. Attention within this computation has access only to that channel. The role vector \(h_c\) also uses history scale and its centered last-eight mean. The shared scalar source map \(a_\theta(h_c)\) gives a channel-specific origin \(o_c\) in the existing standardized observation units. It is re-evaluated on each history, but is invariant to adding a constant to that channel's whole history. Its learned coefficients never update on target data. It is neither a stored per-device normal observation nor an assertion that a particular target regime was seen at source.

Before any cross-channel pooling, exclude receiver \(c\). From each remaining channel compute an independent descriptor using its role, observed history mean and scale. Form
\[
 z_{-c}=f_\theta\left((C-1)^{-1}\sum_{j\ne c} e_\theta(h_j,\mathrm{asinh}(\bar x_j),\log s_j)\right),\qquad
 z'_{-c}=z_{-c}+\tanh B[z_{-c};1].
\]
For a singleton the pooled input is zero. This is a family of receiver-conditional references. A receiver has no access to its hidden truth for selecting a normal state. Other receivers may use that receiver as an observed peer.

For each physical lag \(\ell\in\{0,4,8,16\}\), choose a distinct sender \(j\) using absolute historical correlation, excluding ambiguous ties. Use history indices 16–47 of the receiver with lag-aligned sender values to estimate a signed slope \(k\), then 48–63 to check **centered** response error. The mean of these receiver segments is never used as the full model's normal intercept. Let \(u\) be the validation MSE of the centered affine response divided by the receiver history variance plus .01. With sender excitation estimated on the fit segment, \(h_i=(1+[(x_{j,i-\ell}-\bar x_{j,\mathrm{fit}})/s_{j,\mathrm{fit}}]^2)/32\), the available innovation basis is
\[
 D_{c\ell i}=k_{cj\ell}(x_{j,i-\ell}-o_j)/(1+u(1+h_i)).
\]
Tied or unavailable senders contribute zero. This uses a signed response to a sender displacement relative to the same source-origin map used at the receiver. It preserves the DC and shape of that displacement. The sender and slope can change when the observed dynamics change. No recent unconstrained target OLS intercept is carried into the forecast.

The physical forecast is
\[
 \mu_{ci}=o_c+a_c(h_c)^\top z'_{-c}
    +d_{ci}+g_c(h_c,w)\sum_\ell\alpha_{c\ell}(h_c,z'_{-c})D_{c\ell i}.
\]
Only the own-history term \(d_c\) is centered across the eight leads. The lag softmax uses source-learned loadings, historical reliability descriptors and validity masks. The gain is twice the hyperbolic tangent of its learned role projection plus \(w^\top h_c\). When all edges abstain the peer term is zero. The forecast therefore has two ways to represent a legitimate level change: the peer-constrained operating state and the DC of the physical lag response. A persistent shift of the receiver alone cannot relocate its origin through its history mean. A transition can change centered dynamics, association and uncertainty; a correlated change across many peers can also move the reference.

## Objective, score and updates

Train on real normal TEP and HAI observations. Within each sampled window the slope-fitting, validation and withheld prediction segments are disjoint on the receiver time axis; lag-aligned historical sender inputs can overlap across adjacent segments. The historical encoder reads the full 64 past observations. Source FIT and SELECT retain their existing record roles. The physical precision \(P_c\) uses the source-learned role-dependent variance and a positive fractional-coordinate spectral shape. The precision attends to the receiver's centered history and is retrained against the **actual forecast** in each matched arm. For \(Q_c=(Y_c-\mu_c)^\top P_c(Y_c-\mu_c)\), minimize mean \((Q_c-\log\det P_c)/16\). The model defines composite conditional likelihood. Calibration is a single frozen source-FIT 95th percentile of \(\log(1+Q/8)\). Deployment averages the largest \(\lceil\sqrt C\rceil\) calibrated receiver scores.

Source training and stopping use the prior normal-only policies (three paired initializations, earliest lowest normal SELECT, patience 400 after 480 updates, cap 1920). Z freezes the selected model. Independently initialize U and F at Z. The 20 entries of \(B\) can move the operating state seen by the receiver level and lag weights. Sixteen gain corrections \(w\) can change how the receiver responds to the source-anchored sender displacement. The origins, slope rule, precision and calibration remain fixed as functions of the permitted inputs. Their source parameters are never refitted on mixed target residuals. Robust U uses 2,000 existing updates, target loss \(12\log(1+Q/4)/16\) and normal Gaussian source replay. A Gaussian replay control has the same data and parameter rights. A robust frozen-state control fixes \(B=0\), and a target-only Gaussian arm matches the total window budget. These objectives require informative peers and transferable responses. Contaminated peers can bias the inferred state, and replay does not guarantee protection.

F uses 240 independent updates from Z, normal support, normal source replay and the existing one-event ranking loss on the deployed system score. The normal-support arm omits ranking. The random-network F control has the same architecture and its own source statistical calibration and normal replay but skips project gradient-based source training. The archived support qualification supplies PSM, SWaT and ten SMD machines; all 28 SMD machines enter public and mixed comparisons.

## Attribution and formal controls

The old/new crossover changes physical mean and precision independently with fixed pooling and refits either the four-stratum or global scale on the same normal source draws. Its scores never enter target model selection. Matched source retraining uses rolling fit-segment origins on both ends as the reference control. The time and fixed Fourier arms change coordinates in both representation and precision. A fixed-weight DC bypass subtracts just the mean of the final peer contribution, retaining its centered shape. The separate complete peer bypass removes both components. No receiver, dataset or seed selects a different readout. The original fixed delay, legal propagation, persistent violation and eight-point 0.35-noise-SD banks retain their original intensity, record identity and endpoint. Known sender identities are used only for controlled measurements. No longer accumulation window or additional release delay is used.
