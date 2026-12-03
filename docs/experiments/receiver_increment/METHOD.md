# Learning the predictive increment of a normal peer response

## Information and reference

The forecast is the last eight observations of receiver \(c\) at endpoint \(t\). It uses 64 preceding observations of each variable and other senders' aligned, already arrived observations. The receiver block first appears in the supervised residual and the detection statistic. Channel encoders see centered 8/16/32-scale history patches transformed at a learned order. Historical absolute level and scale are retained in the peer descriptor. Parameters are shared across channels and domains.

Let \(u_j\) be an unmixed historical peer descriptor. Exclude \(c\) before computing \(m_{-c}=\sum_{j\ne c}u_j/(C-1)\). A query from \(m_{-c}\) attends to keys and values of those same peers. The scene network maps that readout to \(z_0\); a target state update gives \(z=z_0+\tanh(B[z_0;1])\). The origin and loading of channel \(j\) give \(L_{j|-c}=o_j+a_j^\top z\). Both ends of every edge use this same \(z\). Origins and loadings use centered historical shape and scale. A uniform receiver shift throughout its history cannot redefine its normal level. The receiver's centered role enters the subsequent edge read, after the strictly receiver-excluded state has been inferred.

## One complete forecast

The own forecast \(b_{ci}=L_{c|-c}+d_{ci}\) includes the learned, block-centered history response. Keep the archived signed historical candidate slopes and masks at physical lags \(0,4,8,16\). On history indices 16–47, estimate the most correlated distinct sender per lag; on 48–63, require its centered prediction to beat the centered zero-response baseline. Discount slope magnitude for validation error and leverage as in the [parent model](../receiver_coherent/METHOD.md). The candidate basis is \(v_{\ell i}=k'_\ell(x_{j,i-\ell}-L_{j|-c})\). An aligned sender at its expected level yields zero response even if operating levels move. A slow state is assumed across the eight leads and offsets.

Each candidate reads the sender role, the eight historical samples ending at index \(63-\ell\), and its validation error, zero-response error, leverage, signed slope and physical lag. Align in time first, then transform the centered patch in the **receiver's** fractional coordinates. For receiver query \(q\) and projected sender key \(k\), use the four-dimensional shared interaction \(h_\ell=\tanh(k+q+k\odot q)\). A source-learned projection of \(h_\ell\) enters both the route logit and the expert gain. Conditional on history, a null logit competes with all eligible relation logits. If no peer qualifies, its weight is one. No lower bound is placed on relation usage.

With \(g_\ell=2\tanh(\gamma_c+\gamma(h_\ell))\), the stand-alone expert is \(b+g_\ell v_\ell\), and the deployed mean is \(\mu=b+\sum_\ell\alpha_\ell g_\ell v_\ell\). The full own predictor remains present in every expert. A useful historical correlation alone does not indicate that this expert improves the own prediction.

## Source learning and the meaning of validation

Split **each** normal source FIT record in time at its midpoint. Each half supplies complete, self-contained 72-point windows. No full history is reconstructed from a shorter prefix and no pair of halves shares a sample. Each optimization step presents eight windows per domain from each half (32 total). The candidate and retrained controls share seed-specific sampling, normal SELECT checks every 80 steps, earliest minimum deployed normal NLL, a ceiling of 1,920 steps and the archived 400-step patience. The earlier receiver is an archival comparator with its original source contract.

On the first half fit the deployed Gaussian loss plus the mean across eligible experts of
\[
 0.25\log\!\left(1+\|{\rm stop}(Y-b)-g_\ell v_\ell\|^2/(8s_c^2)\right),
 \qquad s_c^2={\rm var}(H_c)+0.01 .
\]
The auxiliary gradient reaches an eligible expert even if its deployment weight is small. Only the target residual in this term is detached. The full Gaussian continues to train the shared conditional model.

On the second half, use observed normal blocks to teach **predicted improvement over \(b\)**. The teaching value is
\[
 D_\ell=\log\!\frac{\operatorname{MSE}(Y,b)+0.01s_c^2}
 {\operatorname{MSE}(Y,b+g_\ell v_\ell)+0.01s_c^2}.
\]
Fit the eligible candidate's logit relative to null to detached \(D_\ell\), using mean unit-transition smooth L1. This half accumulates gradients only in the source route scorer, lag loading, risk read and null logit. It cannot update the experts from their own risk evaluation blocks. The two domain losses in each half receive equal weight. Experts and routing still co-evolve across steps, so neither this design nor reused SELECT records constitute an external calibration set. The independent HAI diagnostic uses disjoint 72-point footprints outside SOURCE SELECT checkpoint windows. TEP has no such remaining window in its five SELECT runs; its normal diagnosis is marked selection-exposed. [Window construction and attribution](../../../src/hybrid_tsad/native_fraction/increment_risk.py)

## Physical uncertainty and deployment

Keep the parent's learned positive physical directional precision \(P_0\). The log variance adjustment uses the gains and probabilities of **the edges that produced the mean**,
\[
 h=3\tanh\left(\tfrac13\sum_\ell\alpha_\ell(t_\ell+g_\ell^2u_\ell)\right),
 \quad P=e^{-h}P_0,\quad Q=(Y-\mu)^\top P(Y-\mu).
\]
Normal loss is the receiver-average \((Q-\log\det P)/16\), a composite conditional likelihood. The same final endpoint statistic averages the largest \(\lceil\sqrt C\rceil\) values of \(\log(1+Q_c/8)/a\). The normal source FIT scale \(a\) is fixed using the archived 95th-percentile rule. The experiment retains the existing directional parameterization. A single calibration constant cannot establish equality of receiver tails.

## Z, U and F

Z deploys the selected normal-source model. U and F start independently at Z. They update the 20 state coefficients, 16 receiver gain coefficients, four read weights on \(h_\ell\) for relative routing, and four for the sender- and lag-specific innovation gain. The final eight are additive changes to the shared edge representation's risk and response readouts. The encoder and base precision weights stay fixed. State, relative logits, response, physical variance, log determinant and scores are reevaluated at all 44 live coefficients. We cache frozen features and exact quadratics under \(P_0\). The gradient includes \(\log\det P=\log\det P_0-8h\).

Robust U uses \((12\log(1+Q/4)-\log\det P)/16\) on mixed inputs plus Gaussian normal replay; ordinary replay changes only the target loss to Gaussian. Both take the same 2,000 scheduled updates, 16 target and 8+8 source presentations per step. Diagnostic controls use target-only Gaussian updates or robust replay with the 20 state coefficients fixed. Target data give no reliable normal labels. A transferable law and useful peer observations are assumptions.

F takes 240 updates on the archived one-event and normal supports, with Gaussian source replay and ranking on the final score. Normal continuation removes only ranking. Random-network F inherits the same architecture, source statistics, its own normal FIT calibration and replay, and skips project network training. These comparisons estimate event supervision and initialization separately. Target preprocessing, positive-event eligibility and published axes are inherited unchanged. All public targets and the controlled banks have historical development exposure.

## Matched controls

The uniform-read arm restores held-out uniform peer-state pooling and omits the receiver query from the edge interaction, preserving sender patch and quality features. The joint-only arm fits the same complete model with the mixture Gaussian objective on both halves, using the same subset of route parameters on the second half. It omits both independent expert residual and predictive-risk supervision. These are matched **bundles**; the separate effect of each of their ingredients is not identified. Time representation leaves the directional FRFT precision intact and uses time-domain tokens in the encoder and aligned sender read. Time precision keeps the adaptive representation and replaces its fractional directional precision by a time-diagonal shape. The complete peer bypass is a same-weight mean intervention under the fitted precision. None of these readouts is chosen per target.
