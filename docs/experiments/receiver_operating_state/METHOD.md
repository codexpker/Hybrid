# Continuous operating-state reference for a held-out receiver

## Problem, evidence and hypothesis

The preceding receiver projected its mean into one of four source intervals determined by historical volatility. Its offset derivative vanished beyond the interval, including on observations from potentially legitimate target regimes. Removing the projection feature from its error scale amplified real normal tails on two targets. These facts motivate testing a normal reference that responds to multivariate context. They do not establish that normality requires multiple discrete modes or that a larger model must perform better. The comparator and its original evidence remain [archived](../receiver_metric_shape/RESULTS.md).

## Information and continuous reference

At endpoint \(t\), \(H=X_{t-71:t-8,:}\) is available for all variables. We hide \(Y_c=X_{t-7:t,c}\) for each receiver. Other variables' arrived observations may enter only the off-diagonal sender pathway. One decision is released at \(t\). All centers, orders, role features, normal-state estimates and uncertainty calculations read strict history. The choice of sender uses lag-aligned pairs in history. No receiver can select a state by examining its own hidden observations.

For a receiver, let \(m_c\) be its historical mean and \(s_c=\sqrt{\mathrm{var}(H_c)+0.01}\). The inherited patch encoder represents normalized history at widths 8, 16 and 32, with offsets 0, 4 and 8. Each patch supplies eight coefficients. A learned order shared by the window rotates them into comparable fractional coordinates; real and imaginary parts enter cross-variable attention. The encoder retains \(\mathrm{asinh}(m_c)\) and \(\log s_c\), including explicitly in its role readout. The bounded role vector \(h_c\) is a learned function of the attended history and these level/scale features. A shared state \(z=f_\theta(C^{-1}\sum_c h_c)\in[-1,1]^4\) is computed once per strict history. It does not condition on the choice of receiver. A bounded state correction gives
\[
z'=z+\tanh(B[z;1]),\quad L_c=a_0(h_c)+a(h_c)^\top z'.
\]
\(B=0\) at Z. \(L_c\) is the conditional reference for the block **level**, in target-scaled observation units. Roles, level loadings and lag loadings vary by receiver; the state vector is shared. The reference is expressed through source-learned maps. It has no unconstrained skip from the latest receiver level and no four-bin clip. A sustained anomaly can still influence its history and hence its inferred state.

## Lag response and the deployed innovation

For lags 0, 4, 8 and 16, retain the earlier physical sender shortlist, the historical affine estimate and its held-out historical risk, tie and leverage protections. Sender fitting uses 32 historical pairs, followed by 16 validation pairs. Center each usable predicted response across the eight leads to obtain \(D_{cl}\) in physical units. The first stage is an analytic estimate; learned components choose and scale its contribution. With historical descriptor \(e_{cl}\), receiver/lag loading \(b_{cl}(h_c)\) and availability mask, define
\[
\alpha_{cl}\propto\exp[\mathrm{edge}(e_{cl})+b_{cl}(h_c)^\top z'],\quad
g_c=2\tanh[g_0(h_c)+w^\top h_c],\qquad
\mu_c=L_c\mathbf1+d_c+g_c\sum_l\alpha_{cl}D_{cl}.
\]
The block \(d_c\) is the centered eight-point history-decoder output times \(s_c\). Both dynamic terms have zero block mean, so a block's forecast level is exactly \(L_c\). If all relations abstain, their total contribution is zero. Time lags have their ordinary sample-time meaning; a frequency coefficient is not a time index.

The real physical precision is
\[
P_c=\exp[-\log v_c]\{\Re(F)^\top\Lambda_c\Re(F)+\Im(F)^\top\Lambda_c\Im(F)\},\quad
\log v_c=2\log s_c+6\tanh(n(h_c)/6).
\]
The source history decoder supplies the positive diagonal \(\Lambda_c=\mathrm{diag}(\exp[3\tanh(\mathrm{spec}_c/3)])\). The mean and precision jointly train on observed normal residuals \(r_c=Y_c-\mu_c\) by composite conditional Gaussian NLL, averaging \((r_c^\top P_cr_c-\log\det P_c)/16\). These receiver conditionals do not define a proven normalized joint density. A single quadratic tests both level and response mismatch, including cross terms whenever the precision couples their directions.

For \(Q_c=r_c^\top P_c r_c\), report the average of the largest \(\lceil\sqrt C\rceil\) values of \(\log(1+Q_c/8)/a\). The positive scalar \(a\) is the 95th percentile of log energies on normal source FIT, floored at \(10^{-6}\). It is fixed for deployment and event ranking. For each arm/initialization a fixed stream samples 32 rounds of 32 windows per source and 32 receiver draws per window. This scale does not confer a calibrated alarm probability.

## Source and target learning

Start from three matched random initializations rather than inheriting the old detector's level constraint. The independent coordinate, role, common-state, level, lag and uncertainty networks learn on real normal TEP and HAI values. Train matched arms with AdamW, learning rate .001, 48-step warmup, batch 16 per source, 1,920-step cap, and the inherited normal SELECT cadence of 80 steps (earliest lowest NLL). Stop after at least 480 updates and 400 without improvement. A shared prefix of source samples is paired across arms at each seed. The level-reference ablation uses interval-constrained persistence in place of \(L_c\); state-dependent lag weighting and the rest of source training remain active. Fixed time and Fourier controls replace the transform order by zero and one respectively in both the encoder and precision, so coordinate comparisons apply to their combined use.

Z retains all selected parameters. In U and F, \(B\) (20 coefficients) changes the inferred state, moving receiver-specific levels and lag logits. An additional 16 coefficients \(w\) change response gain. Both start at zero independently for every target use. All variance, precision, calibration and source-network maps stay fixed. The level and response still change in the actual score. Cached quadratic statistics use a basis consisting of a constant and four centered responses. The implementation recomputes the state, lag probabilities, level and residual energy at each optimizer step. It never holds the updated mean or its error fixed. The Gaussian log determinant is constant with respect to the 36 adaptive coefficients.

U uses the 2,000-step mixed plan. Robust replay minimizes \(12\log(1+Q/4)/16\) on target receivers plus Gaussian normal-source replay. Matched Gaussian replay substitutes \(Q/16\), with 16 target, eight TEP and eight HAI windows per step. The equal-total-budget target-only arm uses 32 target exposures. A fixed-state robust control keeps \(B=0\), training only the response correction under the identical replay policy. Bounded state displacement, fixed precision and normal replay limit possible changes. The procedure assumes transferable normal structure and a useful normal component of the target mixture. A repeated, smooth or high-scoring target window supplies observations, not a trusted normal label. Systematic anomalies could still change the estimated target state.

F uses 240 steps from the same Z, with normal-support likelihood, normal source replay and the established weighted margin-one ranking on final system scores of one eligible event versus normal supports. The normal-support control removes only ranking. The random-network F control uses the identical architecture, source-FIT score calibration, normal preprocessing, allowed supports and replay, but skips all project gradient-based source training. It still has source statistical information. All target optimizers use the archived Adam schedule, maximum learning rate .003 and a tenth-budget warmup.

## Fixed tests and interpretation

Public and isolated QUERY rows use separate endpoints. PSM, SWaT and every SMD machine enter Z and U. Only the previously eligible 10 SMD machines enter F and its paired Z/U panel. Results are known-development-target comparisons. Controlled excess-delay and eight-point 0.35-noise-SD edits reuse the old bank without changing intensity. The additional regime bank uses 96 new fixed records with four drivers and four responses, \(y_{j,t}=0.8x_{j,t-8}+\epsilon_{j,t}\). A signed 1.5-unit common driver transition starts at index 88 with a 16-point raised cosine; normal followers receive the signed, eight-point-delayed 1.2-unit change. Violation flips only one receiver's edit. Its energy, support, smoothness and plateau duration are identical. Evaluate at 120 and 191 (end of transition and sustained state). Known edge indices enter only analysis. Compare clean, legal change and violated change on local and system scores. The same-weight response bypass removes only the centered peer contribution; history attention and the inferred state remain intact. Nominal level coverage uses \(\sqrt{\mathbf1^\top P_c^{-1}\mathbf1}/8\); it is reported separately from system score tails.
