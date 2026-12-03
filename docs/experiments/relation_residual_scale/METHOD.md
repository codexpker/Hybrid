# Conditional residual scale for a fixed receiver forecast

## Detection problem

A driver's response can arrive late while its marginal level stays plausible. The forecast of the affected receiver can discriminate the edit locally yet contribute nothing to the reported system score. We keep the archived [receiver model](../receiver_conditional/METHOD.md) and change the estimate of normal forecast uncertainty. Scale fitting and residual normalization are established techniques. The test here is whether tying a physical-unit scale to the relations actually used preserves their evidence through system aggregation.

## Conditional mean and information

For receiver \(c\) the final eight observations \(Y_c\) are held out. The model reads the previous 64 points of every variable and the already arrived peer values permitted at each forecast lead. It releases one score at the block endpoint. The old fractional encoder, normal level interval, interval projection, learned mean gains, sender selection, extrapolation protections and lag weights are frozen. Each lag in \(\{0,4,8,16\}\) selects its sender by absolute historical correlation on 32 lag-aligned pairs. A subsequent 16-point historical interval measures prediction risk. The actual lag weights \(\alpha_l\) come from this receiver checkpoint, including its original treatment of candidate visibility. Neither the hidden block nor generator metadata enters the choice or its scale. The archived time-coordinate parent supplies a matched coordinate control.

## Precision and local evidence

Let \(r=Y_c-\mu_c\) in the common physical units of the model input after the authorized dataset scaler. The old physical precision is \(P_c/s_c^2\), where \(s_c\) is the receiver's history scale. The simple reference is \(I/v_{0k}\), with \(v_{0k}\) the normal-FIT persistence residual variance in history-scale stratum \(k\). All three readouts use the **same complete old mean**, including projection. The new precision is \(I/v_c\).

For lag \(l\), let \(A_{lj}\) indicate a unique usable sender at visible lead \(j\), \(R_l\) be its historical validation MSE divided by \(s_c^2\) (with the archived numerical floor), and \(h_{lj}=(1+z_{lj}^2)/32\) its leverage from the standardized sender observation. The visibility mass is \(\alpha_l\operatorname{mean}_j A_{lj}\). Its effective mass is \(w_l=\alpha_l\operatorname{mean}_j[A_{lj}/(1+R_l(1+h_{lj}))]\). The 13 features are the four visibility masses, total effective mass, four effective-mass-weighted statistics, the two learned mean gains (gain and offset), the log-one-plus magnitude of the level projection and the log history scale. The four statistics are log relative validation risk \(\log(10^{-6}+R_ls_c^2/v_{0k})\), absolute fit-to-validation correlation drift, log-one-plus peak leverage and absolute fitted correlation. Weighted averages divide by the sum of masses with a \(10^{-8}\) floor. This preserves the actual choice of lag and distinguishes reliance on a relation from abstention.

Center features on normal FIT, divide by feature SD floored at 0.05, and clip the resulting vector \(z\) at ±6. Fit an intercept and 13 slopes per frozen parent:
\[
u=6\tanh((b_0+b^\top z)/6),\qquad v_c=v_{0k}\exp(u).
\]
The eight physical residuals share a scalar variance. The objective, up to a fixed additive constant, is
\[
\tfrac12\operatorname{mean}\left[u+
  \frac{\lVert Y_c-\mu_c\rVert^2}{8v_{0k}}\exp(-u)\right]
  +0.015\lVert b\rVert^2 .
\]
Only the scale coefficients change. The supervised quantity is the residual of the **deployed complete forecast**. The affine relation's historical validation error is a predictor of its scale. A scalar variance can change overall precision but cannot recover directional weighting across the eight coordinates.

## Normal reference and deployment

Each fit uses 96 rounds, two source domains, 24 normal windows per domain and 32 sampled receiver columns per window. Sampling with replacement gives 147,456 receiver presentations. The normal-FIT plan and optimizer are shared across parents. L-BFGS-B starts at zero with a limit of 500 iterations. Existing source-FIT windows sampled with a separate fixed stream establish each readout's score units. These two uses of FIT can overlap. Normal SELECT panels serve as diagnostics. The footprint-excluded source panel is available where the archived selection plan leaves room on HAI. Overlapping historical source SELECT windows and target normal SELECT do not confer independent coverage guarantees. No target score or label enters either fit.

For each receiver use \(Q=r^\top P_{\rm physical}r\) and \(a=\log(1+Q/8)\). Let \(m_k,u_k\) be normal-FIT median and 95th percentile of \(a\) in the deployed history-scale stratum. With the archived spread floor \(f=\max(10^{-6},0.1(q_{95}-q_{05}))\) computed on pooled FIT values, the local evidence is \(a/\max(10^{-6},m_k+\max(u_k-m_k,f))\). Sparse strata use the pooled quantiles. The system score averages the largest \(\lceil\sqrt C\rceil\) local values. All three readouts use this algorithm and the same public endpoints; each has its own legal source calibration. Synthetic IDs enter only the post-scoring attribution. The reported detector is source-frozen Z across all targets. Historical adaptation results retain their original weights and score.
