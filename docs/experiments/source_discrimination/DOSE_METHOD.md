# Learning-dose and learnability intervention

This source-only supplement tests the old source-discrimination objective, without proposing another detector. It preserves the exact 4c working-parent initialization, architecture, propagation/reference functions, all 7,484 parameter permissions and normalized joint normal NLL S. The old A/B/G/U results are immutable; no target endpoint, score or eligibility is changed here.

## Why and what is intervened upon

The old weighted pair gradient was small, but this alone does not quantify its optimizer effect. Adam moments, epsilon, weight decay and joint clipping make updates nonlinear. For the same saved state and batch, compare
\[
g_N,\quad g_P,\quad
\Delta W_0=\operatorname{AdamW}(g_N),\qquad
\Delta W_\lambda=\operatorname{AdamW}(g_N+\lambda g_P).
\]
Report both gradient ratio and the distinct intervention statistic
\[
\rho_g=\lambda\|g_P\|/\|g_N\|,\qquad
\rho_\Delta=\|\Delta W_\lambda-\Delta W_0\|/\|\Delta W_0\|.
\]
The second is the difference between two complete updates, not a uniquely additive attribution of an Adam step to either loss. Norm clipping remains joint as in the original source experiment.

The archived A/B/G jobs did not save Adam moments. Actual new P/C states before attempts 1,81,481,881 are saved and cloned, with all moments, counters, learning rate and that exact next batch. Normal-only, old-dose .1 and calibrated-dose updates are run on these copies. Before/after SELECT normal NLL and paired differences are observed on the fixed separate panel. These copies do not return to a source fit. Neither historical optimizer recovery nor a training-seed distribution is claimed.

Functional groups are exhaustive and disjoint: time/frequency representation; receiver-conditioned relation read; mean/response; precision/mixture; and remaining normal-state parameters. The exact named mapping is in [calibration metadata](dose/calibration.json). Grouped actual displacements and gradient directions are retained.

## One dose, two additional fits

From eight balanced SOURCE FIT batches at the initial parent, freeze
\[
\lambda_*=\operatorname{median}_b
\frac{\|g_{N,b}\|}{\|g_{P,b}\|+10^{-12}}=59.6916675568.
\]
The unweighted g_P differentiates the original scaled softplus loss. Its score scale a=1.14815354347229 stays fixed. The calibration never reads SELECT, mechanism scores or target results. It is an explicit non-negligible intervention, without an optimality claim.

P minimizes only L_pair. C minimizes L_normal+lambda_* L_pair. Both start from the exact initial parent, use the original B raw and pair-index streams, 960 AdamW attempts, 80-step warmup, learning rate 1e-4, weight decay 1e-4 and norm cap 1. P still draws the normal-window indices for plan alignment, but no real-normal training gradient enters its official path. Both use exactly 7,407 effective qualified pairs, matching B. The old weak-dose generic G has a different effective source exposure and cannot establish a fair effective-dose semantics comparison.

Observe every 80 steps and preserve steps 880 and 960. C uses the existing balanced SELECT qualification
\[
\bar N_t\leq \bar N_0+0.1a
\]
and earliest minimum eligible SELECT normal+lambda_* pair objective. This old balanced rule is not an individual-source guarantee. Each source's excess and its separate .1a crossing are also reported. C selects 880. P selects 960 by SELECT pair loss alone; this is a diagnostic endpoint and not a deployment choice. Fixed-step tables prevent best-metric checkpoint assembly.

## What is measured

All qualified FIT pairs and separate SELECT pairs are evaluated: 3,823/4,076 FIT and 122/128 SELECT pairs for TEP/HAI. Complete normal pools contain 4,096 FIT and 128 SELECT windows per source. Differences, quantiles, pair wins, loss and cross-background system AUC are distinct. Source pool samples can overlap within their role, so their counts are not independent training repeats.

Normal diagnostics use actual full-mean residuals and the same mixture's physical innovation covariance. If P_c is the inherited precision and tau_k its mixture multiplier, innovation variance averages diag(P_c^{-1})/tau_k with PRIOR mode probabilities. This is labeled innovation variance, not full receiver-conditional prediction coverage. Geometric precision averages exp(logdet(tau_k P_c)/8). A mixture mean variance need not be the inverse of that quantity. Normal score quantiles are not system false-positive rates.

For the teacher-selected or generated receiver, retain physical residual and both structural-innovation marginal NLL and the normalized receiver-conditional NLL derived from the same joint density. The existing analytic peer-marginal calculation is reused. These local diagnostic scores do not replace deployed system NLL; neither is a product of separately trained receiver densities.

The original lag4/8/16, two noise levels, 8-point .35-sigma weak edit, legal propagation/extra delay and platform contrasts are unchanged. All three archived draws, including the one named fresh, remain development-exposed. Generated identities enter only local diagnostic indexing after prediction. The new training task remains a lag4 two-point frozen-teacher proxy, not a general physical-lag label.

[Pretraining rules](DOSE_PROTOCOL.md) · [Supplement results](DOSE_RESULTS.md) · [Reproduction](DOSE_REPRODUCTION.md)
