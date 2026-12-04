# Fixed-source discrimination under target learning

This experiment continues the existing native multivariate method. It changes neither the model nor the deployment rule. It tests whether the source-selected C880 has real detection value, whether target learning preserves it, and whether continuing source learning alone explains any apparent adaptation gain.

## Same statistical object and input rights

Use the protected 4c descendant's source-selected C880, seed2025, SHA256 a3b0e80ffe188450675fe4ba2eab8fcc345697dc2b9308a6c63cc67e6b15dd1f. The normal-reference protection, history encoding, receiver query, physical lag4 response and mixture precision remain the same functions. All 7,484 existing parameters are trainable. The model is native project code inspired by fractional representations; no official TimeRadar, TimesFM or complete LEFT network is newly installed or combined.

For strict64-point history H and the following complete8-point block Y, the structural innovation is r_theta=A_theta(H)Y-m_theta(H). Strict physical delay gives a triangular A with determinant1. The unchanged normal joint score is
\[
S_\theta(Y,H)=-\frac1{8C}\log\sum_k\pi_{\theta k}(H)
\exp\{-\tfrac12\sum_c[r_{\theta c}^{\top}P_{\theta kc}(H)r_{\theta c}
-\log|P_{\theta kc}(H)|+8\log(2\pi)]\}.
\]
It is released only at the completed window end. Hidden receiver observations do not determine its prediction, history selection, fractional order or precision; they enter likelihood residuals. Full live precision and logdet gradients remain in training. There is no frozen sufficient-statistic shortcut for changing means.

## Why a source-only continuation is needed

A retained source task can improve a detector even without target observations. Comparing retained U with ordinary U or own Z alone does not identify target-data value. Therefore independently initialize ordinary U, retained U and S from the exact C880 state. S keeps the complete retained-U source-side plan and only removes the target objective and forward.

With genuine source normal NLLs,
\[
N_S=\tfrac12(N_{\rm TEP}+N_{\rm HAI}),\quad
P_S=\tfrac12(P_{\rm TEP}+P_{\rm HAI}),\quad
P_D=a\,\mathbb E\,\operatorname{softplus}(1+(S_p-S_d)/a),
\]
where the frozen teacher pairs, a=1.14815354347229 and lambda_star=59.691667556762695 are unchanged. Preserving pairs refer only to the validated model relationship; the common driver can itself be abnormal. Real normal observations alone anchor normal likelihood.

For mixed target FIT likelihood N_T, minimize
\[
L_o=N_T+N_S,\quad L_r=N_T+N_S+\lambda_*P_S,\quad L_S=N_S+\lambda_*P_S.
\]
S is not renormalized after removing N_T. Scalar pair-loss magnitude is not its optimizer influence; separate saved-state update comparisons measure that influence. U may absorb target anomalies. Continuing a source proxy does not identify which target observations are normal.

## What is matched

A single immutable source-plan file contains the two normal replay banks, qualified masks,2000 normal/pair index rows and the learning rates. Ordinary and retained U share the same16 target,8 TEP and8 HAI windows at every step. Retained U and S additionally share four qualified pairs per source per step. Source views are raw-window caches; every changed network feature is recomputed.

Each fit starts with fresh AdamW moments and counters, learning rate1e-4, weight decay1e-4,200-step warmup and global norm cap1. Capture-setup updates are discarded by restoring all parameters/buffers and clearing moments/counters. Source-only S has six source input tensors and no target forward, not a target input with a zero coefficient. Final step2000 is fixed. No source SELECT or target metric selects an endpoint at this stage.

S uses U's 256-window normal bank per source, the shared qualified-pair schedule, a fresh optimizer and 200-step warmup. It is not dose_fit's original 4096-window normal sampling or a continuation of its Adam trajectory. CZ-to-S therefore measures this specified source-only continuation package, not a pure extension of the original source optimizer.

There is one S model, not one per task. It is source-only in its training objective, while its target scoring retains the same pre-existing legal target preprocessing as Z/U. It is not claimed to remove all target information from preprocessing. C880 remains the source-selected Z; S never replaces that identity.

## Comparisons and limits

Use public C Z separately from same-axis QUERY results. Strict source/init comparisons use the archived seed2025 working parent and A, not a three-seed mean. The old parent U has different trainable permissions and is only historical. Old .1-dose retain/G does not supply a strong-dose factorial or an effective-dose generic proxy control.

C retained minus S measures the effect of adding the mixed-target likelihood to this fixed source arrangement, including its interaction with clipping and Adam. AP is not additively decomposed into source/target, normal/event or feature contributions. A net gain over Z is distinguished from mitigation relative to ordinary U.

Source SELECT diagnostics and unchanged simulated strata explain costs and capability retention. The three mechanism banks and all real targets have prior development exposure. Generated receiver identities are used only for local diagnostic indexing. Local conditional scores and system joint NLL are separate. Normal-tail P99 is not a calibrated false-positive rate.

SMD uses every machine before equal macro averaging. Device SD, median differences and gain concentration describe entity heterogeneity, not training-seed uncertainty. This is a single-seed development experiment; same-version F, effective-dose generic supervision and trained representation-coordinate controls remain unexecuted.

[Fixed protocol](C880_PROTOCOL.md) · [Results](C880_RESULTS.md) · [Reproduction](C880_REPRODUCTION.md)
