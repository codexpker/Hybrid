# Normal evidence for protected multivariate responses

## Problem and intervention

A large receiver innovation can dominate the archived likelihood ratio. The alternative in that ratio inflates one receiver block by a variance factor of two and averages alternatives in probability space. This places receivers in exponential competition. The restored mean, permitted peer response, history gate, lag, physical precision direction, source noise model and endpoint remain fixed. The normal density already measures the cost of all observed innovations. On the two previously specified banks its likelihood retained the system delay response and substantially improved violation-versus-propagation discrimination. We therefore use the normal law directly. The previous normal/background alternative is archived.

## Decomposition and decision

For an eight-point block with \(C\) receivers let \(d=8C\). Subtract the protected history-conditioned prediction and permitted lagged peer response to obtain physical innovations \(e_c\) in the preprocessed data coordinates. The block-triangular response transform has determinant one. For source mode \(k\), \(P_{kc}=\tau_{kc}(H)P^0_c(H)\), \(Q_{kc}=e_c^\top P_{kc}e_c\), and \(\ell_k=\log\pi_k-\frac12\sum_c[Q_{kc}-\log|P_{kc}|+8\log(2\pi)]\). The common deployed score for Z/U/F is
\[
S=-d^{-1}\operatorname{logsumexp}_k\ell_k.
\]
All variables and eight observations contribute; a score is first available at the block end. Its exact components are posterior mean energy divided by \(2d\), negative posterior mean log-volume of precision divided by \(2d\), \(\mathrm{KL}(\gamma\|\pi)/d\), and \(\log(2\pi)/2\), with \(\gamma=\mathrm{softmax}(\ell)\). The diagnostic energy is the unscaled posterior total \(\sum_{kc}\gamma_kQ_{kc}\). Its within-task ranks coincide with its per-dimension version.

To trace the archived alternative, set \(t_{kc}=\log\gamma_k+Q_{kc}/4-4\log2-\log C\) and \(h=\mathrm{softmax}_{kc}(t)\). The exact additive contribution of receiver \(c\) is \(\sum_k h_{kc}(t_{kc}-\log h_{kc})/d\). Selection mass \(\sum_k h_{kc}\) and this additive score have different units. For the new NLL contribution, allocate the posterior expected quadratic and log-determinant to their receiver and split the common mixing and Gaussian constants equally. Both contributions sum to the implemented scores. These allocations explain each readout and do not decompose AP.

## Matched target learning

Z reuses each selected protected source parent. To keep the prediction and physical directions fixed through target learning, the only adjustable quantities are two mode-wide log-precision displacements \(a_k=\log(2)\tanh w_k\) and a log-odds displacement \(u\). The revised mode precision is \(e^{a_k}P_{kc}\); the prior is \(\mathrm{softmax}(\log\pi+(u/2,-u/2))\). The determinant gains \(d a_k\) in each mode. All three coordinates start at zero for every new endpoint. The bounded precision adjustment operates across receivers within a mode. It cannot correct a receiver-specific level shift.

Before target evaluation, use the fixed equal-exposure TEP/HAI normal FIT replay bank to set \(b\) to its 90th percentile of \(S_Z\) and \(s=\max(1.4826\,\mathrm{MAD}(S_Z),10^{-5})\), separately for each parent including random initializations. For U minimize the mean robust normal loss
\[
\phi(S)=S-(S-b)_++s\log[1+(S-b)_+/s].
\]
Its slope \(1/[1+(S-b)_+/s]\) is an influence weight. It has no posterior normal-class interpretation. High NLL for a legitimate target regime can also reduce its influence. Ordinary replay uses \(S\) directly. Both minimize the same two equally weighted source replay means plus \(0.01\|w\|^2/3\) in addition to their target loss. Both use the same 2,000 mixed updates, windows, optimizer, parameter range and final endpoint. The pooled replay mean has coefficient one.

F restarts from Z, uses the matching normal-support NLL and source objective, and adds the support-weighted mean of \(\operatorname{softplus}(1-(S_+-S_-)/s)\). Normal-support continuation omits only this ranking term. The matched random-network F begins at the archived initial parent, retaining its corresponding legal normal statistics, source replay and fixed scale rule. All three support arms use the original 240-step plan. Across modes the optimizer is fresh Adam at 0.003 with the existing ten-percent warmup. All optimization uses exact normal log-sum-exp; scores and gradients use the live precision and determinant. No target dataset identity or target diagnostic label enters calibration.

## Scope

The selected policy uses historical development evidence from these domains and banks. Absolute scores and matched contrasts refer to the original public and isolated QUERY panels. All SMD devices enter public and U comparisons; the ten prequalified devices enter the F panel together with their own Z and U. The other eighteen have unavailable F. Fixed-weight alternatives, fresh adaptation endpoints, source-normal diagnostic windows, and target-normal diagnostic windows retain their distinct permissions.
