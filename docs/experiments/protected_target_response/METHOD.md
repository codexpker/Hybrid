# Protected target learning of normal level and peer response

The public source detector, the eight-point endpoint, the source pools, the physical precision directions and the normal joint NLL are inherited from [the normal evidence experiment](../normal_evidence/METHOD.md). Its two mode-wide precision adjustments and one prior adjustment can change ranks but cannot move a predicted normal level. This experiment changes target permissions in one model.

For the frozen receiver, let \(t_c(H)\) be the four-dimensional receiver-excluded state and \(l_c(H)\) its level loadings. Its own role sees centered own history; the state reads permitted peers. Define five shared level features \(z_c=[1,\tanh l_c+(1+\tanh l_c)\odot\tanh t_c]\). All features precede the eight-point block. With five shared coefficients \(h\) and two scalar response coefficients \(r,u\), set
\[
b'_c=b_c+z_c^\top h,\quad \delta'_c=(1+\tanh r)\delta_c,\quad
g'_c=(1+\tanh u)g_c.
\]
The within-block conditional predictor is \(b'_c+\delta'_c+g'_c L_4(Y_{j(c)}-b'_{j(c)})\). Its joint trajectory mean solves the same triangular equations with zero innovations. The strict four-step delay gives a unit determinant for the innovation transform. A zero source edge stays zero. The update can change the amplitude of established responses and variable-specific normal levels. Its shared gains cannot discover a new sender, select a different lag or assign arbitrary per-sensor intercepts. The own level reference stays invariant to translating the receiver history. Other variables may read that receiver as a peer; this is not a claim of invariance of all downstream conditional predictions.

The source precision \(P^Z_{kc}=\tau^Z_{kc}P^0_c\) and source log priors are evaluated on **source** \(b,\delta,g\) before any target increment. Multiplying by the original two bounded calibration scales and adjusting the source prior log odds are the only target changes to precision/prior. Full mode log-determinants and Gaussian constants remain in the joint NLL. The seven new coordinates and the three existing ones start at zero for every adaptation. For F without project pretraining, the corresponding archived random parent, its own legal source statistics and the same replay permissions are used.

### Exact training statistics

Write \(T_c=g_cL_4(Y_j-b_j)\), \(J_c=g_c L_4(z_j)\) (the feature vectors are constant in the eight-point block before the delay). The change in the conditional predictor is
\[
(z_c-J_c)^\top h+\delta_c\tanh r+T_c\tanh u-J_c^\top h\,\tanh u.
\]
Taking these four groups as columns of \(D_c\) gives 12 columns, and \(\alpha=(h,\tanh r,\tanh u,h\tanh u)\). For each mode store \(q_k=\sum_c e_c^\top P^Z_{kc}e_c,\ h_k=\sum_c D_c^\top P^Z_{kc}e_c,\ M_k=\sum_c D_c^\top P^Z_{kc}D_c\). The new quadratic is exactly \(q_k-2h_k^\top\alpha+\alpha^\top M_k\alpha\). Joint scoring and support ranking use this expression with live calibration and mode posterior. Instantaneous sender values appear only at their permitted delayed positions inside the triangular likelihood. The fitting code verifies direct scores and gradients and the identity at zero on real source windows. Historical total-energy caches alone are insufficient.

### Matched permissions and objectives

The two expanded U arms share the original 2,000 minibatches, source replay draws, Adam schedule, parent and final checkpoint. One uses the ordinary NLL; the other uses the archived robust loss with exactly the source-parent transition and MAD. The anchor is \(0.01[\mathrm{mean}(w_{\rm cal}^2)+\mathrm{mean}(h^2)+\mathrm{mean}(r^2,u^2)]\). The original calibration penalty therefore has its original strength. Original calibration-only scored endpoints supply the other two cells. F and normal support use the same 240-step support schedule, and only event F adds the archived paired NLL ranking loss. Scores on QUERY always use fixed final weights.

N uses known-normal FIT, 2,000 ordinary NLL updates, the same source replay and uniform sampling of legal 72-point footprints (fixed RNG 92367). This separate information condition is scored on the same QUERY for interpretation. On normal SELECT, up to 1,024 non-overlapping evenly spaced windows per device measure absolute and squared eight-point average residual, centered block residual MSE, full conditional MSE, NLL, and RMS prediction displacement. The centered residual measures the unexplained within-block shape under the conditional predictor. It does not identify a physical fault or a causal peer response.

For the post-training audit, save actual pre-update weights, data indices and per-example gradients for every robust U exposure. Reconstruct the older three-parameter trajectory on the sealed plan, checking its final state against the archived endpoint. The label-side audit distinguishes full 72-point event-free footprints, event overlap and unknown label coverage. It reports all exposures and those with influence at most one half, fixed as a descriptive cutoff before inspecting labels. A gradient direction is compared with the unweighted target minibatch and with the actual Adam descent step, which also contains the source and penalty terms. An exposure may repeat. No audit label is used by the optimizer.
