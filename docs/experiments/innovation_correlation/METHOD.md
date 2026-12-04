# Marginal-preserving correlation inside the complete protected parent

## Problem, evidence and the one operation

The working model4c907711 already defines a protected normal reference, peer-history level reading, physical lag response, temporal precision and a two-mode joint likelihood. Its residual innovations need not be cross-variable independent on real normal sources. This experiment asks whether learning that remaining dependence improves detection and mixed target likelihood learning, while explicitly preventing a new covariance layer from broadening each receiver's innovation marginal.

It does not use R/G features or heads. Their readability study remains closed. The new operation is a standard low-rank covariance construction applied to the frozen parent; rank, Gaussian likelihood and marginal preservation alone are not originality claims.

## Unchanged parent and new covariance

Write the original innovation as
r(H,Y)=A(H)vec(Y)−m(H).
Its physical lag makes A triangular with unit determinant. All original means, responses, channel/time precision and two mode priors remain frozen. For mode k and receiver c, the old physical precision is tau_kc P0_c. If P0_c=F_c F_c^T, use
L_kc=tau_kc^(−1/2)F_c^(−T), D_kc=L_kc L_kc^T,
z_kc=L_kc^(−1)r_c=sqrt(tau_kc)F_c^T r_c.
L is a covariance factor; it is not assumed lower triangular.

One history-dependent B stacks C blocks B_c of size8x2:
Q=I+BB^T,
T_c=chol(I8+B_cB_c^T),
T=blockdiag(T_c),
K=T^(−1)QT^(−T),
Sigma_k=L_k K L_k^T.
The same K is used for both modes. Q is positive definite; congruence by invertible T preserves positivity. Since Q_cc=T_c T_c^T, K_cc=I8 and (Sigma_k)_cc=D_kc. For C=1, K=I for every B.

The preserved object is each variable's eight-point INNOVATION marginal, including its frozen mean and mixture prior. The observed Y covariance after the original structural propagation may change. Symmetric innovation correlation is statistical cofluctuation, not an added directed causal/lag edge. The old directed response operator remains exactly in place.

## Actual history input and trainable parameters

The full parent receives the original window unchanged. In a separate frozen encoding call, center each H_c over its64 observations, reshape(B*C,1,64), and call the parent's existing fractional history encoder. Its48 coordinates feed the only trained map:
48→32 GELU→16, then reshape8x2.
The2,096 mapping parameters are shared across variables and datasets. There is no sensor/target-specific loading table. Each B_c is radially capped to Frobenius norm3. This path reads only centered H, not Y, event labels, teacher identities or chosen edit positions. It preserves historical fluctuation information but has no direct absolute-level input.

The parent's actual history/fractional parameters are reused and frozen. This separate centered call does NOT replace the original full-input parent forward. A history-conditioned feature transformation is not a change of variables in the scored Y density; the only observation transformation is the inherited unit-Jacobian A.

Seed2025, last-layer weight std.001 and zero bias define the actual nonzero step0 state. Exact B=0 is only a separate retreat-to-parent control, since a zero factor would have zero first-order covariance gradient.

## Complete likelihood and gradients

For M=I2+B^TB and u_k=Tz_k,
E_k=||u_k||²−(B^Tu_k)^T M^(−1)(B^Tu_k),
log|K|=log|M|−sum_c log|I8+B_cB_c^T|.
Thus the efficient solve uses Tz, not inverse(T)z. Original per-mode log probability ell_k^0 becomes
ell_k=ell_k^0−.5[(E_k−||z_k||²)+log|K|].
The ONLY deployed score is
S=−logsumexp_k(ell_k)/(8C).
Correction occurs before mixture reduction, never by averaging component corrections onto a scalar score.

Small correlation solves and determinants use float64. The frozen parent's physical convention stays unchanged. Raw signed whitened innovations, priors and centered-history features may be cached because none depend on the new map. B, T, energy, logdet and mixture responsibilities are recalculated with gradients for every update. The cache is not the old energy-only sufficient bank. Cache/direct mapping gradients agree exactly in the check.

## Source training, mixed U and source-only S

[The predeclared protocol](PROTOCOL.md) fixes complete lawful TEP/HAI ranges, not teacher-qualified subsets. Source sampling cycles all record/start strata; SELECT uses a fixed full-range stratified panel. Source training is1,920 updates,32 windows/source, two-source equal-weight per-dimension NLL. Earliest minimum normal SELECT chooses Z, including actual step0. It selects1920; boundary selection is not evidence of convergence or permission to extend budget.

U and S start independently from that same Z, with fresh optimizers. Only the correlation map updates. U uses16 legally exposed mixed target windows and8 source windows/domain per step:
L_U=N_target+.5N_TEP+.5N_HAI.
S deletes N_target, leaving identical source exposure/coefficient/optimizer. Both finish2,000 steps. No target fault labels, robust weights, time pairing, pseudo-normal certification or new calibration is used. Mixed likelihood may still absorb abnormal dependence; unchanged innovation marginals do not guarantee contamination robustness.

## Controls and falsifiability

The off control sets B=0. The fixed correspondence control cyclically sends B_c to B_(c+1 mod C), keeping every real variable's L_k and propagation untouched. Its K is a block permutation with the same determinant and identity diagonal blocks. Neither control is fitted or selected. They test whether correct assignment adds value beyond changing the joint geometry/volume.

Source normal NLL, stable residual cofluctuation, exact marginal preservation and real detection are distinct claims. Global centering removes only the unconditional mean; remaining centered covariance can still contain context-dependent mean error. All public targets and old controlled banks are development-exposed. This one-seed package does not establish independent FRFT benefit, causal factors, real-domain generalization or a finished method.
