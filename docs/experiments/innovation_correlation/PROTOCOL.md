# Fixed marginal-preserving innovation correlation development

Frozen before target evaluation,4 December2026. Continue490e1d7 with complete4c907711 seed2025 working parent. No R/G representation, classifier, teacher eligibility, CPC, proxy ranking, background ratio or new pooling enters this model. All parent parameters and buffers remain frozen.

## Statistical object and exact operation

The original strict-lag structural innovation r=A(H)Y−m(H), unit Jacobian, two priors and physical per-receiver temporal precision P0_c(H) are unchanged. Let P0_c=F_c F_c^T (lower Cholesky); mode k scales it by tau_kc. Define
L_kc=tau_kc^(−1/2) F_c^(−T), so D_kc=L_kc L_kc^T is exactly the original innovation covariance, and z_kc=L_kc^(−1)r_c=sqrt(tau_kc)F_c^T r_c.
L is an explicitly chosen covariance factor, not asserted to be lower triangular.

For rank2 B_c in R^{8x2},
Q=I+BB^T; T_c=chol(I8+B_cB_c^T); K=T^(−1)QT^(−T); Sigma_k=L_k K L_k^T.
K is shared across modes and K_cc=I8. Thus the single-receiver INNOVATION marginal in each mode is preserved. This does not assert that the observed Y marginal after the existing structural propagation is unchanged.

For u_k=Tz_k and M=I2+B^TB:
E_k=||u_k||²−(B^Tu_k)^T M^(−1)(B^Tu_k),
log|K|=log|M|−sum_c log|I8+B_cB_c^T|.
Each mode receives the energy change and logdetK before the unchanged exact logsumexp and division by8C. Do not average mode corrections after mixture reduction. Use float64 for the small correlation solves/determinants, keeping the frozen parent and mapping features in their original float32 convention.

## Sole trainable mapping and input

Use the parent's frozen history encoder on a SEPARATE centered-history call: for each variable, H_c−mean(H_c), reshape(B*C,1,64), call parent.encoder.encoded, obtain48 coordinates. This is the same feature call used by the own-history branch; the complete parent's original raw-input forward is NOT replaced or centered. The new mapping is48→32 GELU→16, shared over variables/datasets,2,096 parameters. Per-variable output reshapes8x2 and is radially capped at Frobenius3. No Y, source teacher edge or event identity enters B.

Seed2025. First layer has ordinary seeded initialization; final weight std.001, bias0. This small NONZERO initial state is step0 and eligible for selection. Exact B=0 is a separate bypass check, not the training initial state.

## Normal data, selection and budgets

Use complete normal TEP+HAI record/role ranges. All legal72-point starts are eligible. Generate full-record256-start strata and cycle them, sampling within strata; no216-point eligibility or relation teacher mask is used. Train1,920 updates,32 windows/source/update. Fresh AdamW lr.001, wd.0001, clip1, constant learning rate, no warmup. Each source contributes.5 times its per-dimension original NLL. Every80 steps including0 evaluate a fixed SOURCE SELECT panel with one random legal window per256-start stratum in ALL normal SELECT records. Select earliest minimum two-source mean; retain source-specific curves and final.

Cache only truly frozen parent history features/innovations/mode statistics. Recompute B,K, energy and determinant with gradients at every update. Fit plan and source replay remain legal original records and roles; compressed fixed-score caches are not used to train B.

Normal diagnostic windows are nonoverlapping72-point tiles within first/second halves of each source record, separately FIT/SELECT. Report physical innovations and each mode's whitened innovations, centered cross-variable covariance, mean outer-product contribution and repeatability. Mode-weighted and unweighted moments are distinguished; mixture data whitened by one component need not globally have identity covariance. Conditional moment diagnostics do not certify normal factors or target calibration.

## Fixed target package and controls

Public Z covers PSM,SWaT,SMD28 on original panels and preprocessing. Score selected model, exact off and one fixed variable correspondence control: B_c←B_(c+1 mod C). The latter permutes only innovation correlation blocks; L_k and the structural response stay at their real variables. It is never trained or selected. Reuse compatible parent scores or check them in the same necessary parent forward.

PSM/SWaT U each2,000 final updates, independently from selected Z; one shared S2,000 final updates. Only2,096 mapping parameters update. Original target plans expose16 target windows/step; replay is8 normal windows/source/step, with one common legal source plan for both U and S. Fresh AdamW lr1e−4,wd1e−4,200-step warmup,clip1. U=N_target+.5N_TEP+.5N_HAI. S deletes target only, without rescaling source. Full correlated mixture NLL including logdet gradients is used. Mixed target likelihood can absorb abnormal correlation and offers no contamination guarantee.

Z is not an execution gate. No new F,SMD U,seed,rank,norm cap,coordinate or loss search. Compare U−Z and U−S, and retain complete4c ordinary U as an archived reference with different update permission.

Reuse original exposed delay/propagation, legal/illegal platform and eight-point.35sigma banks, original and subsequent archived draws. Report complete on/off system NLL; no oracle variable chooses deployed score. All real targets and existing banks have development exposure. No automatic replacement of the working parent or further candidate after this fixed package.
