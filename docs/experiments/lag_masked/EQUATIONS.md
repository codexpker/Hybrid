# Mathematical contract

Let X in R^(192×C) be one legally available, globally preprocessed window; the score is published only at its final timestamp. No current-window instance statistics are used. Write X_cp in R^16 for patch p=0,...,11. In each random pair m_cp=1 hides a patch and 1-m_cp hides the complementary patch. All operations below are independently evaluated for each view.

## Visible coordinates and lag reading

$$
\widetilde X^{(v)}=X\odot(1-m^{(v)}),\qquad
E^{(v)}=\operatorname{MMA}_{\theta}(\widetilde X^{(v)}),\qquad
\alpha_p^{(v)}=\sigma\!\left(g_{\theta}\!\left(C^{-1}\sum_cE_{cp}^{(v)}\right)\right).
$$

For physical lag l in {0,1,2,4,8,16,32}, collect the original-time indices 16p+j-l, j=0,...,15. The candidate is invalid if any index is negative or all its entries are hidden. Otherwise hidden entries remain zero and their sixteen visibility bits V are supplied. No wrap or cross-view tensor is used.

$$
Z_{sp l}^{(v)}=F_{\alpha_p^{(v)}}\,
      \widetilde X_{s,\{16p+j-l\}_{j=0}^{15}}^{(v)},\qquad
F_\alpha=E\operatorname{diag}
       \left(e^{-i\pi\alpha n_j/2}\right)E^\top .
$$

E and n_j are the fixed orthogonal dFRFT basis/index from torch-frft0.8.1. F_0=I and F_1 is the normalized DFT to measured numerical tolerance. This is a representation transformation inside a reconstructive model, not a claimed change-of-variables density.

For band h, concatenate the four real coefficients, four imaginary coefficients, V, l/32 and same-view sender encoder E_sp into a89-vector u_splh. Shared maps produce

$$
q_{cph}=W_qE_{cp}+e_h,\qquad
k_{splh}=W_ku_{splh}+e_h,\qquad
v_{splh}=W_vu_{splh},
$$

with sixteen-dimensional q,k,v. Within each band,

$$
a_{c,s,l,p,h}
=\operatorname{softmax}_{(s,l)\in\mathcal V_p}
\frac{q_{cph}^{\top}k_{splh}}{\sqrt{16}},\qquad
\rho_{cph}=\operatorname{softmax}_{h}(W_\rho E_{cp}),\qquad
R_{cp}=W_o\operatorname{concat}_{h=1}^{4}
 \left[\rho_{cph}\sum_{(s,l)\in\mathcal V_p}a_{c,s,l,p,h}v_{splh}\right].
$$

The bracketed read is defined as zero when the valid set is empty. All maps are shared across variables and datasets. The full reconstruction is head(E_cp+R_cp), with W_o=0 at initialization. Fixed-order arms replace alpha with0 or1 during actual training. The self control restricts candidates to s=c and also derives alpha from E_cp alone, removing peer information from the coordinate context. The zero-lag control removes explicit nonzero-lag candidates, while retaining the full original temporal Mixer.

## Native loss and deployment score

Merge the two predictions using only each patch's hidden-view reconstruction. Let psi be the official shared patch embedding, Linear(16,64) followed by division by sqrt(sum of squared features+1e-4).

$$
L_{rec}=\frac{1}{BC\,12\,16}
\sum_{b,c,p,j}(X_{bcpj}-\widehat X_{bcpj})^2.
$$

The native code reshapes the similarity to (B C,12,12), with PyTorch cross entropy treating its middle axis as class. Thus the retained, non-augmented native term is exactly

$$
L_{patch}
=-\frac{1}{BC\,12}\sum_{b,c,q}
\log\frac{\exp\{\langle\psi(\widehat X_{bcq}),\psi(X_{bcq})\rangle/.1\}}
{\sum_{p}\exp\{\langle\psi(\widehat X_{bcp}),\psi(X_{bcq})\rangle/.1\}},
\qquad L=L_{rec}+.005L_{patch}.
$$

The package calls the original function rather than substituting a different contrastive reduction. Original patches enter this loss and the following score only after prediction.

For five fixed complementary mask pairs indexed j,

$$
S_\theta(X)=\frac15\sum_{j=1}^{5}\frac1C\sum_{c=1}^{C}
\left[
|X_{c,191}-\widehat X^{(j)}_{c,191}|
+1-\cos\{\psi(X_{c,176:192}),\psi(\widehat X^{(j)}_{c,176:192})\}
\right].
$$

The mean is over scores, not reconstructions. The last sixteen-point patch cannot be published before timestamp191. There is one score for every Z/U/F/N/S model; no old density, V, background ratio or per-domain readout is added.

## Source and target objectives

Let L_TEP, L_HAI and L_T denote the exact normal/reconstructive objective above on the indicated data, not true anomaly-class labels.

$$
L_{source}=\tfrac12 L_{TEP}+\tfrac12 L_{HAI},\quad
L_U=L_T+\tfrac12 L_{TEP}+\tfrac12 L_{HAI},\quad
L_S=\tfrac12 L_{TEP}+\tfrac12 L_{HAI}.
$$

U's target windows are mixed and unlabeled. Reconstruction may absorb anomalies; replay is not a robustness guarantee. S deletes only the target term, preserving source indices, source forward randomness, coefficients and optimizer settings. N substitutes known-normal target FIT and retains these source coefficients; it is a separate permission.

$$
L_F=L_{normal\ support}+\tfrac12L_{TEP}+\tfrac12L_{HAI}
 +\sum_iw_i\operatorname{softplus}
   \left(1+\frac{S_\theta(X_i^-)-S_\theta(X_i^+)}{a}\right).
$$

Event windows are not reconstruction-normal targets. The event stratum weights sum to1. The fixed scale a is initial-model normal SOURCE FIT score MAD, lower bounded by1e-6. Normal-support continuation removes only the last term. Random-initializationF removes project network pretraining, while retaining its own source-normal score scale, preprocessing and replay permissions. U and F independently start from their own Z. None of these objectives uses QUERY labels or an evaluated block's online update.

Source selection minimizes the predetermined balanced normal SELECT total objective, at0 and every200 updates, with earliest tie. Target modes use their fixed budget endpoints. Neither lower source loss nor mathematical consistency is stated to establish detection effectiveness.
