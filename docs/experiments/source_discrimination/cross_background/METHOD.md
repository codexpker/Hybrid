# Cross-background proxy reference with a shared fractional relation representation

## Problem, evidence and targeted operation

The old same-background NLL ranking term learns a source pair ordering but does not reliably separate real normal and abnormal backgrounds; retained U partly preserves synthetic delays while losing real AP. This experiment changes the learning object, not another NLL scale. A shared representation directly learns a reference between genuine normal source windows and sampled proxy corruptions. A separate temporal correspondence task updates the SAME representation on unlabeled target observations.

This is a fixed complete arrangement, not a claim of algorithmic originality or a detector already proven on real data.

## Representation and one score

Let H in R^{64 x C}, Y in R^{8 x C}. History-only m_c=mean(H_c), u_c=sqrt(var(H_c)+.01) are retained as asinh(m_c),log(u_c), not discarded. A copied compatible fractional encoder produces h_c in R^{48}. Its global history-conditioned order a(H) determines the common8-point real/imaginary transform U_a in a window.

For lags l in{0,4,8,16}, take raw sender pieces [H;Y]_{64-l:72-l,d}; align in ORIGINAL time, normalize by sender H level/scale and transform using the same U_a. The shared token map and learned lag vectors form t_{dl}. The current receiver token t_{c0} and W_H h_c query all sender-lag keys, excluding c's trivial lag0 identity and including a learned null:
q_c=Q(t_{c0})+W_H h_c,
w_{c,dl}=softmax(q_c^T K(t_{dl})/sqrt(24)),
r_c=sum w_{c,dl} V(t_{dl}).
The source's compatible qkv/token/order parameters are genuinely trainable.

A shared MLP maps [h_c,t_{c0},r_c,t_{c0}-r_c,t_{c0}*r_c] to f_c in R^{24}. Learned variable pooling rho_c=softmax(w_pool^T f_c/sqrt(24)) gives f=sum rho_c f_c. The ONLY deployed score is s=w_score^T f+b. Local logits and rho_c local contributions are diagnostic decompositions of this same linear head, not extra scores.

There is no normal density, variance prediction or conditional reconstruction module here. Current Y is allowed in this discriminative representation after it has all arrived; no claim is made that earlier positions were scored earlier. New input permissions are explicit and differ from a conditional mean predictor. The method does not feed any old scalar NLL into a head.

## Source objective

Use only true normal source bases as the normal class. This first classifier's normal population is the fixed teacher-qualified subset, not all normal source windows or all normal target conditions. Qualified teacher disruptions or matched generic perturbations are the proxy class:
L_cls=E_N softplus(s)+E_proxy softplus(-s).
Average the two domains equally. Preserve means model-relationship preserving ONLY and is not included in the normal class or loss. L_rel is deliberately absent. Under unrestricted population balanced binary classification, the optimum concerns log(p_proxy/p_N); this is not a real anomaly density or probability assertion. The actual finite classifier and later temporal regularization need not attain even that optimum.

## Target temporal correspondence

z_H=normalize(W_H mean_c h_c) reads H only. z_Y=normalize(mean_c B token_Yonly(Y_c)) reads Y only, using Y's own mean/scale and its own shared order computation. B is also the detector's block projection, and W_H is also its receiver query map. Thus the target task updates parameters actually used by the logit, not an isolated projection head.

For endpoints e_i, valid negatives satisfy |e_i-e_j|>=72, i!=j and nonidentical complete raw windows (exact duplicates are excluded by their SHA256 identities). The diagonal is the positive pair. With L_ij=z_Hi^T z_Yj/.2, use the mean forward/reverse masked cross-entropies. These different latent projections are learned to align; their independently conditioned raw fractional coordinates are not asserted identical. Only detector relation comparisons use the common history-conditioned coordinate.

L_U=L_source+L_time; S removes L_time under the same source exposure and optimization. Positives encode actual time association, which may include anomalies. No normal-center pull, injected target anomaly, hidden target label or anomaly-rate assumption is used.

[Fixed execution and selection](PROTOCOL.md) · [Near-neighbor distinctions](RELATED.md)

## Actual implementation capacity

The trained detector has 12,724 parameters: history encoder 2,618; shared history projection 1,176; block projection 600; lag and null embeddings 144; fusion 8,136; pooling 25; final head 25. Source classification reaches every group. The temporal task reaches the actual fractional history encoder and both shared projection maps. The compatible parent is copied as an initializer, not frozen or fed as a scalar. Density decoder and conditional precision parameters are absent. There is no conditional density interpretation and therefore no change-of-variable density Jacobian assertion for this discriminative FRFT feature map.
