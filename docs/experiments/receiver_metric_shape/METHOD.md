# Residual metric and receiver adaptation

## Problem and evidence

Holding a receiver's eight-point conditional mean fixed previously gave three different outcomes. Simple scalar precision improved public AP but suppressed delayed receivers in the system's high-score set. The relation-conditioned scalar variance recovered part of their rank while losing AP on two targets. Two explanations can coexist. The scalar metric removed directional information among the eight times, and the fitted scale could discount a forecast whose mean was strongly constrained by the normal level interval. We test both with one fixed factorial design.

## Physical representation and detector

Use the three archived endpoint receiver parents with their shared normal TEP and HAI training permissions. For receiver \(c\), only past observations and legally arrived peer observations enter the condition. The receiver's last eight values \(Y\) enter only its residual. One system decision is released at the block endpoint. Normal intervals, lag selection, sender-validation features, fractional coordinates and the learned source mean remain as in the [parent definition](../receiver_conditional/METHOD.md).

Let the old physical precision be \(P=P_{\mathrm{standard}}/s^2\) and set
\[
v_{\rm old}=\mathrm{tr}(P^{-1})/8,\qquad A=v_{\rm old}P .
\]
Then \(P=A/v_{\rm old}\) and \(\mathrm{tr}(A^{-1})/8=1\). Thus changing \(I\) to \(A\) at the same variance preserves mean marginal variance. Determinant need not be one. For dimensionless shape \(H\in\{I,A\}\), physical precision is \(H/v\). Local energy is \(Q=(Y-\mu)^\top H(Y-\mu)/v\). The sole system decision averages the largest \(\lceil\sqrt C\rceil\) per-receiver normal-FIT upper-reference-scaled values of \(\log(1+Q/8)\). All targets use **A without the projection feature** for the formal Z/U/F version.

## Fixed-weight interventions and matched fits

The zero-centered projection intervention sets only standardized level_projection to zero, its normal-FIT center. It leaves the normal constraint on the mean in place. The direction intervention substitutes \(A\) for \(I\) at the original conditional variance. Each is scored first with the archived source calibration and separately with its own same-plan source-FIT recalibration. These frozen fits share their coefficients. In the factorial experiment, \(I\)/keep uses its archived fit; \(I\)/drop, \(A\)/keep and \(A\)/drop are refit from zero per parent. Removing projection fixes its coefficient to zero throughout optimization. The candidate still has access to the other relation features under both source training and deployment. Correlated features can retain indirect information about the level constraint.

The history-scale baseline \(v_0\), 13 standardized and clipped relation features, ridge coefficient, 147,456 receiver draws per fit, optimizer, convergence rule and calibration plan follow the [scalar-scale definition](../relation_residual_scale/METHOD.md). For \(v=v_0\exp(u)\), \(u=6\tanh((b_0+b^\top z)/6)\), the fitted training target is \(r^\top Hr/(8v_0)\), using the residual of the deployed source mean. The per-coordinate physical Gaussian NLL is
\[
\tfrac12[\log(2\pi)+Q/8+\log v-\log\det(H)/8].
\]
The fixed log determinant and \(\log v_0\) drop out of coefficient optimization for a given shape. Both are included when comparing physical NLL across shapes on normal panels. The old \(I\)/keep corner, source interventions and refits retain separate identifiers.

## Stage-specific permissions

The Z network \(W_Z\) determines **all** metric features, including both mean-head gain features, the source variance and the directional shape. Its source calibration is fixed. A separate 16-by-2 mean-head matrix \(W\) is eligible for U/F updates; no encoder, lag weight, scale, shape, interval or calibration parameter receives a target update. In the decoder write \((u,b)=2\tanh(\phi W)\), with fixed direction vector \(D\), scale \(s\) and level limits. Its standardized correction is \(uD+\mathrm{clip}(u\bar D+b)-u\bar D\). Every branch evaluates \(Q_W=(Y-\mu_W)^\top P_Z(x)(Y-\mu_W)\) at its own fitted mean. In particular the target-updated gains do not feed back into \(P_Z\).

We store the quadratic, cross and Gram terms for the fixed design \([D,\mathbf1]\) using \(s^2P_Z\) in standardized residual units. A real source SELECT batch compares direct physical autograd gradients and deployment scores with cached derivatives at both source and perturbed means. Each target starts independently from the same Z. Robust and Gaussian U use identical 2,000-step plans, 16 target and 8 windows per source per step. Their target terms are \(12\log(1+Q_W/4)/16\) and \(Q_W/16\), respectively; both use Gaussian normal source replay. Thus finding ordinary replay competitive would constrain a claim about the robust objective, independently of the value of a source initialization.

F uses 240 matched steps of normal-support learning and source replay plus the archived weighted softplus margin-one ranking on the **final deployed system score**. Normal-support continuation removes only the ranking term. The initialization control skips project network pretraining and uses the same architecture with its own random source-state mean, source normal interval, source-FIT scale fit, score calibration and legal replay. It tests the effect of project network initialization under shared statistical permissions. Target labels outside the fixed eligible support are confined to evaluation. Source FIT fits and calibrates the detector; target normal SELECT supplies diagnostics only.

## Scope of attribution

Public endpoints and isolated QUERY are separate panels; the full SMD cohort contains 28 machines and the F cohort contains 10. Scores are compared within the same series, endpoint axis and parent seed. Unavailable support on the other 18 devices remains missing. All public targets and controlled banks have historical development exposure. Normal energy tails and mixture-domain fits do not certify an operational false-alarm rate. The four corners and two direct interventions are explanatory comparisons; only the predeclared candidate enters the adaptation package.
