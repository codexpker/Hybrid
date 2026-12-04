# Learning the same normal score on real and relation-edited sources

## Problem and reason

The working detector's normal joint likelihood has responded to some delay violations, but normal modeling improvements have not consistently improved final anomaly ranking. Earlier proxy supervision and the latest propagation/readout revisions have separate numerical identities. This experiment asks whether end-to-end source supervision on the deployed normal score adds useful relation discrimination and whether source-task replay preserves it during ordinary mixed learning. No extra classifier or score mixture is introduced.

## Actual differentiable model

Let H be the 64-point history and Y the following eight observations of all C variables. The inherited protected encoder produces the normal mean terms, history-selected causal response, physical precision and two mixture modes. The residual is rθ=Aθ(H)Y−mθ(H), with strictly delayed structural responses and unit triangular determinant. The normal score remains
\[
S_\theta(X)=-\frac 1{8C}\log\sum_k\pi_{\theta k}(H)
\exp\left[-\frac 12\sum_c
\left(r_{\theta c}^{\top}P_{\theta kc}(H)r_{\theta c}
-\log|P_{\theta kc}(H)|+8\log(2\pi)\right)\right].
\]
The precision and logdet are live functions of the updated networks and response conditions. The score is released only at the completed block end. Current receiver truth enters residual evaluation, with prediction/precision/order and history selection determined before it.

The source module registers the complete existing 7,484-parameter encoder, mixture and peer-level networks. Native code ancestry is FractionalDensity → receiver/coherent/increment/envelope networks → protected structural density → trained peer-level correction. The cache-building decorator on peer_state.features is bypassed solely on the live training path. Gradients flow through actual raw-window FRFT, tokens, attention, relation read, prediction and joint NLL. The old cache API remains available to historical callers.

## A history-supported teacher pair

Use a fixed teacher θ₀ equal to the working source initialization, with its protected and peer weights. Select a currently proposed distinct sender j and receiver c at the existing physical lag 4. Check that exact sender/gain on three earlier complete forecasts. For each historical block, compare the full candidate's uncentered residual risk with the full own prediction. Those reference responses and the current fitting history are separated in actual 216-point source windows. Historical predictor contexts overlap, so independent-observation or coverage guarantees are not asserted. The teacher itself has the declared prior normal-source learning.

Define B₀(H)=I−A₀(H). An external driver edit u places a signed two-point pulse at leads 0,1 of j. A relation-preserving perturbation is
\[
\delta_{\rm preserve}=(I-B_0)^{-1}u=u+B_0u,
\]
where B₀²=0 within the eight-point block because the structural delay is 4. All receiver responses occur at leads 4,5. Move only the selected receiver response to 6,7 for δ_disrupt. Hence perturbation energy, sender pulse, receiver amplitude, support and boundaries match, while
\[
r_0(Y+\delta_{\rm preserve})-r_0(Y)=u
\]
and the selected receiver's residual changes only under disruption. This exact reference identity is checked alongside full historical prediction risk. It does not certify the driver event as globally normal. It is a frozen model-supported proxy relationship, not known physical causality or a true target fault label.

Generic supervision uses clean versus an ordinary signed amplitude edit. It has the same architecture, source windows and update permissions. It supplies a necessary comparator for extra ranking supervision, without claiming relation preservation or equal-energy certification.

## Source and mixed objectives

With a fixed source scale a, use
\[
L_{\rm pair}=a\,\mathbb E\,\operatorname{softplus}
\left(1+\frac{S_\theta(X_{\rm preserve})-S_\theta(X_{\rm disrupt})}{a}\right).
\]
The normal term uses genuine source windows only. Arm A minimizes real normal NLL. B adds 0.1L_pair from relation proxies. G uses the generic counterpart under the same optimizer and budget. The teacher, source pools, scoring definition, scale, auxiliary weight and source selection policy are frozen before target evaluation.

Ordinary mixed U uses target FIT likelihood plus normal source replay. The retained version adds the identical source proxy objective. Both update all the same live networks and have the same 2000 target/source exposures and final endpoint. The model is frozen before QUERY scoring. Target likelihood may learn anomalous observations, and source-task replay has no automatic contamination-identification guarantee.

The core is A/B source initialization × ordinary/relation-retained U. G with ordinary/generic-retained U controls the source of auxiliary supervision. One development seed is used first. The parameter space, raw target plan and source replay match. No actual trained-network feature cache is reused after a weight change. [Fixed protocol](PROTOCOL.md) · [Reproduction](REPRODUCTION.md)

## What this experiment can establish

A change in source paired loss or gradient is insufficient. The test requires additional final-score discrimination relative to normal-only and generic learning, actual public detection, and retention or net QUERY improvement relative to own Z and ordinary replay. Independent time/Fourier/adaptive-representation or frozen-representation claims require the corresponding later matched training controls. Their use is conditional on a useful core signal, and their contribution is not inferred from gradient flow alone.

## Source-only learning-dose supplement

A subsequent, bounded P/C intervention tests the original objective's learnability and actual optimizer strength. It changes no model or score and does not reinterpret the old weak-dose experiment as a high-dose comparison. [Supplement mathematics](DOSE_METHOD.md) · [Results and normal-risk caveats](DOSE_RESULTS.md)

## Fixed C880 target and source-only continuation

The same score and full network are used for C880 Z, ordinary U, retained U and one shared S. The source-only control removes N_T without renormalizing N_S or the fixed pair term. [Full continuation contract](C880_METHOD.md) · [Real and mechanism results](C880_RESULTS.md)
