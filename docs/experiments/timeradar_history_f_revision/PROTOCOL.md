# Decoder-only ranking gradient in TimeRadar history F

The parent is [2eda9604c04bef4748d41edb09c859596bc80a66](https://github.com/codexpker/Hybrid/tree/2eda9604c04bef4748d41edb09c859596bc80a66). This is a fixed development revision to F after the original F results. The architecture, Z/U, structural ablations, and public comparisons retain their archived results.

## Update definition

Let \(H\) be the history encoder and all history interaction parameters, and \(D\) the native decoder. Both objectives use the fully conditioned forward. With the original objectives and coefficient one, the gradients supplied to the same AdamW optimizer are

$$
g_H=\nabla_H L_{\rm copy},
\qquad
g_D=\nabla_D L_{\rm copy}+\nabla_D L_{\rm pair}.
$$

The native score, support scale, margin-one softplus objective and weighted pair plan are unchanged. Accumulate the 32 copy-window gradients first. Apply pair backpropagation with its input parameter list restricted to the native decoder. Then execute one optimizer update. AdamW retains its original trainable parameter groups and decay. History remains trainable through copy loss and can change indirectly when decoder updates alter the next copy gradient. All pair forwards retain active history. The frozen native non-decoder state is checked by hash.

The first update checks repeated conditioned copies and endpoint variance at identical inputs and state. The first two updates compare accumulated decoder changes against the direct pair derivative and check bitwise preservation of history and interaction copy gradients. The second update requires nonzero copy gradients in both new paths, accommodating the original zero output initialization in the official-start arm. The decoder must receive a nonzero pair gradient. The fixed endpoint is step 240, with the original AdamW, learning rate, 24-step warmup and parameter groups.

## Matched panels

The archived 12 tasks, numeric support footprints, exact pair/copy plan and scaler are unchanged. Each task trains project-source history F and official-start history F under the same modified backward rule. The official-start arm resets the whole project state and retains official upstream weights. No arm starts from U. Score the 24 new weights on the archived QUERY axes, with the same V and availability. Compare with the original F arms, same-axis Z, and the existing normal-support control on PSM and SWaT. SMD F and all its reference rows use the original ten eligible devices, aggregated per device. The original 28-device public and U panels remain separate.

## Short diagnostics

[The diagnostic plan](diagnostic_plan.json) is sealed before diagnostic forwards. It uses 32 prespecified legal endpoint ticks per labeled support class, 16 normal SELECT windows, and five existing qualified ticks per archived clean/relative-shift/amplitude triplet. The epochs and scores do not select these indices. SELECT is outside F optimization and provides original target normalization statistics. The fixed gradient batch is row zero of the archived support plan. At each checkpoint compute both unrestricted objective gradients separately before any update. Log group norms, cosine, positive ordering mass and unit-margin mass. At revised endpoints these are descriptive derivatives of the two objectives and the execution checks separately certify the applied gradient restriction. Use parent weights to calculate group L2 displacement.

For \(M=10\) matched copies, \(E\) is the squared difference between the copy mean and observation, averaged over the designated time/channel axes. \(V\) uses sample variance over copies, followed by the same axes. Verify window by window that \({\rm Copy\ MSE}=E_{\rm full}+0.9V_{\rm full}\). The final-time reductions use the same channel average and the native \(V_{\rm end}\) remains the score. Injection size is the RMS complex latent residual divided by the RMS native latent representation. Existing QUERY banks contribute only post hoc V quantiles over normal and anomalous labels. The new E diagnostics are from the fixed small panel. No score weights, cutoffs, windows or task lists are chosen from these results.

## Artifact reconstruction

Use the unchanged TimeRadar environment with repository source on PYTHONPATH. Run `python -m hybrid_tsad.timeradar_history_revision prepare WORKSPACE OUTPUT`, then prepare the diagnostics with `python -m hybrid_tsad.timeradar_history_f_diagnostics WORKSPACE OUTPUT plan`. The two domain arguments run the original fixed diagnostic panel, and `--revised` runs that same panel after the new checkpoint is sealed. The `query` action reads archived V banks only. Run the four-GPU queue with `python scripts/run_timeradar_history_paper.py WORKSPACE OUTPUT --revision`. Rebuild final tables with `python -m hybrid_tsad.timeradar_history_revision evaluate WORKSPACE OUTPUT`. The work requires access to the archived research-server artifacts. The repository includes numeric results, model and score hashes, and gradient witnesses.
