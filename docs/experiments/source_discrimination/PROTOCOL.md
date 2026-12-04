# Source discrimination retained during mixed learning

Position frozen on 4 December before this version's target scores. The method question remains weak multivariate departures and propagation timing, with time-frequency conditional normal learning and Z/U/F. This experiment changes learning, not the parent's normalized joint NLL score.

## Live parent and parameters

Initialize the exact protected 4c receiver, its trained peer-level vector and mixture noise. Remove the feature-building no_grad wrapper on the live path. Register all existing encoder, FRFT order, patch attention, peer/state, receiver relation, response, decoder, covariance/noise and peer-level parameters in one optimizer. There is no new output head or score coordinate. The inherited fixed normal statistics, response envelope and source buffers retain their values. Current receiver truth enters only residual and NLL evaluation.

The zero-response descriptor norm uses vector_norm/sqrt 8, an equal forward expression with a defined zero subgradient. The old scalar sqrt-of-square form generated NaNs in the newly exposed backward. This is an engineering repair and is checked against the exact parent NLL.

## Frozen source pairing teacher

Each sampled source record supplies 216 points, including three complete 64→8 reference forecasts ending at 71,103,135, followed by the scored 72-point block [144,216). The frozen 4c teacher proposes its current historical lag 4 edge j→c and signed gain. Re-evaluate that same edge/gain on each complete reference block, with the full trained own forecast and protected sender reference. Require actual uncentered MSE improvement over the complete no-peer prediction in all three blocks, by numerical margin 1e−5(MSE_own+.01). This is validation of a complete predictor, without a centered-regression surrogate or free intercept. Current truth does not qualify a relation.

On the current block, introduce a signed two-point driver pulse at leads 0,1, with amplitude equal to sender historical SD including the inherited .01 floor. Propagate all responses through the actual frozen lag 4 triangular structural map. The relation-preserving proxy contains the driver at 0,1 and permitted follower responses at 4,5. The broken proxy moves the selected validated receiver's response to 6,7. The sender edit and all other channels are identical, the response amplitude/support are identical and no boundary is truncated. Full perturbation energy is equal. Verify the selected reference structural residual changes by zero in the preserving proxy and by positive energy under disruption. The external driver innovation is common to both and is not labeled globally normal. Only genuine source observations receive the normal NLL objective.

A generic-edit control uses the same number of raw source windows and scored views, with clean versus a two-point signed amplitude change in an independently selected channel. It tests ordinary proxy supervision under the same structure and permissions. Generator variable identities never enter source training. Archived mechanism records are not used to train these pairs.

## Fixed learning and selection

One initial development seed 2025. Source arms A normal-only, B normal+relation pairs, G normal+generic pairs share the exact initialized weights, source-window pool,32-window normal batches (16+16), parameter set, optimizer and 960 update attempts. Fresh AdamW1e−4, weight decay 1e−4,80-step warmup, gradient norm cap 1. Each paired update additionally scores four proxy pairs per source, independently from the clean batch. Additional presentations and process time are recorded.

Set a=max(1e−4,1.4826 MAD of initial parent NLL on 64 fixed clean FIT windows per source), frozen. Pair loss is a·mean softplus[1+(S_preserve−S_disrupt)/a], coefficient 0.1. S is the unchanged per-dimension joint normal NLL. Source SELECT every 80 steps uses a separate normal pool and separate frozen proxy stream. Admit only endpoints with normal SELECT no greater than initial normal SELECT+0.1a. Choose the earliest minimum SELECT normal NLL+0.1pair loss for paired arms, and SELECT normal NLL for A. Initial weight is an eligible fallback. No target selects an endpoint or coefficient.

## Mixed learning comparison

U always starts independently from the selected source endpoint. Use the archived complete 2000-step target plan and 8+8 source replay. Fresh AdamW1e−4,200-step warmup, same weight decay and clipping, final endpoint only. Ordinary U minimizes target mixed NLL plus balanced normal-source replay. It does not certify the target samples as normal. Retained-task U adds 0.1 times the same source pair objective. All parameter permissions, target/source batches and update counts match.

Execute A→ordinary, A→relation-retained, B→ordinary, B→relation-retained. The generic control supplies G→ordinary and G→generic-retained. These six U arms and their three shared source Z endpoints cover PSM, fixed SWaT and all SMD28. No Z threshold gates these comparisons. No robust contamination identification is claimed.

Only after the fixed core comparison establishes a useful effect will the same configuration receive two additional matched seeds, eligible-event F and the specified representation/coordinate controls. None of those unexecuted extensions can be claimed by this single-seed development study. Mechanism evaluation keeps the three archived draws 680001,848021 and 1204064, the original 8-point 0.35σ weak change and legal propagation/extra delay. The name fresh for 1204064 is inherited from its first creation in a prior round. All three draws and all real targets are development-exposed in this experiment. None enters source proxy training.
