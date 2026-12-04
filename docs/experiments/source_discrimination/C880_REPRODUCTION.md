# C880 continuation reproduction and access

The [fixed contract](C880_PROTOCOL.md) and [model/loss definitions](C880_METHOD.md) are the scientific specification. This appendix records execution and access conditions. No historical A/B/G training or old F is relabeled as a C880 result.

## Execution

Use the existing author environment, lawful original data roles, source_pool.pt and archived initialization chain. Native receiver inputs and normalized joint likelihood are unchanged. The exact C880 selected checkpoint is checked by SHA before loading. The warm environment is reused; actual CUDA work runs despite the existing NVML reporting warning.

With repository src on PYTHONPATH, from the established research root:

~~~sh
python -m hybrid_tsad.native_fraction.source_discrimination c880-prepare
python -m hybrid_tsad.native_fraction.source_discrimination c880-check
~~~

Prepare freezes one source plan. It contains actual raw normal replay banks, frozen qualified masks, normal and pair draw indices and learning rates. The fixed seed streams are90127/98131. The public [plan metadata](c880/plan.json) and [index rows](c880/source_plan.csv) identify the private source-plan artifact.

Run four worker IDs on four distinct available A40 devices:

~~~sh
python -m hybrid_tsad.native_fraction.source_discrimination c880-queue 0
python -m hybrid_tsad.native_fraction.source_discrimination c880-queue 1
python -m hybrid_tsad.native_fraction.source_discrimination c880-queue 2
python -m hybrid_tsad.native_fraction.source_discrimination c880-queue 3
~~~

Worker3 first trains the ONLY shared S and checks its source behavior. All workers train their disjoint target tasks in ordinary/retain pairs, seal final weights, stream new score banks and measure source/mechanism behavior. Source S uses a dedicated six-input source-only graph; there is no target forward hidden behind a zero coefficient. Its final checkpoint is shared for all target QUERY scoring.

Queue code explicitly passes lambda_star to retained U/S. Every updated model recomputes neural features and live precision from raw windows. Target unique-window caching, frozen raw source banks and proxy views are not frozen learned feature caches. Scores use changed weights and the original legal axes. Where QUERY is nested in public, the Z subarray equality is checked rather than running a different-footprint forward.

Run CPU sealed-bank evaluation alongside workers:

~~~sh
python -m hybrid_tsad.native_fraction.source_discrimination c880-collect
~~~

This opens target labels only after the task's immutable bank receipt exists, independently checks AP/ROC and uses the inherited pinned VUS implementation. Posthoc distributions include endpoint-normal, current8-normal and complete72-footprint-normal groups, plus event-level ranks. They do not fit thresholds or parameters.

After the retained-U snapshots exist:

~~~sh
python -m hybrid_tsad.native_fraction.source_discrimination c880-counterfactuals
python scripts/build_source_discrimination.py
python scripts/plot_source_discrimination.py
~~~

Counterfactuals use actual Adam states before1/1001 on predeclared PSM, SWaT and machine-2-3 retained trajectories. All clones are discarded. They compare whole actual updates, not a gradient norm interpreted as a parameter contribution.

## What is verified

[Initial state, coefficient and graph check](c880/check.json) records explicit N_T/N_S/P_S losses, first combined gradients, eager/captured early-update agreement, all-state restoration, reset Adam and receiver isolation. S has no target objective or forward. [Pretraining identity and budget](c880/pretraining_contract.json) was written before launch.

The old .1 graph default remains available to archived entry points, but new retained/S jobs explicitly pass59.691667556762695. Formal receipts check all7484 trainable parameters, fixed2000 optimizer steps and final-only weights. Source/target plans and weights are individually identified. New source checkpoints do not overwrite C880 or any historical endpoint.

Source SELECT and controlled records remain diagnostics, not target checkpoint selection. C Z source and mechanism outputs reuse the tensor-identical sealed C880 diagnostic endpoint. S is measured once. All28 SMD machines remain in each public/query comparison; sample training-seed SD is NA for this one-seed experiment.

## Access and reproduction levels

1. Published full-precision CSVs rebuild current tables/figures with the two commands above. The original A/B/G and dose-supplement outputs remain separate and unchanged.
2. Recomputing metrics requires the retained score banks. Re-forwarding additionally requires the exact weights, raw inputs and existing legal normalization. New numerical banks and hashes are recorded, but hashes do not grant access.
3. Repeating training requires the archived C880/parent chain, source_pool.pt, shared source plan and target plan/numeric identities. This round executes the new61 training endpoints and checks, not the complete historical parent-chain cold start.

Private artifacts live under results/source_discrimination/c880/: models/TASK/MODE/final.pt, models/shared_S/final.pt, scores/TASK/scores.npz, diagnostics and saved before1/before1001 optimizer states. Raw arrays, weights and private host configuration are not committed. They remain author-held under the original data/access conditions.

## Cost accounting

The pre-launch measured-step prediction is1.3714 A40 process-hours for61 training endpoints, with an additional .4 process-hours provision for scoring and diagnostics. Predictions are not measured final costs.

Stage receipts and complete four-worker process lifetimes are separate accounting views and must not be summed, because stage times are nested inside those workers. The lifetime view includes setup, waiting, training, inference, diagnostic and runtime overhead while each GPU worker exists. Endpoint detection is polled at1-second resolution. Additional counterfactual and engineering checks are separately disclosed. CPU collection wall time includes waiting for sealed banks and is not asserted to be pure CPU compute time.

All real targets and the three archived simulated draws have development exposure. This is a fixed single-seed development comparison, not a new blind validation or evidence of target false-positive control.

Measured completion: the four entire queue lifetimes sum to 1.396110 A40 process-hours. Nested training/scoring/diagnostic stage receipts sum to 1.382351 hours and are NOT added again. Preparation, initial-check receipt-gap, counterfactual and verification timings add about 51.081 seconds, giving a recorded reference of 1.410299 process-hours. The initial-check duration is inferred from consecutive plan/check receipt timestamps; standalone interpreter startup/transfer/CPU figure work is not all separately metered. This is process-time accounting, not a measurement of GPU utilization or power. [Worker lifetimes](c880/worker_cost.csv) · [Nested stages](c880/stage_cost.csv) · [Additional timing provenance](c880/additional_cost.json)

[Final verification](c880/verification.json) checks all61 new weight identities,30 banks, fixed coefficients and source plans; the archived180 U receipt identities remain unchanged. One archived A first-batch loss is exactly reproduced under the common source replay. Post-update receiver isolation is checked on predeclared representative endpoints. AP/ROC independent errors stay below1e-10; VUS keeps the earlier pinned verification level.

Two clean temporary-directory builds reproduce all95 current table/figure files byte-for-byte, including36 C880 outputs. The59 earlier source/dose outputs remain unchanged. [Rebuild receipt](c880/rebuild_check.json) · [Frozen launch definitions and final source code](c880/code_identity.json) · [Actual72-point input bounds and panels](c880/axis_manifest.csv)

The saved-state retained-loss and preclip norms are additionally checked against the actual formal step1/1001 trace before interpreting the shadow updates. This checks that the snapshots and raw inputs correspond to the recorded training states; it does not create another endpoint.
