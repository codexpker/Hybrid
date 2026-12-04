# Running the fixed learning experiment

The author environment reuses the established PyTorch/CUDA and torch-frft setup and existing legitimate role bindings. NVML reporting showed a driver/library mismatch in this session. CUDA tensor operations, backward kernels and the graph/eager witness ran on actual A40 devices. No environment rebuild or GPU-budget expansion was required.

With the repository src on PYTHONPATH, run from the research root containing the protected and peer-state assets.

~~~sh
python -m hybrid_tsad.native_fraction.source_discrimination
python -m hybrid_tsad.native_fraction.source_discrimination prepare
python -m hybrid_tsad.native_fraction.source_discrimination fit A
python -m hybrid_tsad.native_fraction.source_discrimination fit B
python -m hybrid_tsad.native_fraction.source_discrimination fit G
python -m hybrid_tsad.native_fraction.source_discrimination graph
python -m hybrid_tsad.native_fraction.source_discrimination initial-targets
python -m hybrid_tsad.native_fraction.source_discrimination source-diagnostics
python -m hybrid_tsad.native_fraction.source_discrimination phase-diagnostics
python -m hybrid_tsad.native_fraction.source_discrimination zero-check
python -m hybrid_tsad.native_fraction.source_discrimination replay-witness
python -m hybrid_tsad.native_fraction.source_discrimination queue 0
python -m hybrid_tsad.native_fraction.source_discrimination mechanism 0
python -m hybrid_tsad.native_fraction.source_discrimination collect
python scripts/build_source_discrimination.py
~~~

Run worker IDs 1–3 alongside 0 on distinct available devices. The four queue workers partition the task/source-arm list. Mechanism workers use the corresponding partition and wait for frozen score receipts. Source normal and pair raw windows are cached. Every trained-network feature is recomputed at every update and for final scoring. Cached raw edits were produced by the fixed initial teacher and remain fixed as the trained model changes.

The teacher uses disjoint complete historical response blocks within 216-point source windows. Those windows remain inside one normal record/role. Only the final 72 points are scored, so target history and original target axes do not change. Source and target graphs use the current live precision and its full logdet. Source SELECT chooses source endpoints, and all target endpoints are final step 2000. A replay witness from the final executable code reproduces all three selected-source normal risks and the first recorded U loss/gradient norm in four source-arm/domain cases exactly. The ten-step zero-auxiliary execution check has maximum score discrepancy 2.39e−7. These execution checks do not turn small detection differences into a stable scientific effect. [Replay witness](replay_witness.csv) · [Zero-auxiliary check](zero_auxiliary_check.json)

Three warmup updates initialize the captured AdamW computation. Model parameters and optimizer moments/step counters are reset before the 2000 planned updates. The model has no updating normalization statistics or random dropout in this path. Three eager/captured updates were compared before queue launch. The graph is an execution optimization of the actual live-network training, without cached frozen representations.

The optimizer includes 7,484 parameters across the actual inherited networks and peer-level vector. Gradient witnesses record both named tensors and aggregate functional groups. Defined-zero response norms repair NaN gradients present in the previous inference-only path. The per-dimension joint NLL and all initial buffers remain as the parent defines them. Source initial states are compared tensor-by-tensor and recorded with both protected and peer checkpoint identities.

AP and ROC-AUC are independently recomputed for the new numerical banks. VUS uses the inherited fixed implementation. The single development seed yields no sample training-seed SD. All 28 machines contribute equally to SMD macro results. Existing external baselines retain their own training/preprocessing rights, time availability and repeat count. Their source banks and weights remain separate.

Metrics-to-table rebuilding is the lightest reproducibility level. Weight-based scoring and training additionally require the lawful inputs, archive weights and plans held by the author. A complete cold start of the historical parent chain is not claimed. Raw source and target arrays, source edit banks and network checkpoints are retained locally and are not published with this report. All three simulated banks are archived draws with prior development exposure. The legacy label fresh is not a claim that this round used a previously unseen simulator sample.

Measured receipt stages sum to about 4.4594 A40 process-hours, including source fits, source teacher preparation, full U learning and final scoring. This is a subtotal. Source/target initialization, diagnostic re-forwards, graph witnesses and CPU metric/figure time are not completely separately timed. Worker lifetime is recorded as an overlapping resource view and must not be added to these nested job times. [Measured stage costs](cost.csv)

Normal batches and optimizer counts match. Of the nominal source pair draws, B has 7,407 history-qualified pairs and G has 7,680 ordinary-edit pairs. The raw base sampling stream is common, but effective extra source presentations differ because relation supervision abstains when unsupported. This limits an interpretation of extremely small source-arm differences as a pure task-semantics effect. U retention uses the same qualified source bases across the relation/generic controls, with 16,000 proxy pairs per target endpoint. Neither contrast is described as strict compute matching. [Actual presentations](presentations.csv)

The generic amplitude control has no relation-preservation or equal-energy certification. Its audit fields for those properties are NA. This corrects the audit's original placeholder zeros, without changing the cached edits, source pool checksum or trained models. Normal source observations anchor the distribution; neither proxy class is certified as a true target anomaly or universal normal operation.

A clean temporary directory reconstruction was run twice using only the required CSV inputs and the two build scripts. All 40 output files were byte-identical. The archived prior manuscript is byte-identical to the pre-round active draft. New source/target checkpoint and score-bank hashes and their plan linkage were checked against retained author artifacts. These checks establish reconstruction and artifact identity, not a new cold-start experiment. [Clean reconstruction receipt](rebuild_check.json) · [Artifact identity receipt](artifact_check.json) · [Executable code identity](code_identity.json)
