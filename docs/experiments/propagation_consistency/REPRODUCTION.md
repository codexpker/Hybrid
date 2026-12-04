# Reproduction and asset access

Run from the author research root, with the package src on PYTHONPATH and the existing CUDA/PyTorch, torch-frft, NumPy, pandas and fixed VUS implementation.

~~~sh
# Four independent attribution workers, no training
python -m hybrid_tsad.native_fraction.propagation_consistency 0
# Repeat worker IDs 1,2,3 on available devices
# Three normal-source fits and unchanged mechanism banks
python -m hybrid_tsad.native_fraction.propagation_consistency source 2025
# Repeat the fixed seeds2026,2027
# Four workers for the single selected candidate's public and QUERY Z
python -m hybrid_tsad.native_fraction.propagation_consistency candidate 0
# Repeat worker IDs1,2,3
python -m hybrid_tsad.native_fraction.propagation_consistency reduce
python -m hybrid_tsad.native_fraction.structured_fit --check-imports
python scripts/build_propagation_consistency.py
python scripts/plot_propagation_consistency.py
~~~

The indexed workers slice a deterministic lexicographic task/seed list and skip only banks with complete receipts. Training never reads target labels. Target labels enter metric reduction after model and score sealing. A clean directory rebuilt all28 table/figure artifacts twice with byte-identical outputs. This verifies the CSV-to-paper layer. [Rebuild receipt](rebuild_check.json)

The script reconstructs all actual masks and the original labels for independent AP/ROC-AUC checks. The public panels were already warm enough for144 points, so no task loses an endpoint to the additional footprint in this run. No new U/F is launched automatically by the source or candidate command. Author-local inputs/roles, protected weights and peer-state vectors are inherited from the archived protected_peer_state chain. SWaT access conditions apply. Published hashes identify these local artifacts and do not provide external download access.

The submitted structured_fit entry point imported OUT from a module that did not export it. The actual previous job copy imported OUT into structured_innovation from structure_chain. The new entry point imports OUT directly from its defining module. A clean Python process imported structured_fit and structured_run successfully on the author host before any new fit. This is a path-symbol repair. The archived score banks and weights remain unchanged.

The candidate source fits use the full144-point footprint within normal records. Public and QUERY axes are independent. Each is cropped at the first legal144-point endpoint where required. Reference scores are computed or sliced at those same endpoints. This additional footprint is a method permission change. It cannot inherit the shorter method's full-axis metric without recropping.

The archived attribution streaming initially stopped at the external common public tail, which precedes the isolated QUERY tail on some SMD machines. An explicit tail completion computes only the missing original QUERY points and updates their score checksum. No points are filled or assigned synthetic scores. The final receipts retain the original public and QUERY limits.

Batching groups four real historical predictor inputs in a single independent batch. An eight-window check against the direct sequential path measured a maximum packed-feature difference of 5.92e−5 and deployed-score difference of 5.96e−8. The source checkpoints remain those actually trained. Paper plots show three-seed means, with SMD averaged inside seed and mechanism lag/noise strata averaged inside seed. Their uncertainty is in the accompanying tables, including the complete lag/noise breakdown. An unfinished redundant inference pass was stopped after this check and restarted on the equivalent batched path. Its process time is separately recorded, with all completed receipts and source weights preserved.

AP and ROC-AUC are independently recomputed on new banks. VUS uses the inherited fixed implementation. CSV-to-table reconstruction is a separate level of reproduction from rerunning weights, and neither proves the complete historical cold-start training chain was independently repeated. The measured process-time subtotal is about2.333 A40 hours, including131.26 seconds of source fits,2103.02 seconds of frozen attribution,4936.6 seconds of candidate scoring and1228 seconds of interrupted redundant inference. Supplemental normal/source checks, tail completion and CPU reduction have incomplete separate timing. This is a measured subtotal, not a claim of complete wall-clock accounting. [Stage costs](cost.csv) · [Source identities](source_manifest.csv) · [Scoring identities](identities.csv)

Dense FP64 evaluation of the integrated density agrees within8.21e−8 NLL units with the implementation. Its finite-difference residual Jacobian has upper-triangular error0 and diagonal error1.29e−5, supporting the unit-determinant positive-lag operation. Hidden truth checks cover each source role and source seed. On328 null receiver cases, the parent and consistent-increment local scores agree within1.79e−7. These numerical checks do not establish anomaly performance. [Density and Jacobian](density_check.json) · [Fallback](fallback_check.json) · [Isolation](checks.csv)
