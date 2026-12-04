# Reproduction and evidence access

## From sealed public metrics to tables

Run from the repository root with Python, NumPy, pandas, matplotlib, Jinja2 and tabulate.

~~~sh
python scripts/build_structured_innovation.py
python scripts/plot_structure_chain.py
~~~

The four public measures are AP, ROC-AUC, VUS-PR and VUS-ROC. Each SMD machine contributes one metric per seed and role. Each published mean and sample SD is computed over the three resulting seed means. Counts of wins and median differences use paired device results after averaging seeds. External single-seed results retain their archived uncertainty and coverage. The public panel and isolated QUERY are distinct. The eighteen ineligible F devices retain [their original status](../receiver_response_gap/support_eligibility.csv). The F comparison includes their ten eligible peers only.

## From weights and inputs

The author environment retains the protected parents, trained peer states, source-selected corrections, target final parameter vectors, split identities, public and mixed windows, source replay and raw numerical banks. Rights to SWaT and the other inputs and access to these private artifacts are required. Run in the research root with the repository src on PYTHONPATH and the existing PyTorch/CUDA, torch-frft, NumPy, pandas and pinned external metric environment. Historical training contracts and dataset access are described in the [parent reproduction record](../protected_peer_state/REPRODUCTION.md).

~~~sh
export PYTHONPATH="$REPO/src"
bash "$REPO/scripts/run_structured_innovation.sh" chain
bash "$REPO/scripts/run_structured_innovation.sh" source
bash "$REPO/scripts/run_structured_innovation.sh" checks
bash "$REPO/scripts/run_structured_innovation.sh" target
bash "$REPO/scripts/run_structured_innovation.sh" analysis
~~~

The sources form balanced 16+16 normal batches. For each seed, the frozen source-selected peer model is reused in all four coordinate/propagation arms. The source phase fits 20 coordinates (four historical covariates for each of five adjustments). Time and Fourier controls fix the order; their four order coefficients are inactive. Uniform initial zero adjustments for mean and metric leave the analytic edge replacement active. The parent-edge control disables this replacement; it keeps the same normal training, test, available covariates and fitted precision deformation. The physical-parent precision and upstream fractional feature encoder are common. These are coordinate controls for the new innovation precision, not end-to-end time-domain reconstructions of earlier parents.

The cutoff compares \(-24\log[(s^2_{\rm held}+10^{-5})/(s_c^2+10^{-5})]\) with \(\log24+2\log[3(C-1)]\), with receiver variance above \(10^{-5}\). FIT slopes use covariance divided by sender variance plus \(10^{-5}\), clipped to [−4,4]. The physical scale for an accepted innovation is \((24s^2_{\rm held}/22+10^{-4})^{1/2}\). Validation uses 24 points with centered receiver and sender, independently from slope estimation. The diagnosis separately examines the missing intercept. A 64-point input supplies one fit/validation pair of short regressions; it does not supply a second held-out 64→8 window.

The fixed local alternative's Gaussian displacement has one normal standard deviation in its chosen direction. The score averages \(\sigma(\log p_{\rm alt}-\log p_{\rm normal})\); the structural innovation contribution ranges between zero and one. The exact odds use local mode priors and logsumexp, and include determinant penalties. The joint NLL for training uses one shared block mode and includes the determinant of the entire precision. It is not obtained by adding marginal mixture NLLs. On normal SELECT, [direct dense checks](direct_density.csv) independently verify the implemented odds and joint NLL as well as gradient flow through the learned order. [Isolation checks](checks.csv) test the history dependence of selected lag, metric and receiver predictor.

For each target, ordinary U starts at the chosen Z and uses 2,000 steps of 16 mixed FIT and 8+8 normal-source windows. Its objective is target-plus-replay NLL and the archived quadratic anchor on the parameter displacement. This is the only U rule in the revision. F, normal support and random-parent F use the original 240-step plans. All begin from the relevant source or random state and share source replay. Only event F adds paired softplus ranking on the deployed directional score, expressed in MAD units of normal replay scores from its starting model. The source feature bank uses RNG 88013; the source-draw and optimization schedules are inherited. N uses legal target-normal FIT, trained separately by ordinary replay. Random Z/F skip project network and correction training, but retain normal statistics, preprocessing and exact planned exposures. Completed models are frozen for scoring. A rank hook in the historical learner defaults to the previous readout for every historical caller.

The analytic oracle estimates the prescribed generating graph on strict history before any role indices are inspected. 680001 and 848021 identify previously used generator samples; the 1204064 stream and platform seed 1240192 were reserved for a further draw after the complete candidate and its controls were specified. Lag, noise, intensity, sample count and release time are unchanged. This is a repeat from the same simulator. The [conditional diagnostic](conditional_transfer.csv) and [structural innovation diagnostic](mechanism_summary.csv) evaluate different local objects; the full system always includes all channels. No diagnostic inspects hidden event labels during learning.

All new target banks are independently checked for AP and ROC-AUC against the sealed labels. VUS uses the inherited fixed implementation. [Asset identity](assets.csv) and [source curves](curves.csv) identify the actual correction weights, frozen parent, six-permission endpoints and input/plan checksums; target hashes use little-endian FP32 parameter bytes. Costs count shared fit/feature/scoring jobs once. A clean rebuild in an empty directory from the listed CSV inputs reproduced 22 paper outputs byte for byte, including the Markdown and LaTeX tables and the figure. This check covers the metric-to-figure layer only. Regeneration from author-held weights and plans requires the local assets above. A cold restart of the historical parent training chain was not performed.

### Recorded process cost

The twelve source fit receipts total 195.27 A40 process-seconds. The target jobs total 2,391.30 A40 process-seconds, including 697.50 seconds of preparation within those same jobs. Together the two recorded stages account for 0.7185 A40 process-hours. The elapsed times count a bundled job once even if it produced several endpoint vectors. Diagnostic re-forwards, CPU evaluation and independent bank checks are additional work and have no complete per-stage timing. These figures are a measured subtotal. [Fit receipts](curves.csv) · [Target job receipts](identities.csv)
