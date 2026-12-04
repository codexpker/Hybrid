# Reproducing the fixed innovation-correlation development

## Required environment and entry points

Use the existing lawful author research root with repository src on PYTHONPATH. Environment is reused: PyTorch2.12.0/CUDA13.0, torch-frft0.8.1, NumPy2.4.6, pandas2.3.3, SciPy1.15.3, four A40s. NVML's existing library mismatch persists; CUDA forward/backward and kernel timing are actual device execution. No environment rebuild or new foundation model is needed.

~~~sh
python -m hybrid_tsad.native_fraction.source_discrimination correlation-check
python -m hybrid_tsad.native_fraction.source_discrimination correlation-plan
# Independent frozen feature caches can run concurrently:
CUDA_VISIBLE_DEVICES=0 python -m hybrid_tsad.native_fraction.source_discrimination correlation-cache 0
CUDA_VISIBLE_DEVICES=1 python -m hybrid_tsad.native_fraction.source_discrimination correlation-cache 1
CUDA_VISIBLE_DEVICES=2 python -m hybrid_tsad.native_fraction.source_discrimination correlation-target PSM
CUDA_VISIBLE_DEVICES=3 python -m hybrid_tsad.native_fraction.source_discrimination correlation-target SWAT
python -m hybrid_tsad.native_fraction.source_discrimination correlation-moments
python -m hybrid_tsad.native_fraction.source_discrimination correlation-train source
# Once source training is complete, launch workers0..3 concurrently on separate GPUs:
CUDA_VISIBLE_DEVICES=0 python -m hybrid_tsad.native_fraction.source_discrimination correlation-queue 0
CUDA_VISIBLE_DEVICES=1 python -m hybrid_tsad.native_fraction.source_discrimination correlation-queue 1
CUDA_VISIBLE_DEVICES=2 python -m hybrid_tsad.native_fraction.source_discrimination correlation-queue 2
CUDA_VISIBLE_DEVICES=3 python -m hybrid_tsad.native_fraction.source_discrimination correlation-queue 3
# After completion:
python -m hybrid_tsad.native_fraction.source_discrimination correlation-check
python -m hybrid_tsad.native_fraction.source_discrimination correlation-verify
python -m hybrid_tsad.native_fraction.source_discrimination correlation-collect
~~~

The model-only module is innovation_correlation.py. Existing source_discrimination orchestration is extended; R/G/C880 commands and assets remain unchanged. Its c880_target utility is reused ONLY as the original legal target-plan loader; it does not load or retrain C880.

Worker0/1 train PSM/SWaT U, score mechanisms and fixed public/QUERY panels. Worker2 trains the shared S and runs source/S mechanisms; worker2/3 partition all28 SMD scores. Each score extraction computes the frozen parent once, then derives on/off/shuffle or U/S from the required common quantities. No SMD adaptation or F is invoked.

## Assets, data permissions and reuse

Parent components are the unchanged protected source checkpoint chain plus peer_2025 source selected state of4c907711. The protected identity is9e466f9795ffb00e113a9a98bbbf13c9de73ba0c00d0225d5cb1fbe9c6cf350c; the peer source checkpoint SHA is78d0853a46dc551a4715cf790836b07a8890355f334ea98a6232704d6953545d. Raw/canonical parent tensor hash across Z/U/S is in verification.json.

All parent parameters are frozen. No R/G fusion/head, teacher-qualified source bank, CPC task, source proxy loss or background model enters training. New mapping parameters alone number2,096.

Normal source FIT has20 TEP records and2 HAI records; SELECT has5 TEP and1 HAI records. Eligible72-point starts are8,580/694,660 in FIT and2,145/226,730 in SELECT. Actual training/replay schedules visit every256-start stratum and preserve each record/role boundary. Cached FIT windows are the union of scheduled training, shared replay and diagnostic starts, not an assertion that all overlapping windows were trained.

SELECT's fixed one-window-per-start-stratum panel is10 TEP and886 HAI windows. Selection averages the TWO SOURCE MEANS, not all windows pooled. This panel and the existing source/data roles have prior development exposure. It is not a new independent normal-risk guarantee. Normal diagnostic halves use separate nonoverlapping72-point tiles within each original record; within-role tiles are not asserted statistically independent.

Private assets live under results/innovation_correlation: source_0/1.pt (frozen history/innovation fields), plan_0/1.npz, targets/{task}/pack.pt and indices.npy, models/{source,U_PSM,U_SWAT,S}, scores/{task}. Signed white innovations are retained because scalar energy cannot reconstruct cross-variable products. Cache gradients and direct-forward gradients agree exactly. No requires_grad is artificially assigned to a compressed old bank.

Source selected step1920 and actual initial tiny-nonzero step0 remain separate from exact B=0. Models store only new mapping weights plus parent identity; loading requires the unchanged parent chain. U/S initial mapping tensors exactly equal selected Z, use fresh AdamW and finish step2000. Old U/F files are never renamed as these endpoints.

## Mathematical and input checks

check.json contains:
- B=0 source real-batch parent NLL discrepancy max1.52e−7;
- positive K, identity diagonal blocks and physical covariance block preservation, with dense errors at about1e−15;
- C=1 arbitrary nonzero B reducing to the parent;
- current receiver Y changes leave context, structural location, precision, sender/gain, priors and reference unchanged;
- direct/cached mapping gradient discrepancy0, a real update changing K by3.24e−4 and deployment score by3.87e−4;
- dense Gaussian-mixture versus efficient NLL discrepancy below2.60e−8 on checked small systems; the real score() path is additionally checked using the selected mapping.

The original protected reference b+offset remains invariant to a +4 past-only receiver shift within3.58e−7 on the source check. The inherited conditional peer-response prediction has a TEP difference0.00396 and precision difference1.14e−5 on that test; these are reported separately, not hidden as new-reference behavior. The new path loading changes at about1.57e−9 initially and at most6.56e−7 after learning/adaptation. The original full parent is not fed centered history.

verification.json/input_checks.csv cover actual selected/adapted states: all parent tensors equal; current Y parameter differences0; level-translation loading invariance; positive K; shuffle equals the exact block permutation. Both per-variable innovation marginals and the original strict propagation are retained. This is not a claim that observed Y marginals or new receiver-conditional distributions are unchanged.

## Score identity and numerical precision

All30 banks are sealed before label evaluation. entity.csv has184 metric rows; AP/ROC use an independent numerical cross-check and VUS uses the existing fixed implementation. Model/plan/input/panel identities are published in identities.csv.

parent_reuse.csv verifies every old source bank, task panel, input SHA and parent identity before comparing off scores. Full-axis reuse is not bit-exact: maximum abs discrepancy14.9617 occurs on machine-3-11 at an extreme score scale, while max |difference|/(1+|old score|) is1.17e−5. This reflects inherited float32/batch evaluation and new double mixture arithmetic, not a changed mathematical distribution. Domain metric differences are tiny (max AP6.22e−8,ROC1.01e−8,VUS-PR3.41e−7,VUS-ROC1.15e−7). Report both scales rather than claiming universal absolute equality.

The source mechanism banks retain original generators, seeds and noise/lag/weak-change strength. Both platform release times120 and191 are included. An initial late-platform pass was supplemented only for the missing original early release; its already-sealed late/delay/weak results and all model weights were retained. No target or training configuration changed. Existing draws labeled fresh remain exposed, not blind validation.

## Lightweight paper-table rebuilding

~~~sh
python scripts/build_source_discrimination.py --innovation-correlation
python scripts/plot_source_discrimination.py --innovation-correlation
~~~

Only this package's full-precision CSV/Markdown/LaTeX tables and figures are rebuilt. No old source model, public inference or target endpoint is rerun. Table1 retains absolute strong baselines and preprocessing/training rights. Table2 retains archived parent ordinary U, explicitly with767 versus2,096 update parameters and a different optimizer. Table3 distinguishes marginal-preserving correspondence controls and unchanged-difficulty mechanisms.

Raw arrays, dense covariance diagnostic matrices, weights, frozen feature caches and score banks are private, not committed. Published summaries and their hashes allow result rebuilding; training additionally requires lawful records, role bindings and the parent archive. A complete cold start of all historical ancestors is not claimed.

## Cost and scope

Per-stage training/cache/worker durations and peak torch allocations are retained in their receipts; cost.json avoids double-counting U/S/score work already inside workers. Source fitting took40.35 seconds; each U about48 seconds; S36.06 seconds. Caching the82,021 HAI FIT windows plusSELECT took32.63 seconds. These small mapping fits still recompute actual K, T and full logdet gradients. The timings are not based on an earlier LEFT estimator.

One source fit, two U and one shared S were completed; no new F,SMD U,additional seed,rank/cap/coordinate sweep or model promotion follows automatically. Normal likelihood gain and marginal-preservation checks are not claims of detection maturity.
