# Rebuilding and checking the precision/readout revision

The prerequisites and access restrictions are those of the [native model workspace](../native_fraction/REPRODUCTION.md). The new source, normal-target weights, adapted coefficients, index bindings and score-bank identities are in [models.csv](models.csv) and [banks.csv](banks.csv). Private observations, weights and full banks remain in the research workspace. Repository tables, normal diagnostics, controlled-record measurements and the figure are shareable derived outputs.

From a checkout with pandas 2.2+, numpy, Jinja2, matplotlib and tabulate, run `python scripts/build_fraction_revision.py`. This reads the full-precision CSVs in this package and the compatible external table in the previous version. It generates both table formats and the four-panel figure. No detector inference is needed. Mean ± sample SD uses three training repeats and SMD device averaging within repeat. The single-seed oracle, stratified fitting checks and one-event fresh-network F control retain their original scope.

In the existing bound workspace set PYTHONPATH to this checkout's src and set CPU thread pools to one. The source/normal training module accepts `<domain> <variant>:<seed>:<init> ...`. Development used seed 2025 followed by the same matrix for 2026/2027. For example, the following commands describe the final matrix:

```bash
set -eu
p=hybrid_tsad.native_fraction
for s in 2025 2026 2027; do
  python -m "$p.revision" source full:$s:fresh scale:$s:fresh mean:$s:fresh time:$s:fresh fourier:$s:fresh
  for d in PSM SWAT SMD; do
    python -m "$p.revision" "$d" full:$s:source full:$s:fresh
  done
done
for id in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$id python -m "$p.revision_eval" final &
done
wait
python -m "$p.revision_metrics"
python -m "$p.revision_diagnose" diag
python -m "$p.revision_diagnose" swat
python -m "$p.revision_fit_checks" synthetic
python -m "$p.revision_fit_checks" diagnostic
python -m "$p.revision_normal"
python -m "$p.revision_oracle"
python -m "$p.revision_publish"
```

The existing source/input roles, original native fraction reference banks and original trained weights must be present. The optional diagnostic-only pilot directory records the first normal-validation correction. The accepted revision is fully specified by current code. The original 2025 development banks are reused for the repeat matrix. Concurrent workers use per-bank locks and completion receipts. If a worker reaches a not-yet-written parent, resume it after the parent receipt exists. Two such scheduling waves were resumed. The source window-plan hashes match the archived original for every coordinate arm and seed. Every previously published adaptive Z metric was reproduced on both axes (180 entity/seed/panel rows). All new AP and ROC-AUC entries were independently checked. VUS reused the previously checked threshold and window implementation. [Metric identities and measured cost](cost.json)

The accepted run contains 15 source fits, 18 normal target fits, 90 mixed states, 36 event-supervised states, 36 normal-support states and 12 random-network F controls. There are 822 bank receipts and 2,694 metric rows, including raw/normal-reference controls. The 15+18 fits total 407.6 summed job-seconds. Bank production, including cached-feature adaptation, totals 807.7 seconds. The superseded normal pilot used 88.7 training seconds and 95.7 seconds in completed unused bank receipts. These times are sums of recorded job sections. They exclude initializations outside timers, partial work, CPU metric aggregation and separate synthetic/diagnostic jobs; no complete device-billing estimate was made. The tabulation uses the Python CSV parser to avoid a host C-parser crash on identities. The verifier did not perform a second cold retraining from newly acquired raw data.
