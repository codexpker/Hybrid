# Reproduction and asset access

## Tables

From the repository root, run `python scripts/build_native_fraction_tables.py` with Python and pandas. The script reads the published full-precision CSVs in this directory. [Every new entity row](entity.csv), [external methods](external_entity.csv), [eligible and complete cohorts](seed_macro.csv), [paired seed contrasts](paired.csv), [per-device contrasts](entity_pairs.csv) and [controlled records](probe_points.csv) are included. Sample standard deviations in [summary.csv](summary.csv) are across training seeds after within-seed entity averaging. Single-seed controls have undefined repeat SD.

## Frozen-bank evaluation

The experiment workspace contains `results/native_fraction_v1/`. Each saved bank has a receipt with its panel bounds, training-state coefficients or checkpoint identity, source parent, numeric input and exposure-plan digests. Public and isolated QUERY endpoints are consecutive, on their original absolute or record-relative axes. QUERY may extend beyond the external common public axis. Where nested, the earlier dual-domain bank can use a slice of its public Z array. [Bank and parameter manifest](bank_manifest.csv) · [Network weights](weights.csv)

Run `python -m hybrid_tsad.native_fraction.measure` in the bound workspace with the project source on PYTHONPATH. Accepted per-bank metric CSVs are cached. For a cold metric rebuild, use a separate workspace output tree containing only the sealed score banks, receipts, original labels and pinned author metric. AP/ROC are independently checked. VUS uses the archived 101 window lengths and 250 thresholds. Histogram accumulation agrees with the original implementation on tied/untied checks and one full real SMD panel. Other entity/bank results use the verified vectorized implementation. [Numerical check](metric_check.json) · [Full-entity verification](real_metric_check.json)

## Source and target fitting

The original run used PyTorch 2.12.0+cu130, torch-frft 0.8.1, numpy, scipy, pandas and scikit-learn. The imported `dfrft_module.py` SHA256 was `319b2b57b6d3b470bce6a72ba703476603f4437f2fa72c067b1d2e765aaa3860`. CPU thread pools were limited to one per worker. The research workspace root must contain the existing FIT/SELECT arrays, original scaler manifests, target mixed and event-support plans, labels and pinned evaluation implementation used by the imported project loaders. HAI and TEP training roles and numerical hashes are checked by the shared source loader. SWaT access is subject to its provider's distribution conditions. Raw observations, weights, adaptation plans and score arrays are kept on the research host; this Git checkout distributes code, public summaries and identities. It does not provide public access to every underlying data file.

An example shell invocation from that workspace (set PYTHONPATH to the checkout's absolute src directory) is:

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pkg=hybrid_tsad.native_fraction
python -m "$pkg.prepare"
for seed in 2025 2026 2027; do
  python -m "$pkg.train" source adaptive:$seed:fresh time:$seed:fresh fourier:$seed:fresh
done
python -m "$pkg.train" source fine:2025:fresh immediate:2025:fresh self:2025:fresh isotropic:2025:fresh
for d in PSM SWAT SMD; do
  for seed in 2025 2026 2027; do
    python -m "$pkg.train" "$d" adaptive:$seed:fresh adaptive:$seed:source
  done
done
for id in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$id python -m "$pkg.evaluate" &
done
wait
python -m "$pkg.measure"
python -m "$pkg.probe"
python -m "$pkg.checks"
python -m "$pkg.diagnostics"
for seed in 2025 2026 2027; do
  python -m "$pkg.order_check" "$seed"
done
python -m "$pkg.summarize"
```

Training jobs for different seeds/arms can run on different GPUs. Each evaluation worker claims one task by a file lock; a completed receipt seals the bank. All training/evaluation roles and endpoints in the published tables were executed. A second independent cold retraining from newly downloaded public data was outside this run. Reproduction of source rights and data versions starts with the [archived TEP/HAI fold](../timeradar_history_smd28/) and the [preceding public and mixed protocol](../normal_agreement_target/README.md).
