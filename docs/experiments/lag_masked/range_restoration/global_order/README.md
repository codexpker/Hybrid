# Learned order in the full masked detector

Across three matched runs the contextual order gives small mean AP increases over a learned scalar, with a reversal on every benchmark. SWaT ROC-AUC is the only metric with three increases in the same domain. We find input sensitivity but no consistent ranking advantage. No transfer or SKAB evaluation was added.

## Frozen public detection

[Prespecified scope](PROTOCOL.md) · [Absolute results and paired SD](summary.csv) · [Paired runs](run.csv) · [Device by run](device_run.csv) · [Device means](device.csv) · [Concentration](concentration.csv) · [Fixed event](EVENT.md)

Subtract each global metric within a task and run. Average SMD machines equally and then summarize runs. The original three benchmarks have prior development exposure. Comparisons use only the public axis.

| Dataset | Order | AP | ROC-AUC | VUS-PR | VUS-ROC |
|---|---|---|---|---|---|
| PSM | Global | 0.48316 ± 0.00262 | 0.65273 ± 0.00247 | 0.52521 ± 0.00545 | 0.69597 ± 0.00298 |
| PSM | Contextual | 0.48506 ± 0.00142 | 0.65270 ± 0.00329 | 0.52704 ± 0.00401 | 0.69572 ± 0.00257 |
| PSM | Contextual - Global | 0.00190 ± 0.00381 | -0.00004 ± 0.00368 | 0.00183 ± 0.00365 | -0.00025 ± 0.00385 |
| SWaT | Global | 0.71631 ± 0.00483 | 0.81609 ± 0.00558 | 0.48768 ± 0.02395 | 0.67272 ± 0.01766 |
| SWaT | Contextual | 0.71727 ± 0.00426 | 0.81763 ± 0.00607 | 0.49394 ± 0.00671 | 0.67697 ± 0.00781 |
| SWaT | Contextual - Global | 0.00097 ± 0.00222 | 0.00154 ± 0.00067 | 0.00626 ± 0.01885 | 0.00424 ± 0.00987 |
| SMD | Global | 0.47713 ± 0.00218 | 0.85849 ± 0.00317 | 0.51598 ± 0.00352 | 0.91004 ± 0.00195 |
| SMD | Contextual | 0.47737 ± 0.00271 | 0.86174 ± 0.00254 | 0.51771 ± 0.00356 | 0.91205 ± 0.00240 |
| SMD | Contextual - Global | 0.00023 ± 0.00487 | 0.00325 ± 0.00500 | 0.00174 ± 0.00665 | 0.00201 ± 0.00394 |

The AP changes on SMD have a median of +0.00197 with 19 gains and nine losses. The top three gains (44.49% of the positive sum) total +0.06900. The drop on machine-3-7 alone is −0.11199. The primary comparison retains all devices.

## Variation, intervention and matched training

- [Orders and optimizer moments](orders.csv) show movement from the initial scalar logit of zero. Selected orders are 0.52694, 0.53138 and 0.50247. Terminal orders are 0.52724, 0.53138 and 0.50310. [Matched parents](paired_source.csv), [validation curves](curves.csv), [training identities](identity.csv) and [bank receipts](banks.csv) link exact checkpoints to [metrics](entity.csv). The original contextual models selected step 4,000 in all three runs. Both arms use the same selection rule.
- One scalar replaces 2,113 MLP parameters, giving 178,421 instead of 180,533. All shared tensors match at initialization. The zero read projection delays order gradients. Independent test copies with active projections checked gradients, exact outputs at matched orders and hidden-input invariance. See [first](check_2025.json), [second](check_2026.json) and [third](check_2027.json) checks. Positive Adam second moments and changed orders in trained models verify actual learning.
- [Per-task measurements](contextual.csv), [positions](positions.csv), [windows](windows.csv) and [equal-task means](distribution.csv) cover 256 evenly spaced public windows per task and run. The fixed-weight intervention at 0.5 changes both order level and variability. It tests output sensitivity only. The trained scalar learns its own value. Parameter counts differ and three runs cannot establish equivalence.

## Reproduction

Use the original restricted inputs and matching parent trees. Results reside under results/lag_masked_global_order_v1. The supplement excludes raw signals and checkpoints. From the repository root, set PYTHONPATH to src. The four workers ran concurrently. The replay and context paths read the original models without writing to them.

```bash
python -m hybrid_tsad.lag_masked.range_norm verify --global-order
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i python -m hybrid_tsad.lag_masked.range_norm worker --global-order --index $i &
done
wait
python -m hybrid_tsad.lag_masked.range_order_analysis contextual
python -m hybrid_tsad.lag_masked.range_support_audit
python -m hybrid_tsad.lag_masked.range_norm collect --global-order
python -m hybrid_tsad.lag_masked.range_order_analysis summarize
```

The training and bank receipts carry the aggregate SHA-256 ab0b982ce600c80b748fa4da3d698a32f61d87b5a10078fff678e067bb96a934 captured at worker import. [File hashes](launch_files.csv) describe the 70-file deployment before adding analysis and replay utilities. These did not execute in the fitting or scoring workers. Unused historical report modules differ from a full checkout. Active model, training, data and scoring files agree. [Export checksums](measurements.txt) apply to this run with LF endings. Use `python scripts/range_order_review.py` to verify these measurements and rebuild paired tables without GPU access. The [scale audit](source_scale.csv) verifies the exact sample count used by the six event runs.

Four A40s ran the jobs. Training took 3,895.6 summed process seconds and scoring took 10,100.7 summed process seconds. Context measurement took 225.2 seconds. These overlapped with [event replay](EVENT.md), taking about 65 minutes wall time through collection. Scoring used five mask pairs, batch size 64 and a trailing window of 192 samples. Test outcomes played no role in checkpoint selection.
