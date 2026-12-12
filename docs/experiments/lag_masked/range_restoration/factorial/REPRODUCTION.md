# Reproducing the paired coordinate and lag study

The full detector remains the range-restored read. This supplement adds one comparator. No target training, new model selection criterion or test-dependent tuning is involved.

## Source and public comparison

The source weights, data roots and evaluation dependencies follow the [normalization study](../normalization/README.md) and the [source confirmation](../confirmation/RESULTS.md). Run from the experiment root with the repository src directory on PYTHONPATH and the original private assets available. Keep the original source-selected models in place.

```sh
python -m hybrid_tsad.lag_masked.range_norm verify --sync-time
for gpu in 0 1 2 3
do
  CUDA_VISIBLE_DEVICES=$gpu python -m hybrid_tsad.lag_masked.range_norm worker --sync-time --index "$gpu" &
done
wait
python -m hybrid_tsad.lag_masked.range_norm collect --sync-time
python -m hybrid_tsad.lag_masked.range_factor_receipts
```

The run writes to `results/lag_masked_range_factor_v1`. The existing seed-specific warm states, initial read tensors, empty optimizer states and source plan fingerprints are compared with the full detector. The functional test activates the read on disposable copies and compares its output to the lag-zero model with order zero. The executable retains the same learned projections and original lag indexing. The zero-lag restriction masks delayed candidates before softmax. As in the original fixed-time control, the order predictor is present but overridden. Thus the stored tensor shapes are unchanged even though not all parameters affect the learned function.

Each continuation has 4,000 updates, with 16 windows per source and equal domain weights. It uses the existing deterministic evaluation-mode forward with gradients for normal reconstruction and the native patch loss. Selection minimizes mean normal source validation loss every 200 steps, including step zero, with the earliest minimum retained. Public scores use the unchanged five mask pairs at the trailing endpoint. No query panel is added. See `identity.csv`, `curves.csv`, `scoring.csv` and `entity.csv`. The last file includes a separate AP and ROC-AUC recomputation error.

## Frozen transfer

Use the [fixed protocol](SKAB_PROTOCOL.md) and the exact revision in that file. The source-defined public normalization for the three development domains is not transferred to SKAB. Only the specified normal prefix supplies location and scale. In a fresh private run directory with the existing selected checkpoints available, use the following commands. The predict stage protects the banks against accidental overwrite. Evaluation alone can be repeated from the nine banks. The protocol digest uses LF newlines.

```sh
git clone https://github.com/waico/SKAB.git skab-release
git -C skab-release checkout --detach b2c0d46c2971dcbfe71e26087b6d231998bb91c2
protocol=docs/experiments/lag_masked/range_restoration/factorial/SKAB_PROTOCOL.md
python -m hybrid_tsad.lag_masked.range_skab audit skab-release/data "$protocol"
python -m hybrid_tsad.lag_masked.range_skab predict skab-release/data "$protocol"
python -m hybrid_tsad.lag_masked.range_skab evaluate skab-release/data "$protocol"
```

The separate archive of candidate repositories included an upstream TFT-GCN launcher naming SKAB with a third-party dataset path. A launcher and its metadata do not establish any run. Searches of project history, training records and available research assets found no evaluation or development use preceding this study. The external panel is now exposed. A later design cannot represent this release as unseen.

## Tables and paper

From the repository root, the committed CSVs suffice. To rebuild from private outputs instead, copy the four public CSVs above and the SKAB CSVs under `skab/` from the run directory to this directory first. The matching code rejects incomplete or differently cropped panels. Raw scores, private data and weight tensors remain outside Git.

```sh
python scripts/range_factorial.py
python scripts/range_c_main_tables.py tmp/tables --pdf
python scripts/build_range_c_review.py --output tmp/manuscript --pdf
```

The paired appendix uses the same seed, device, axis, label count and points within a contrast. The reported standard deviations have denominator two across three training repetitions. The SMD machine distribution is calculated separately after averaging a machine's three paired effects. The interaction is a difference of differences on each metric's own scale. It cannot be converted into a percentage contribution to AP.
