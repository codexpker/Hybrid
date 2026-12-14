# Reproduction and asset index

The parent is 4bdae5e83137b309f7ff8bfe00fa677dc9c22d17. Use the full project source tree and the existing authorized input hierarchy. The public repository contains code and aggregate results, not restricted data or model binaries. The private job root is `results/lag_masked_swap_v1`. The previous root `results/lag_masked_innovation_v1` supplies D-Z, the original Base checkpoints, the synthetic initialization and archived banks.

### Inference

The [weight index](weights.json) maps all training digests to exported models. The separate private Inference.zip includes the vendor provenance, model code and ten inference state dictionaries. Use a trusted archive, verify MANIFEST.sha256, and install NumPy, PyTorch, torch-frft and the vendor dependencies. Original channel order and standardization must already have been applied. No dataset import, fitting or target annotation is needed.

```bash
export PYTHONPATH=src
python -m hybrid_tsad.lag_masked.correspondence_predict infer models/RelationU.pt windows.npy scores.npy cpu
```

Input shape is [N,192,C]. Outputs are [N,3] in the order official, own pure, joint pure. Use only the first column for deployment. Each score is released at its window end. The official score averages the five pair-specific endpoint scores. The pure diagnostics take the absolute value after averaging predictions across pairs, then average channels. They use the same head with or without the peer residual and its norm adjustment. No thresholds are required for ranking.

### Rebuilding the study with private assets

Use a new output directory hierarchy for an independent replication. The commands below are dependency ordered. Each syn job must be a separate process so the preset confirmation bank is appended only once. The original run overlapped independent steps on four A40 GPUs. A few remaining disjoint BaseS machine and file jobs were also assigned to idle devices. An early scheduling helper bound the wrong imported iterator, and duplicate work was stopped before it could write a bank. One failed guard check and an initial CUDA graph capture attempt before preloading masks produced no results. The serial commands here avoid those scheduling issues. The optional correspondence_queue module automates post-training scheduling. Its lane 3 expects BaseS scoring to have been launched separately. Do not launch both serial and parallel scoring for a tag.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
m=hybrid_tsad.lag_masked.correspondence
r=results/lag_masked_swap_v1
f=results/lag_masked_innovation_v1
python -m ${m}_data
python -m ${m}_audit
python -m ${m}_train calibrate real
python -m ${m}_train calibrate syn
for t in RelationS GenericS RelationU GenericU SynBase SynRelation; do
  python -m ${m}_train "$t"
done
python -m ${m}_evaluate hold Z BaseS BaseU RelationS GenericS RelationU GenericU SynZ SynBase SynRelation
for t in SynBase SynRelation; do python -m ${m}_evaluate syn "$t"; done
python -m ${m}_evaluate summarize
python -m ${m}_paired
for t in BaseS RelationU GenericU; do python -m ${m}_predict "$t" 0 1; done
for t in RelationS GenericS; do python -m ${m}_predict "$t" 0 0; done
python -m ${m}_evaluate real
for t in Z BaseS BaseU SynZ; do mkdir -p "$r/$t"; done
cp "$f/real/D/source/selected.pt" "$r/Z/final.pt"
cp "$f/real/D/S/final.pt" "$r/BaseS/final.pt"
cp "$f/real/D/U_PSM/final.pt" "$r/BaseU/final.pt"
cp "$f/syn/D/2025/selected.pt" "$r/SynZ/final.pt"
python -m ${m}_report "$r"
python -m ${m}_export "$r"
```

The input data, target plans and the original real and synthetic model identities are documented in the [parent study](../README.md). Normal schedule SHA256 begins 645f5ed8 and the real initial checkpoint begins 5a9e3774. The code checks archived initial tensors, empty optimizer, source plan, parent and checkpoint digests, then reproduces both first-step native losses and clipped-gradient input norms. The standard engine handles mask sampling with original dropout RNG consumption. The auxiliary path draws no masks from that stream. It uses only the final patch for decoding, with all 12 patches available to the masked encoder. The startup check compares accelerated and full system values and gradients. During bank production, reference batches include first, last and periodic full forwards. The shared PSM interval of the added Base-S public bank is compared against the old QUERY bank, which remains authoritative for Base-S QUERY.

- [Fixed scales, weights, step checks and edit magnitudes](calibration.json), [pair support](pair_audit.csv), [model receipts](training.csv), [training traces](curves.csv).
- [Bank identifiers and timings](banks.csv), [throughput](inference.csv), [holdout evaluation](holdout_cost.csv), [prior banks](../banks.csv). The local private archive includes the original checkpoints and optimizer states when saved, proxy index arrays, validation scores, score banks and packaged inference models. Training elapsed times overlap. Do not sum them to infer wall time.
- [Full source validation](heldout.csv). The four-window gap is the average of the two proxy scores minus the average of the two unmodified scores. A and B direction columns compare each exchanged window to the corresponding originals across records. Pooled AP/AUC use all windows. The additional AUC excludes comparisons with either original from the same pair. Source validation windows can overlap within a record. Normal risks use the original measurements and five masks.
- [Per-unit metrics](metrics.csv), [events](events.csv.gz), [PSM paired ranks](psm_events.csv). Public SMD is a macro average of all 28 machines. SKAB uses all 37 scored segments, with 34 two-class segments averaged within 33 files before averaging files. Public and QUERY are separate. AP and ROC-AUC are independently checked. At 5% FPR the reported TPR is an interpolated ROC comparison. The additional operating rates use the historical source-only HAI calibration plan, the upper order statistic at ceil(.95×511) among 510 normal scores per path. These calibration endpoints do not overlap original selection footprints. The new descriptive HAI proxy panel can reuse portions of the same held-out normal record. Calibration is never based on target labels. Event rank is the mean midrank percentile against all normal points of the same entity and panel.
- Synthetic condition labels and true sender identities are used only in diagnostics. The original weak and balanced protocols, noise levels, controls and A2 normal fitting roles are unchanged. [All replication checks and boundaries of own/joint](../read_gain/REPRODUCTION.md).

[Reading effects](peer_effect.csv) use joint minus own on common absolute residuals. For [rank decomposition](rank_parts.csv), let R(i,j) denote the event percentile using evidence from path i against all QUERY normal scores from path j. Replacing own normal scores with joint normal scores changes the percentile by the average of R(i,joint) − R(i,own) across the two event paths. The other term averages the change in event path over both normal paths. Their sum is exactly the change in percentile. Weighting by event length recovers the ROC-AUC difference. These are distribution shifts on a common score scale, with no decomposition of AP. The three example events were fixed by the [previous study](../read_gain/detection.md).


The standalone package was extracted into an empty directory. All file digests were verified. On two synthetic float32 windows with eight channels from NumPy default_rng(123), the first output agreed exactly with the native five-mask score for all ten models on CPU. Full and last-patch inference agreed within 2.39 × 10⁻⁷ across the three output columns. The original checkpoints and selected evaluation roles remain distinct. Only trusted project checkpoints should be used to rebuild this private archive.
