# Reproducing the matched structural comparison

Use the repository root, the original authorized data hierarchy and environments in the [objective study](../correspondence/repeat/REPRODUCTION.md). The historical source and synthetic experiments are described in the [joint model notes](../README.md). Preserve their result directories. The only new private root is `results/lag_masked_generic_structure_v1`. Use a fresh root on reproduction. Never run a second training process against the same destination.

## Inputs and source identity

- [Protocol](PROTOCOL.md), [model paths, SHA256 and selection steps](models.csv), [all normal curves and continuation logs](curves.json), [one-time calibration](fits.json), [forward and gradient probes](check.json). The probe uses a copy of the trained D backbone for isolation only. The independent Own training starts from the common parent.
- [Public score manifests](banks.csv), [synthetic score manifests](mechanism_banks.json), [export hashes](weights.json). Real data reuse all FrFT checkpoints and the first Time source checkpoint. Synthetic data reuse Time and FrFT source checkpoints plus SynBase and SynRelation controls. The raw scores, private inputs and weights remain outside Git.
- Real training uses AdamW with weight decay 0.0001, clipping at 1, learning rates 0.001 then 0.0001 and deterministic eval-mode forward with gradients. Select on normal source data only. The original extension has 16 windows per source per update. Continuation uses eight per source and two auxiliary pairs per source. Native microbatches have four windows. The synthetic experiment uses 48 windows per initial update, then 12 per continuation.
- Source selection uses the same fixed per-domain normal masks. The ordinary training stream depends on seed and update, with separate per-source seeds. The Gaussian draws and proxy indices depend only on the original bank and row. Identical pair digests bind all three models. The normal optimizer and mask history remain independent of auxiliary forward calls.
- Matching tests use the archived runner's source schedule digests and initial tensors. The source parent in synthetic experiments has a trained read module. Only its shared encoder and head enter Own. The new linear history weights start at zero. Synthetic continuation uses the original 768-point records and paired masks, including the generator's documented periodic prefix.

## Run

The packaged example uses four CUDA devices, a single CPU thread per GPU process and exclusive score shard claims. The two synthetic lanes share devices with real training. Source training and Generic continuation for each arm execute sequentially. The CPU collector seals each endpoint before computing labeled metrics. If interrupted, check the specific unfinished shard and its log before releasing its claim. Existing score files are reused. No process uses an evaluation metric to tune a checkpoint.

```bash
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
m=hybrid_tsad.lag_masked.generic
z=results/lag_masked_generic_structure_v1
d=docs/experiments/lag_masked/range_restoration/innovation_read/generic_structure
mkdir -p "$z"
CUDA_VISIBLE_DEVICES=0 python -u -m ${m}_structure check
for lane in 0 1 2 3 4 5; do
  bash "$d/queue.sh" "$lane" > "$z/train$lane.log" 2>&1 &
done
for lane in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$lane python -u -m ${m}_public "$lane" > "$z/score$lane.log" 2>&1 &
done
python -u -m ${m}_public collect > "$z/scorecollect.log" 2>&1 &
CUDA_VISIBLE_DEVICES=2 python -u -m ${m}_mechanism run > "$z/mech.log" 2>&1 &
wait
python -m ${m}_mechanism tables
CUDA_VISIBLE_DEVICES=3 python -m ${m}_archive audit export benchmark
cp "$z/check.json" "$z/tables/"
python -m ${m}_tables "$z/tables"
python -m ${m}_report
```

The public collector calls the existing metric implementation with the original test axes. SWaT is split into six contiguous shards and evaluated only after concatenation. Hardware throughput is measured separately on the same GPU, in float32, with CUDA graphs and fixed standardized-shape inputs. Batch sizes 1 and 96 use the four observed channel counts. Five eager warmups and ten replay warmups precede five synchronized blocks of twenty five-mask scores per model. Median block time per batch excludes I/O, preprocessing, graph capture and metric computation. The measurement includes all ten model views. Wall times from streamed jobs include validation and can overlap with other processes.

## Independent scoring

Unpack the private Inference.zip into an empty directory. Set PYTHONPATH to the extracted src directory. Supply a finite standardized float32 array [N,192,C] with the original column order. PyTorch, torch-frft and NumPy are required. No label, generator metadata or dataset path enters the inference call.

```bash
export PYTHONPATH=src
python -m hybrid_tsad.lag_masked.correspondence_predict infer models/real/2025/Time-G.pt windows.npy scores.npy cpu
```

The first column is the formal score at the window end. The other columns are residual-only diagnostics. Never mix them into the formal ranking. Files are organized by real or syn, training seed, architecture and stage. The private synthetic A2 parameters are separate and are consumed by the research code, not by the formal inference command.

## Verification record

On the same real probe and five mask pairs, the largest relative parameter-gradient error between full and accelerated auxiliary objectives was below 0.000010. The past predictor received nonzero gradients in all three modes. In check.json, own_isolation marks the mode where peer invariance was required. We perturbed all other channels while retaining channel zero and its mask. Own returned exactly identical predictions in both implementations.

We unpacked the inference archive into an isolated directory, checked all SHA256 entries and loaded the 24 exported states with strict parameter matching. On three 192 by 8 float32 windows drawn from NumPy default_rng(982), the first column of the CPU inference result agreed exactly with the complete model score. Across all three returned columns the largest CPU fast-path discrepancy was below 0.00000036. Negating the other channels also left each exported Own model's channel-zero prediction unchanged across the five masks.

The new public streaming jobs produced 72 shards per model. Two reused first-seed Z banks store SWaT as one file instead of six. The reconstructed panels contain 64 public evaluation segments per checkpoint in both layouts. Scores for calibration, training and evaluation are kept separate. The event percentiles compare each event to the same detector's normal scores, with labels used only in analysis.

## Tables

[Public segment scores](segments.csv) → [device and file means](units.csv) → [seed values](absolute.csv) → [main table](main.csv). Paired results include [individual units](unit_effects.csv), [unit dispersion](unit_effect_summary.csv), [seed effects](effects.csv), [paired summary](paired.csv), [SMD across seeds](smd.csv), [concentration](concentration.csv) and [event percentiles](event_ranks.csv.gz). [Historical context](reference.csv) uses the same public panels and different training conditions.

[Controlled cells](synthetic.csv), [macro results](synthetic_main.csv), [noise and direction](synthetic_noise.csv), [paired cells](synthetic_paired.csv), [effects and background intervals](synthetic_effects.csv), [visible-driver response](response.csv), [normal source risks](normal.csv), [inference measurements](performance.csv), [streaming time](bank_cost.csv). Timing FPR and TPR describe exceedances on matched and broken propagation respectively. A2 is an auxiliary diagnostic. Oracle uses additional generator information.
