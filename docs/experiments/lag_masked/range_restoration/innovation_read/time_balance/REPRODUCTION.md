# Reproducing the matched target update study

Use the authorized environment of [Time-G adaptation](../time_adapt/REPRODUCTION.md), including its original source paths, source-side calibration, score banks, U0 checkpoints with Adam state and standalone inference archive. Use the repository root. No target labels are loaded by the training command. The raw windows, per-window predictions, checkpoints, optimizer states and private inference archive remain outside the repository.

## Dependencies and execution

The job manifest is JOBS in time_balance.py. Each seed has six jobs, with SMD then PSM within each of U3, U1 and U2. Numbering starts at zero. The path below must be fresh for a new run. Do not replace the completed result root. The code expects the same four CUDA devices and float32 PyTorch implementation as the baseline.

```bash
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
m=hybrid_tsad.lag_masked.time_balance
z=results/lag_masked_time_balance_v1
mkdir -p "$z"
for i in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$i python -m "$m" fit "$((2025+i))" &
done
wait
for i in 0 1 2 3; do
  (
    export CUDA_VISIBLE_DEVICES=$i
    python -um "${m}_queue" train
    python -um "${m}_queue" probe
    python -um "${m}_score"
  ) > "$z/worker$i.log" 2>&1 &
done
wait
python -m "${m}_collect" archive results
python -m "${m}_tables" "$z/tables"
python -m "${m}_report"
```

The queue claims each job exclusively. After the worker finishes its training allocation it can process already sealed jobs. The last worker covers outstanding dependencies. A score bank is claimed by task and checkpoint, with a JSON receipt after the arrays are saved. Training workers verify a final checkpoint digest. Check failed job logs and ownership before recovering stale claims. A fresh attempt must preserve earlier files. The collector verifies all inputs and outputs. The published HTML uses the accompanying interpretation in findings.txt for this exact matrix. Check the text against the new numbers if repeating the run.

## Matched computations

The target plan is identical to the previous domain-level experiment. See [its plan identities](../time_adapt/inputs.json). For SMD each target slot is the only sample of its machine at that step. For PSM the 16 samples share one domain. Target mask generation, including the original between-microbatch RNG skips, is reproduced before any per-window differentiation. Each source stream resets to its own step-specific seed. The original training code computes each patch cross entropy separately per window and output variable, with classes on the predicted patch axis. The unreduced version preserves that axis, temperature and all gradients. The normal calibration checks the unreduced objective and its gradient against the native computation. At the initial training step, verify the matching unweighted values against the existing trainer. For U2 also check the original full gradient before increasing the source coefficient. A CUDA graph captures fixed-shape tensor operations only. Masks and samples remain external inputs. Source updates use the original rotating single-view Generic objective and unchanged relative weight. S and U0 are never trained here.

For gradients, replay the next target microbatches of states 0, 100, 1000 and 1995, with their own exact plans. Use the shared Z with empty Adam state at zero. Each channel derivative includes its full dependence on model parameters. The raw column is its unscaled norm. The pre column includes the channel factor, both averages and the window cap, and post additionally includes total gradient clipping. Projection is the signed inner product with the complete gradient divided by its squared norm. The projections of all channel contributions sum to the target projection. Window norms are taken after vector addition of the channels. The gradient share is a ratio of norms and does not measure the fraction of the Adam update. For the Adam comparison, copy the same optimizer state twice, with and without the target term and with the identical scaled source gradient, including weight decay and global clipping. These temporary steps are discarded.

The energy panel holds each arm at its own step 1000 parameters. For each machine rank its actual training exposures by mean squared standardized input over the 192-point footprint and all channels. Take the nearest-rank P50, P95 and maximum, using stable sort, restoring their original slot and mask. This is a frozen diagnostic with no optimizer update. It complements the four observed step panels. The full exposure energy summary is [archived separately](../time_adapt/input_energy.csv).

## Reading the artifacts

The independent archive Balance.zip contains 30 compact models, the source tree needed for inference, weights.json and MANIFEST.sha256. Extract into an empty directory, verify hashes and follow the included README. The original column order, standardization and window boundary rules apply. Column zero is always the official score.

```bash
export PYTHONPATH=src
python -m hybrid_tsad.lag_masked.correspondence_predict infer models/2025/PSM-U1.pt windows.npy scores.npy cpu
```

Time-G checkpoints use the internal architecture identifier innovation_C. No balance or source coefficient is needed at inference. The normal SELECT panel follows the source entry point, including the normal history term for total loss. Native loss excludes the history term. Generic discrimination uses 256 held-out pairs per source with full five-mask scores. A separate historical HAI normal calibration panel sets the deployment-style threshold. Use a strict exceedance of order statistic 486 out of 510. No label-based ROC threshold is deployed. QUERY metrics use the full original stream indices and original VUS implementation. Events are contiguous intervals [start,end) with zero-based test-stream offsets. SMD macro statistics weight machines equally within each seed. All intervals, equipment and domains have historical development exposure.

## Diagnostic implementation note

The first four post-training probes passed gradient views directly to clipping on disposable Adam copies. In-place clipping thus changed the buffers used to report pre-clip magnitudes. The probes now clone these inputs and assert that both the full gradient and its decomposition remain unchanged. The four obsolete probe outputs were preserved outside the paper repository and replayed from existing states. Every probe receipt used here has snapshot_version 2. No training or score was replaced. The 24 reconstructed first-step total norms agree with original trajectory logs within relative error 7.5e−7. Sampled clips in clipping.csv refer to 21 recorded updates per trajectory. The finer derivative decomposition uses four matching states per trajectory.
