# Five matched TF parents

This module extends the frozen TF, AR-MS and Pool implementations at `f0e7bfc76e66a22d37a56fa75bb91fb590216546`. Only D is the prespecified complete candidate. All five parents enter every domain. Read plan.json for the locked experiment matrix.

| Parent | Reader | System detector |
| --- | --- | --- |
| Z0 | V6 back32 | B3-Z |
| A | R0 | H0 |
| B | R0 | H0 and its R0-conditioned local correction |
| C | R1 | H0 |
| D | R1 | H0 and its R1-conditioned local correction |

R0 and R1 start at the same Z0. R0 optimizes prediction. R1 adds the differentiable system discrimination loss. Each local correction starts at zero and learns on a separate frozen-feature stream. S and the two U runs each start from the identified Z parent. Only edge, lag and band parameters of the short-scale reader can move in these runs. Every auxiliary example uses its own past. The shifted values, unshifted values, shared visibility and gradient controls are implemented in relation.py.

## Reproduction on the authorized archive

Use a fresh study output namespace in a working copy with the immutable historical dependencies and their original relative paths. The default output is results/tf_five_1219_v9v10. The public repository excludes numeric windows, historical models, author metrics, external dataset files and private score banks. Training requires the archived sources, V3 assets, V6 checkpoints and heads, V7 plans, public inputs and frozen dependencies referenced by register.py. Evaluation also needs the original labels and VUS implementation. Set ATTR_DOC to the historic multiscale asset directory. Run from the archive root with this package on PYTHONPATH. Use the archived Linux PyTorch CUDA environment, four visible A40s, NumPy, pandas, SciPy, scikit-learn and g++.

~~~bash
set -eu
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mod=hybrid_tsad.tf_five
python -m "$mod.test_contract"
python -m "$mod.register"
python -c 'from hybrid_tsad.tf_five.register import run; run(True)'
python -c 'from hybrid_tsad.tf_five.model import preflight; assert preflight(2025)'
CUDA_VISIBLE_DEVICES=0 python -m "$mod.slots" S &
a=$!
CUDA_VISIBLE_DEVICES=1 python -m "$mod.slots" PSM-U &
b=$!
CUDA_VISIBLE_DEVICES=2 python -m "$mod.slots" SMD-U &
c=$!
wait "$a"
wait "$b"
wait "$c"
python -m "$mod.queue" v9
for k in 2025 2026 2027; do python -m "$mod.check" "$k"; done
python -m "$mod.seal"
python -m "$mod.pipeline"
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python -m "$mod.dominance" &
done
wait
python -m "$mod.release"
~~~

The experimental run overlapped dependency-ready diagnostics, training and verification. The ordered commands above yield the same task graph with less overlap. After an interruption, queue v9 or queue v10 validates completed jobs and restores the last 250-step checkpoint of incomplete jobs. The latter needs parents.json. Restart pipeline only after checking the cause and verifying that no active worker owns the stage. A score shard has a file lease and an atomic completion marker. An incompatible checkpoint, result or code digest requires isolation and recomputation of affected descendants. Do not delete locks to override failed checks.

## Independent detector

~~~bash
python -m hybrid_tsad.tf_five.inference D 2027 SMD-U input.npz logits.npy
~~~

Choose one parent, one integer seed and exactly one stage from Z, S, PSM-U and SMD-U. The input file contains x with shape [batch, channels, 192] on the original fixed preprocessing scale. Optional valid has the same shape. Non-finite coordinates remain missing. The output is one raw system logit per endpoint. Use the corresponding row in thresholds.csv for the strict source 95th-percentile rule. No state requires labels, fault location, direction or duration at inference.

## Evaluation contracts

* score.py reuses fixed inputs, history, selected pair, W, scale 32 and own predictions within each seed. Only Z pairs A/B and C/D share a trained reader forward. ledger.py checks every shard, public and QUERY boundary, parent pair and historical score fingerprint before writing sealed.json.
* real.py joins truth in a separate process. It computes metrics before averaging. SKAB averages eligible segments within a file before equally weighting files. AP contributions sum to macro AP. Block inference uses 1,024 endpoints per contiguous block and keeps tied scores together. SMD and SKAB resample whole units. Volume metrics follow the archived implementation. For range volumes the same sampled blocks are concatenated in a synchronized random order. This introduces artificial event boundaries in resampling only.
* controlled.py pairs generated backgrounds across directions, endpoints and seeds. Its AP uses the historical equal-prior convention. Averages are stratified by lag and noise. The receiver diagnostic removes the receiver from the H1 aggregation after scoring. It never enters system inference. Swap holds W fixed. Sync also changes W. Legacy leaves direct H1 response inputs unchanged.
* effects.py computes all signed contrasts on the same replica before forming percentile bounds. Means pair 2026 and 2027 without pooling scores. U-S estimates matched data replacement. U-Z estimates the change from the parent. The intervention trajectory term includes any parent-specific source gradient and eta effects.
* dominance.py replays the original 32,000 SMD slots with frozen weights per distinct reader at both endpoints. It records device-level gradient norms and signed projections without updates.
* release.py packages aggregate tables, checks, digests and compute records. Keep all private files in the original access-controlled archive.
