# Reproducing the receiver-conditioned predictive increment

## Rebuild tables and figures

Run `python scripts/build_increment_receiver.py` from the repository root with NumPy, pandas, matplotlib, Jinja2 and tabulate. The input [entity rows](entity.csv) come from the model evaluator. Earlier method rows retain their archived identities. The entry point verifies paired axes, endpoints and positive counts, three seeds, all update budgets and F eligibility before producing [Markdown](TABLES.md), [LaTeX](tables.tex), four-metric tables, [device differences](paired_entities.csv) and the [mechanism figure](mechanisms.png). The eligible Query panel uses the same ten devices for Z, U, F and their controls. The full public and mixed panels each contain 28. Raw AP differences use the unit interval. The [clean-directory rebuild](rebuild.json) lists required inputs and hashes of regenerated outputs.

## Recompute scores and metrics

Parent weights, caches, per-record traces, legal input arrays and score banks are held in the author workspace. Access to a hash or aggregate CSV does not give access to these arrays. [Bank manifest](banks.csv) · [Parent identities and trajectories](sources.json) · [Trace manifest](trace_manifest.json)

With the bound research root as working directory and the repository source on `PYTHONPATH`, run:

```bash
bash /path/to/checkout/scripts/run_increment_receiver.sh evaluate
python -c "from pathlib import Path; from hybrid_tsad.native_fraction.operating_report import main; main(False,Path('results/receiver_increment'),486)"
```

Existing compatible score and metric artifacts are reused. An empty results staging area supplied with the selected parents and original plans regenerates them. AP and ROC-AUC were independently checked against the evaluator outputs. VUS uses the established project implementation. The [direct checks](endpoint_checks.csv) evaluate the first, middle and last QUERY endpoints for each fitted-parent task, seed and mode, using the actual fitted 44-vector. No QUERY labels enter these checks.

## Train and diagnose with the original data roles

Follow the [receiver data and environment instructions](../receiver_conditional/REPRODUCTION.md). The source pool contains TEP FaultFree and HAI 21.03. Restore the original role arrays and plans, the prior three coherent receiver weights for attribution and the inherited receiver dependencies. Use the checkout's code with the author workspace as the current directory.

```bash
export HYBRID_SRC=/path/to/checkout/src
export PYTHONPATH="$HYBRID_SRC"
bash /path/to/checkout/scripts/increment_diagnostics.sh attribution
bash /path/to/checkout/scripts/run_increment_receiver.sh source
bash /path/to/checkout/scripts/run_increment_receiver.sh evaluate
bash /path/to/checkout/scripts/increment_diagnostics.sh source
bash /path/to/checkout/scripts/increment_diagnostics.sh target
```

Source training, target training, inference and diagnostics ran on the bound source arrays and archived target roles. An independent cold download and reconstruction of the provider data was outside this run. Fifteen source fits implement three matched seeds for five arms. Source inputs are shared in a seed. Fitting the final query/innovation model on the historical target tasks is a development comparison. See [mathematical contract and permissions](METHOD.md) for the source split, controls and update rights.

## Implementation and measurement boundaries

A preliminary version used the receiver's centered role when querying the common operating state. An input-isolation check caught that dependency. Four incomplete workers were stopped before any selected endpoint or target run, and their artifacts were isolated. The published version computes the operating-state query entirely from the other variables and uses the receiver query in the subsequent relation read. The hidden-value, receiver-shape exclusion, physical score and gradient checks were rerun on this version. [Numerical preflight](preflight.json) · [Selected-parent checks](checks.json)

Source and target receipt timers are summed by job. The reporting and mechanism timers overlap GPU work and checkpoint waits. Preliminary interrupted workers were not separately metered. The final 15 source fits took 2,803.84 summed process-seconds (0.779 A40 process-hours). Preparation and updating used 794.95 target-job seconds, with scoring, diagnostics and output accounting for a further 1,048.75 seconds. Source and target jobs together took 1.291 A40 process-hours. The separate probe timer includes 422.73 seconds of execution and waiting for parents. Selected complete source steps were 1,280, 1,920 and 1,680. The streaming CPU report completed all 486 per-bank evaluations but crashed in the pandas C CSV parser during final aggregation. Reading the sealed rows with the Python parser and explicit string identity columns completed the aggregate in 1.30 seconds. No scoring or training was repeated for this repair. The maximum independent AP/ROC difference was 3.33e−16. Over 522 fitted-parent checks the maximum normalized discrepancies were 1.93e−6 for recorded scores and 9.91e−6 for direct versus cached gradients. The isolated rebuild reproduced 24 outputs byte for byte.

The original delay, platform and eight-point weak-change banks were scored intact. All variables enter system pooling. Generator labels are joined only on the diagnostic side. [Cost and metric checks](cost.json) · [Controlled-bank timing](probe_cost.json) · [Per-record controlled scores](probe_records.csv.gz)
