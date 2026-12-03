# Data, execution and reconstruction

Use the bound data root and environment from the [joint model](../joint_trajectory/REPRODUCTION.md) and the [response-constrained receiver](../receiver_response_gap/REPRODUCTION.md). Keep TEP FaultFree/HAI normal source arrays, separated SELECT, every target identity/plan, old joint initial and selected weights, old receiver selected and source-statistics-matched random weights. Private weights and scores are retained in author storage. Public results contain identities and statistical summaries. The matched noise fits used 67.9 summed job-seconds; the principal target jobs used 1,011.3, including 215.5 for preparation and updates. These overlapping job times are distinct from end-to-end elapsed time. These commands use the package from the checked-out revision on PYTHONPATH.

For the archived-weight interventions, run `python -m hybrid_tsad.native_fraction.trajectory_gap G 4` on each of four GPUs with shard G=0…3. Then run `python -m hybrid_tsad.native_fraction.trajectory_diagnose collect` and `python -m hybrid_tsad.native_fraction.trajectory_diagnose probes`. The former is a separate label-side evaluator and the latter uses predetermined normal and simulated panels. The supplied entity metrics retain AP, ROC-AUC and pinned VUS-PR/ROC. Normal/event distributions contain counts, means and the 5th, 50th and 95th percentiles. The three random SWaT Z scores suffice to identify substantial pre-adaptation ability. Historical F scores and remaining U/F banks are reused under their own identities.

For the repair, run the following under the same data root. The four-shard commands use one GPU per shard.

~~~bash
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g python -m hybrid_tsad.native_fraction.protected_fit $g 4 &
done
wait
python -m hybrid_tsad.native_fraction.protected_probe check
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g python -m hybrid_tsad.native_fraction.protected_eval $g 4 &
done
wait
python -m hybrid_tsad.native_fraction.protected_eval collect
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g python -m hybrid_tsad.native_fraction.protected_controls $g 4 &
done
wait
python -m hybrid_tsad.native_fraction.protected_controls collect
python -m hybrid_tsad.native_fraction.protected_controls probe
python -m hybrid_tsad.native_fraction.protected_probe probe
python -m hybrid_tsad.native_fraction.protected_response_check
python -m hybrid_tsad.native_fraction.protected_membership
~~~

The per-mode scale and prior fit reads fixed history features computed by the archived parent. Each source contributes sampled complete windows from every 256-start-index stratum, with the same fit draws and optimizer updates across protected and rolling arms. The initialization control keeps the same archived **trained** receiver but uses the noise model before the matched fit. This differs from random F, which also skips network pretraining. Same-weight no-peer sets both the peer forecast increment and its within-block response to zero and keeps mode probabilities, precisions, background construction and source fit fixed. The actual repaired shape comes from the receiver's physical-coordinate precision. This experiment makes no new independent FRFT efficacy comparison.

The dense test enumerates every one-receiver background component, independently evaluates ordinary multivariate Gaussians, and checks the same adaptive score gradients as direct structural residuals. Perturbations and selected receiver identities are used only for checking and never provided to the public model. The conditional covariance on the mechanism panel includes between-mode uncertainty. A faster precision-block conditional was cross-checked against explicit dense conditioning for the repaired history intervention. Mode priors, component means and uncertainty use only history before evaluating the current observation.

The public panel keeps endpoints available to the historical strong comparators. QUERY is a separate role-isolated panel. AP/ROC cross-checks apply to newly sealed banks; the multi-threshold VUS implementation is inherited. All three seeds share exposure and permissions across each matched contrast. SMD means always average machines first. The eighteen devices without support retain NA for F. [Eligibility](../receiver_response_gap/support_eligibility.csv)

Run `python scripts/build_trajectory_recovery.py` from a repository checkout with Python, NumPy, pandas, matplotlib, tabulate and Jinja2. Inputs are the published aggregate rows plus the two named prior result folders. This rebuilds the three CSV/Markdown/LaTeX panels and paired distributions. Source records, bank identities and compute accounting are in [sources](sources.json), [banks](banks.csv), [cost](cost.json), and [adaptation displacements](updates.csv). Timings describe the matched fit, target jobs and collector; separate read-only attribution, historical-state probes and extra scorer passes are outside those job-time totals.
