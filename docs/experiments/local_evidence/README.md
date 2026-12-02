# Source-trained local evidence on history-conditioned TimeRadar

The parent is the shared TEP FaultFree and HAI 21.03 normal-source checkpoint selected in [the history-edge experiment](../unified_lag_history_edges/README.md). The source grant excludes all three target datasets. The official TimeRadar, project history encoder, order offset, complex interaction, decoder and historical filter are frozen. The calibration and detector fit use authorized normal source records. All targets use the same source head. The study uses one development seed; all three public benchmarks have prior development exposure.

## Local measurements

Histories contain 256 samples on short TEP runs and 512 elsewhere. The current window contains 100 samples. At lags 1, 4 and 8, the filter and the four strictly past reference blocks are exactly those used by the parent. A correlation measures the final 16 samples of a block against its lagged partner. For receiver \(c\), driver \(d\) and lag \(\ell\), let \(M,D\) be the historical mean and population standard deviation across blocks. Select the largest \(\lceil .1C(C-1)\rceil\) off-diagonal values of \(q=|M|-D\) separately at each lag. Self coordinates include every channel. Current correlations enter only after cross-edge selection.

The signed innovation is \(d_\ell=(K_{\rm now}-M)/\sqrt{D^2+\epsilon_\ell^2}\). Each floor is the median of historical deviations over all ordered pairs (including the diagonal) and the first 64 planned source FIT presentations, bounded below by .001. Each channel also supplies a level and a spread token. Level is the terminal filtered mean minus the historical mean divided by the historical standard deviation. Spread is the log ratio of the two standard deviations. For both, the history pools the four 16-sample reference slices; variances use population normalization and a \(10^{-4}\) stabilizer.

A 13-coordinate token includes three type and three lag indicators, \(M,D,\operatorname{asinh}(d_\ell),\operatorname{asinh}(|d_\ell|),q,\operatorname{asinh}(\mathrm{level})\), and log spread. Inapplicable coordinates are zero. The seven numerical attributes are clipped to \([-12,12]\). The shared encoder is linear \(13\to16\), GELU, linear \(16\to8\), tanh. Cross-edge embeddings are multiplied by \(q\) clipped to \([0,1]\). Each receiver averages incoming embeddings at each lag, with zero for an empty neighborhood. Its vector is the equally weighted mean of the self-lag average, incoming cross-lag average and level token. For receiver vectors \(h_c\), pool each coordinate as \(p=\frac12\log(\sum_c e^{2h_c}/C)\). Direction and lag remain available through local supervision and receiver-wise pooling.

The sole deployed score is \(S=\log(1+V/a_V)+k\tanh(w^\top p+b)\). \(V\) is the parent endpoint sample variance across ten copies, averaged over channels. The positive \(a_V\) is the parent's source calibration. The bound \(k\) is the median source base score on the 64 calibration presentations. The head contains 369 trainable parameters including its final affine map, initialized at zero. This gives exactly zero initial correction and a strictly increasing transformation of \(V\). The raw public and QUERY windows start and end within their authorized role. The score is available at the endpoint.

## Supervision and source selection

Each of the 240 steps keeps the frozen 32-window plan. The two fixed paired windows per step give 240 TEP and 240 HAI presentations in total. The four lag views use the existing tapered, within-window \(\pm4\) time shift. In the two relative views, complementary halves of the variables receive opposing directions. Only historically selected cross edges with opposite endpoint edits receive local supervision. Their common-view comparator matches the receiver's edit direction. Weak views apply a signed .10 pulse to one channel or the energy-matched common pulse to all channels over the final 24 samples. The local weak task compares the edited level token against both clean and common controls. Simulated labels describe these edits.

For a score gap \(g\) use \(\operatorname{softplus}(1-g)\). At both the local and deployment levels average the two edit tasks equally. The local readout uses the shared affine map on the local embedding, with its bias reliability-gated for cross edges. On clean inputs penalize the mean square final correction. The three terms have unit coefficients. Gradients update only the common head. AdamW uses a learning rate of .001, 24-step linear warmup and weight decay .01. SOURCE SELECT uses the same three risks on a separate fixed record panel at step 0 and every 40 updates. The earliest minimum selects the one shared endpoint. Selection includes proxy supervision and normal-function preservation. [Source curve](source_select.json) · [Calibration and identities](source.json)

## Target use

Z deploys the selected head. U and F independently start from Z. Let \(\mu,\sigma\) be the coordinatewise source median and population standard deviation of the eight pooled features, with a .01 scale floor. The target adjustment uses \(a=.5\tanh(u),g=.5\tanh(v)\) and \(p'=\mu+(p-\mu-\sigma a)e^{-g}\). U trains the 16 coordinates \(u,v\). F and its normal-only control also train the final nine affine parameters. The backbone and local encoder remain fixed.

For standardized \(t=(p-\mu)/\sigma\), the location term is SmoothL1 between \(t\) and \(a\). The spread term fits \(g\) to \(\log(1+|t-\operatorname{sg}(a)|)-r\), where \(r\) is the source calibration median of \(\log(1+|t|)\). Both terms use mean reduction and beta 1. U applies them to 16 unlabeled mixed target and 16 source replay windows per update and anchors source corrections to their Z values by MSE. The robust influence acts on the pooled feature fit. Persistent abnormalities can still move its center. F uses the original normal support plan, source replay, the same fitting terms, MSE anchors on both source and normal support, and a support-weighted softplus margin on final positive-minus-normal scores. Its normal-only control omits the ranking term. The no-project F control inherits official TimeRadar, initial project paths and initial head, with normal-source calibration and replay retained. It drops both project representation training and source head training. All target arms use fresh AdamW at .003, zero weight decay, 10% warmup, final endpoint, 2,000 U or 240 F updates. The current run supplies no calibrated operating point.

## Matched comparisons and measurement

Public tests use the archived external intersection for each task. Isolated QUERY is evaluated separately. SMD uses equal machine weight; public and U include 28, F includes the ten fixed eligible machines. Their Z/U references are recalculated on those same ten. Historical U/F for other parents retain their identities. No target label enters learning or endpoint selection.

Public method permissions follow the archived banks. Matched native TimeRadar shares the TEP and HAI normal-source plans and uses the target normal scaler. Official TimeRadar uses official weights and that scaler. LEFT learns on target normal FIT/SELECT with full normal-prefix statistics. CATCH learns on target normal FIT/SELECT with FIT-only statistics. Both issue retrospective W192 scores at the window end. Official DADA uses W100 retrospective scores and full normal-training statistics. Official TimeRCD uses the actual end of its W5000 windows and FIT-only statistics. PCA learns and standardizes on normal FIT. The level baseline uses only the target-normal scaler. Public points are aligned within each target.

The same-weight V row removes the entire bounded correction. The no-cross row suppresses only its incoming cross-edge embeddings at pooling and retains the original divisor. Same-weight order removal on PSM and SWaT zeroes only the history correction to the native fractional order. The learned history attention, data-dependent native order and local evidence remain active. These are inference interventions on fitted weights. The independent simulation uses 16 fresh record IDs per cell for widths 25/31 and known delays 1/4/8. Positive-vs-clean and positive-vs-energy-matched comparisons answer different questions. A tapered common shift can change observed relationships. Only the evaluator uses the known generating pairs. [Record plan](probe_plan.json) · [Controlled results](probe_summary.csv)

## Compute allocation

The registered total is 24 A40 process-hours, with 10.209519 already used. The first production shard measured 6,967 independent windows in 108.890 seconds. At that rate the 691,312 SMD public windows, 160,766 official-start support/query windows and 536,378 order-intervention windows imply approximately 6.03 GPU process-hours of variance extraction. The four-worker queue has a separate 12.8-hour ceiling inside the remaining allocation, reserving time for earlier stages. Source calibration, head fitting, target streaming, cached adaptation, engineering checks and startup are accounted for separately from archived work. [Measured costs](cost.json)

## Reproduction and asset access

The author workspace supplies the official weights, named arrays, fitted project checkpoint and older score banks. Their identities and acquisition conditions follow the [parent reproduction entry](../unified_lag/REPRODUCTION.md). Released CSVs suffice to rebuild the summary tables with Python's standard library:

~~~sh
python scripts/summarize_local_evidence.py docs/experiments/local_evidence
~~~

In the author environment overlay the local_evidence package modules on the pinned parent runtime and run from the research root. Source fitting, source references and target sealing precede evaluation. The fixed simulation ID file is emitted before source fitting. Existing published receipts should be preserved in an independent output root when replicating.

~~~sh
# Run from an independent copy of the authorized workspace with these output paths free.
p=results/local_evidence_v1
mkdir -p "$p/logs"
python -m hybrid_tsad.local_evidence_source . > "$p/logs/source.log" 2>&1
python -m hybrid_tsad.local_evidence_check . > "$p/logs/check.log" 2>&1
python -m hybrid_tsad.local_evidence_probe . > "$p/logs/probe.log" 2>&1
for state in full initial
do
  python -m hybrid_tsad.local_evidence_target . reference "$state" > "$p/logs/reference_$state.log" 2>&1
  for task in PSM SWAT
  do
    python -m hybrid_tsad.local_evidence_target . "$task" "$state" > "$p/logs/target_${task}_$state.log" 2>&1
  done
done
for task in PSM SWAT
do
  python -m hybrid_tsad.local_evidence_metrics . "$task"
done
python -m hybrid_tsad.local_evidence_variance . machine-1-1 full 0 4 --pilot > "$p/logs/pilot.log" 2>&1
python -m hybrid_tsad.local_evidence_variance . machine-1-1 full 0 4 > "$p/logs/v_first.log" 2>&1
python -m hybrid_tsad.local_evidence_queue &
queue_pid=$!
python -m hybrid_tsad.local_evidence_cpu
wait "$queue_pid"
python -m hybrid_tsad.local_evidence_export .
~~~
The queue launches SMD variance extraction, target learning and the dual order intervention. The CPU watcher evaluates SMD after eligible states have sealed. Fresh inference saves endpoint scores and footprints, while relation matrices are discarded batchwise. The measured batch implementation keeps orders and masks separate per input and checks against the direct single-window forward. Author-local scores and weights require access to those assets; hashes alone do not provide access.
