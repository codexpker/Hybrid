# Draft for the next manuscript

This separate draft leaves the V2.1 manuscript unchanged. [Public comparison](BENCHMARK.md) · [Training access and release times](external.csv) · [Matched effects](chain.csv)

## Motivation and scope

A sensor may follow its own recent trajectory closely while responding too early or too late to a change elsewhere in the system. A detector based only on that sensor can miss the discrepancy. Observations from other channels can supply the missing context, yet a reconstruction model can also use them to reproduce the anomaly. We ask how to incorporate lagged context into masked reconstruction and whether the resulting gains in conditional prediction improve anomaly ranking.

## Method

For each receiver, we retain a complementary pair of masks over twelve 16-sample patches. A shared linear predictor uses visible samples at past offsets 1, 2, 4, 8, 16 and 32, together with their availability indicators. The channel-wise MMA encoder can use all visible patches within the 192-sample window. Only the linear term is strictly backward looking. Subtracting this term leaves a residual that can still contain predictable within-channel structure.

At the window endpoint, the second stream has access to all observations that have arrived on other channels. We exclude the receiver from that stream. Common visible support in the first 160 samples supplies the statistics that bias the receiver's attention over sender and lag candidates. We align segments on the original time axis before projecting their values in four groups. The selected model uses time coordinates. The fractional-coordinate model remains a matched representation comparison under the earlier common-mask protocol.

For receiver features $e$, read increment $r$, past term $p$ and reconstruction head $H$, we compute

$$
v=e+r,\qquad
\hat x=p+H\!\left(v\sqrt{\frac{\lVert e\rVert^2+10^{-4}}{\lVert v\rVert^2+10^{-4}}}\right).
$$

The scaling controls the magnitude entering the shared head. The same-weight bypass $p+H(e)$ measures what the read changes within the trained network. We train a separate channel-only model to estimate the detection benefit of adding the entire read path.

### Source learning and the auxiliary-input contrast

The common parent has already learned from normal TEP and HAI records and undergone source continuation with Gaussian edit ranking. We then open the peer stream and train only 8,345 read parameters. The encoder, past predictor, patch projection and reconstruction head remain fixed. Differentiation through the fixed output operators allows the joint loss to train the read. The ordinary source loss $N_d$ includes joint and past prediction errors and the native patch loss with coefficient 0.005. For normal windows $X$ and their paired Gaussian perturbations $E$, the matched continuation minimizes

$$
L=\tfrac12\sum_{d\in\{\mathrm{TEP},\mathrm{HAI}\}}
\left[N_d+\lambda_s\,\mathrm{MSE}_{\mathrm{last}\ 16}
  (\hat X_{h}(X+\delta E),X)\right].
$$

The two settings use $\delta=1$ for denoising and $\delta=0$ for clean reconstruction. The same input supplies every predictive operation, including the peer cache. Each receiver's last patch is hidden from its own stream. Every receiver contributes to the loss, irrespective of which channel the original edit selected. The seed-specific coefficient was fixed by the previous source calibration and shared by the two settings. This contrast estimates the effect of the perturbed input at that operating point.

At inference, five fixed mask pairs predict the observed window without injection. For each view and receiver, we add the absolute endpoint error and the cosine distance between the observed and reconstructed final patches in the frozen embedding. We average those sums over receivers and views. A relation affects the score through the joint prediction. The score has no separately fitted relation term.

## Experiments

### What information improves ranking?

Adding the full read path to the independently trained channel-only model increased mean AP by 5.74 percentage points on PSM, 1.59 on SMD and 1.62 on SKAB, with the same sign across the three training repetitions. The gain on SWaT was smaller and varied in sign. These comparisons identify the contribution of the entire path. They do not isolate nonzero lags or individual attention features.

Opening peer access without updating the weights increased balanced timing AUC from 0.551 to 0.607, while public AP fell by 1.72 points on PSM and 2.77 points on SKAB. Under the same denoising supervision, restricting updates to the read improved AP over full-network continuation in all three repetitions on PSM, SWaT and SMD. The mean gains were 1.21, 0.13 and 0.70 points, respectively. On SKAB, the restricted update lost 1.40 points relative to full continuation. The ability to use other channels and the effect of learning from those channels therefore require separate comparisons.


### Does training on a perturbed context help?

Both versions retained the same clean supervision. On held-out perturbed windows, denoising reduced the mean squared error on the selected channel from 7.370 to 1.928 on TEP and from 3.511 to 2.026 on HAI. The mean error on other receivers increased by about 0.0008 on each source. The largest effect was recovery of the edited trajectory. Robustness to interference from edited peers received little support from this contrast.

For balanced timing changes, system AUC was 0.6193 after clean continuation and 0.6231 after denoising. The difference was positive in all three training repetitions, although the last repetition accounted for most of the gain. Holding the sender waveform fixed gave gains of 0.0045 and 0.0031 in the two directions. Holding the receiver waveform fixed yielded a small reversal in one direction. Local AUC on the known receiver reached 0.8500, well above the system result. The detector has to identify deviations without knowing which sensor was altered. Both models produced a system AUC near 0.502 for the eight-sample shift of ±0.35 innovation standard deviations.

On PSM, denoising increased public AP from 0.49155 to 0.49498 and empirical recall at a 5% false-positive rate from 0.2334 to 0.2399. At the threshold calibrated on the sources, the false-positive rate rose from 0.2692 to 0.2720 and recall fell from 0.5240 to 0.5220. On SWaT, AP increased in all three runs, while VUS-PR and VUS-ROC decreased in every run. The point-ranking gains cannot support a general claim about range detection or alarm quality.

On SMD, the median machine gained 0.00092 AP with denoising. Eighteen of the 28 machines improved on average, yet losses on a few machines outweighed these gains. Macro AP fell from 0.49396 to 0.49109 as ROC-AUC rose from 0.87105 to 0.87423. In the transfer evaluation on SKAB, AP declined from 0.63056 to 0.62685. Both scores were below the original common-mask detector at 0.65839. Much of this gap was already present when we opened access to peers at fixed weights.

We retain the denoising configuration for the combined detection and response task. It improved AP consistently on PSM and SWaT and had a small advantage on the timing task. Clean continuation remained competitive. Our evidence supports the read architecture and the choice of which parameters to update more broadly than it supports perturbing the auxiliary input.

### Comparison with external detectors

We evaluated public test records separately from the intervals reserved for target adaptation studies. For PSM, SWaT and SMD, training used no target fault labels. The frozen source detector used target normal statistics for input scaling. SMD results give each machine equal weight and then average across three training repetitions. SKAB results first average eligible segments within each file and then give all 33 eligible files equal weight. These domains have been examined during development.

On the common public endpoints, the proposed detector obtained AP of 0.495, 0.719 and 0.491 on PSM, SWaT and SMD, respectively. Frozen TimeRadar obtained 0.494, 0.734 and 0.445. The proposed detector had higher VUS-PR and VUS-ROC on all three datasets, although TimeRadar achieved higher pointwise ROC-AUC on PSM and SWaT. LEFT achieved higher AP on PSM and SMD under target-normal training with blockwise score availability. In the SKAB transfer panel, source-trained MMA reached 0.675 AP. Training access, release time and optimization budgets differ across these methods. The paired comparisons within our model family provide the evidence for individual design choices.

### Learning from mixed target records

We compared further source-only continuation with an equally long update that added masked reconstruction on unlabeled target observations. Both trajectories started from the same source detector and retained the same source exposures. On the isolated evaluation intervals, mixed-target updates failed to improve mean AP over the source-only continuation. Replacing contaminated training windows with labeled normal windows recovered 0.00241 AP on PSM and 0.00081 on SMD relative to the mixed update. The reference still fell below both the source-only continuation and its initialization. It used additional labels and changed the energy distribution and repetition of training windows. The contrast cannot isolate the causal effect of contamination.

## Integration notes for the next revision

1. **Method figure.** Draw the masked receiver stream and the open sender stream separately. Exclude each receiver from its own peer pool. Show residualization, time-aligned candidates, attention, amplitude control and the shared head. Use a training-only inset for clean versus perturbed inputs and a single deployment arrow. Place fractional coordinates in the representation ablation.
2. **Public comparison.** Replace the main table with the released [comparison matrix](BENCHMARK.md) and its [permissions](external.csv). Use separate blocks for endpoint and retrospective scores. Identify the earlier raw reader explicitly. Keep the shorter CATCH axis and the SKAB transfer panel separate.
3. **Transfer table.** Separate frozen evaluation slices from target updates. Use the [matched DN-Read target study](../dn_read_adapt/README.md) and [label-assisted reference](../dn_read_normal_reference/README.md). Keep prior few-event results under their original architecture. They do not establish few-event transfer for the new source endpoint.
4. **Ablation table and figure.** Report independent channel-only training, zero-step access, parameter policy and auxiliary input as four different contrasts. Plot the three paired AP changes per domain alongside event/block intervals. Separate the known-receiver and system readouts in the timing panel. Show the original weak edit even where the difference is negligible.
5. **Claims.** Retain conditional reconstruction and selective read updates. Limit denoising to the supported tasks. Omit claims of a new normalization principle, general interference rejection, physical delay identification, reliable weak-shift detection, fractional-coordinate superiority and broad unsupervised adaptation gains.