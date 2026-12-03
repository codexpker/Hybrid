# What the previous joint detector lost

## Real ranking at fixed weights

For every original public and isolated endpoint we computed the two-mode log density with log-sum-exp, the normalized Student background, and both signs of the background term. The recomputed deployment scores were checked against the sealed vectors. Each row below averages matched source seeds and averages SMD machines within seed. AP is a property of each whole ranking. The AP columns are not an additive decomposition.

| Public AP | PSM | SWaT | SMD |
|---|---:|---:|---:|
| Normal NLL \(N\) | .3791 | .3321 | .2108 |
| Background NLL \(B\) | .4764 | .7454 | .4523 |
| Signed contribution \(-B\) | .2035 | .0704 | .0280 |
| Deployed \(N-B\) | .3482 | .0778 | .1773 |
| Protected self mean with previous covariance and prior, \(N\) | .4267 | .7153 | .1778 |
| Same substitution, \(N-B\) | .4262 | .7152 | .1705 |

SWaT exhibits two distinct losses. Its event-point median background NLL on QUERY is 3.8222, against 2.3238 on normal points. Its median normal-model NLL is −0.8765 on events and −1.4130 on normal points. Subtraction moves the median system score down to −4.6860 on events versus −3.7153 on normal points. These medians are summarized independently; the median of a difference need not equal the difference of medians. The normal-reference substitution restores much of the public ranking while preserving a proper joint density, even with the original background. On PSM it also helps. On SMD the isolated mean substitution hurts, and subtracting the raw background hurts with either mean. [Full four-metric interventions](attribution_metrics.csv) · [All normal and event distributions](attribution_distributions.csv)

## Random initialization on SWaT

The three random-network Z evaluations already have QUERY AP near 0.792. The previous source-trained Z has 0.0832, its normal-support continuation 0.0829 and its event F 0.0828. Random-network F obtains 0.7702, below its own initial Z. This establishes that initialization already supplied a strong ranking and that the observed random-F advantage does not require event learning to explain its origin. A separate random normal-support run would answer a more specific question about the event term inside the random arm; that contrast is unmeasured here. [Seed and stage comparisons](swat_stages.csv)

## Translating the receiver history

We translated one receiver's observed past by one preprocessing unit while holding its current block and all peers fixed. On the rotating normal SELECT receiver/window panel, the median block-mean shift is 0.516 at joint initialization, 0.994 after source training and effectively zero for the archived receiver. This intervention includes the neural history-level inputs, the persistence path, mode probabilities and posterior conditioning. The recorded precision is the inverse of the conditional mixture moment covariance, a diagnostic summary of its uncertainty. The original receiver has a single conditional precision. Its nuisance means and state contributions were checked in the actual forward, including replacement of all subsequent observations. The resulting history-only \(b\) is legal as a component mean of the preceding joint model. Both component means were replaced by the same \(b\), keeping their distinct covariance, prior, preprocessing and background. [Window-level shifts](history_shift.csv) · [Contracts and matched fits](METHOD.md)

## Delay and weak changes

In the six lag/noise settings of both sealed record banks, all three joint seeds identify the true sender at the matched physical lag. On clean records, source training nevertheless moves effective directional gains from 0.358/0.332/0.330 at initialization to 0.243/0.159/0.058 at lags 4/8/16. The derivative here is measured by nudging the eight aligned driver values by 0.01, holding the observed receiver fixed and recomputing its exact conditional mean. It includes changes to history inference when the aligned points are in history. The generator slope is 0.8. Corresponding source RMSE is 0.622/0.702/0.806 and mean conditional variance is 0.683/0.716/0.750, averaging the two noise settings. Complete per-noise, per-view and per-seed rows retain noise variances 0.0016 and 0.16 as distinct references. On the archived delay-versus-propagation contrast the local normal NLL alone gives AUC 0.4632, the local ratio 0.4828 and the system 0.4861. Local normal NLL was already poorly selective before subtracting the background. No true generator sender, receiver, lag or edit label is used in deployment. [Full local chain](local_chain.csv) · [Component AUCs](chain_auc.csv)

The fixed eight-observation perturbation is 0.35 innovation standard deviations. For comparison the prior same-information analytic mean/variance with its archived energy and system aggregation gives mean weak AUC 0.5968 on the affected receiver and 0.5298 at system level. That specific readout is a mechanism reference and has no claim to optimality under the new likelihood ratio. [Archived oracle](../anchored_receiver/probe.csv)
