# Local conditional normality in history-conditioned TimeRadar for multivariate anomaly detection

## Research question

A weak deviation in one channel can resemble a normal change in operating level. A delayed response can resemble a large but properly propagated change. We ask whether these cases can be distinguished by examining two measurements at the **same receiver and time**: the observation's departure from a time–frequency reconstruction and its departure from a forecast based on past channel dynamics. The proposed score measures how well the second departure agrees with the first under a conditional relationship fitted on normal source records.

The shared observation is central to this question. If both measurements largely reflect the present sensor value, their association can survive even when reconstruction contributes little information. We therefore replace reconstruction with a fixed transformation of that value in one control and re-fit the entire normal conditional law. Two other controls retain each marginal, and a fourth changes the correspondence of receivers. These comparisons distinguish a useful complete detector from a correlation between two derived features.

## Representation and source learning

The official TimeRadar backbone supplies a fractional transform, complementary masking, complex encoding and ten time-domain reconstructions after inverse transformation and absolute value. The project's strict-past patch encoder attends within time and across variables at three scales. Its outputs condition the fractional order and the complex decoder input. Past patch modeling draws on ideas from TimesFM; multiscale interaction and the use of replay draw on experience with LEFT. One source representation trained on normal Tennessee Eastman and HAI records is shared by all targets. We freeze its parameters throughout the present study. [Representation and provenance](../../docs/experiments/unified_lag_history_edges/README.md)

Each window contains 100 current observations. The target history comprises the immediately preceding 512 observations within one record and role. At each receiver, we fit an own-channel AR(1) on the oldest half of the history. Candidate cross-channel drivers at lags 1, 4 and 8 are screened by the magnitude and stability of past correlation. We choose the candidate with the greatest additional explained residual variation on the fitting half. We admit it only if it improves prediction and its correction has positive covariance with the own-channel residual in each of two later disjoint historical blocks. Otherwise, prediction uses only the receiver's own dynamics. The two blocks also determine the receiver's residual scale with an absolute floor. No physical interaction labels enter this computation.

Let \(T^*\) contain two source-standardized coordinates: the signed difference between the observation and the copy mean, divided by the local copy uncertainty and transformed by asinh, and the log-transformed sample variance. Let \(H^*\) be the source-standardized, asinh-transformed historical prediction residual at the same position. On 40 normal source windows, weighted equally by domain, record within domain, and window within record, ridge regression gives \(b=0\), \(\beta=(0.53156,0.07816)\), and residual variance \(s^2=0.65457\). All use modes return

\[
 S(X)=\max_c \frac{1}{32s^2}\sum_{t=68}^{99}
     (H^*_{tc}-b-\beta^\top T^*_{tc})^2 .
\]

The maximum follows averaging within each receiver. A 32-position contribution is available only at the right endpoint of its 100-point reconstruction window. [Full specification and training objectives](method_definition.md)

## Target learning and evaluation

Z applies the shared source map directly. U and F start independently from Z and update the intercept and its two slopes. On unlabeled mixed windows, U minimizes the Huber loss of the local standardized residual norm and replays normal source windows to penalize changes in conditional means. U runs for 2,000 updates. F uses a normal support block and weighted anomaly–normal endpoint ranking on one labeled support event for 240 updates. Its normal-support control uses the identical initialization, normal samples and budget with the ranking term removed. The no-project F control inherits the official pretrained network, calibrates its coordinate units on normal source windows, and starts from a zero conditional map. It skips both project representation training and source conditional regression. It still receives normal source replay. Fixed residual scales prevent score-wide rescaling through the variance parameter.

Public comparisons use the archived external common axis. Target learning comparisons use the isolated QUERY suffix, including Z on that same suffix. PSM and SWaT have one eligible support event each. SMD public and U panels weight all 28 machines equally; F comparisons use the ten machines with legal support on their corresponding QUERY axes. Comparisons to LEFT and other methods retain their respective target training, normalization and timing permissions. These public targets have historical project development exposure. Each adaptation has a fixed endpoint. The study uses one development seed and the existing calibration restrictions. [Data permissions, support policy and implementation](../../docs/experiments/normal_agreement_target/CONTRACT.md)

## Public detection

On identical public time points, AP for the frozen conditional detector is 0.3643 on PSM, 0.2109 on SWaT and 0.2574 on SMD. Its own frozen disagreement readout reaches 0.5064, 0.7309 and 0.4521. The shared-observation controls achieve 0.3501, 0.1406 and 0.1804. Reconstruction therefore adds information within the prespecified conditional comparison on all three aggregate panels. The full conditional score also trails the time–frequency marginal on each panel. On SMD, correct receiver alignment lowers macro AP by 0.0558 relative to a fixed circular misalignment, with four wins and 24 losses. Thus two different comparisons yield different answers: reconstruction can improve on the chosen raw transformation, while conditional agreement can still discard useful detection information. The source-matched native model and LEFT both exceed complete Z in public AP on all three datasets. [Full external and diagnostic comparisons](../../docs/experiments/normal_agreement_target/TABLES.md)

## Mixed and one-event learning

| Isolated QUERY AP | PSM | SWaT | SMD, 28 machines | SMD, 10 eligible machines |
|---|---:|---:|---:|---:|
| Frozen source map | 0.3510 | 0.2476 | 0.3046 | 0.3533 |
| Mixed unlabeled adaptation | 0.3122 | 0.2297 | 0.2989 | 0.3246 |
| One-event adaptation | 0.3034 | 0.7764 | NA | 0.3905 |
| Normal support continuation | 0.3356 | 0.2132 | NA | 0.3498 |
| One-event adaptation without project source training | 0.3929 | 0.7526 | NA | 0.4902 |

U lowers AP on all three full-domain summaries. On SMD it increases ROC-AUC, VUS-PR and VUS-ROC; 16 machines gain AP and 12 lose it. The magnitude of the losses outweighs the gains in the equal-weight AP average. No false-alarm calibration guarantee follows from these rankings. [Four-metric target panels and paired distributions](../../docs/experiments/normal_agreement_target/paired.csv)

On SWaT, F materially improves over both Z and matched normal support. Its AP remains below native F (0.7900), while VUS-PR and VUS-ROC exceed native F. Relative to the no-project initialization, F gains 0.0238 AP on SWaT and loses 0.0894 on PSM. PSM support-pair wins increase from 84.4% to 89.8% even as held-out AP falls. On the eligible SMD subset, F gains 0.0373 AP over Z and 0.0407 over normal support. It trails the no-project control by 0.0997 on average, with one win in ten machines. The same event budget thus yields different outcomes. The no-project contrast tests the combined representation and conditional-learning history of the initialization. [Support checks](../../docs/experiments/normal_agreement_target/support_diagnostics.csv) · [All machine results](../../docs/experiments/normal_agreement_target/entity.csv)

## Controlled propagation and weak changes

On the sealed simulation bank, the historical marginal alone attains AUC 1.0 for extra delay relative to correctly propagated edits. The complete source detector and the shared-observation control both reach the same ceiling. On weak receiver-local edits relative to clean records, the raw-observation control obtains 0.641–0.734 AUC across six width–lag settings. The full detector gains over this control in four settings and loses in two; both lag-eight settings favor the raw control. These measurements establish a response to particular modifications under known generating equations. They do not uniquely attribute weak-change or lag detection to time–frequency reconstruction. [Original controlled bank](../../docs/experiments/normal_agreement/TABLES.md)

## Scope

The historical forecaster estimates statistical associations. The admission tests use finite, possibly nonstationary historical records. Residual qualification can suppress a helpful driver or preserve a transient association. A maximum across receivers can give a single poorly modeled normal channel substantial influence. The two diagnostics share the current observation, and normal-only source fitting calibrates their average relationship under source operating conditions. The robust target loss still permits shifts driven by high-leverage inputs or recurrent anomalies. A single support event can teach a ranking that fails to transfer to later events. These limitations require real public ranking comparisons in addition to controlled responses.

The preceding bounded local-head model and its numerical results remain available at their original identity. [Archived three-domain results](../../docs/experiments/local_evidence/TABLES.md) · [Archived manuscript](https://github.com/codexpker/Hybrid/blob/50558cfe68c531586dbee3fe735f5862157ee46c/manuscript/next_generation_20261115/draft.md)
