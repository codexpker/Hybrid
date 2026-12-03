# Reproducing the protected peer-history experiment

## Tables from published evidence

From the repository root, with Python, NumPy, pandas, Jinja2, tabulate and matplotlib, run the following.

~~~sh
python scripts/build_peer_state.py
python scripts/peer_state_evidence.py
~~~

The four metrics in each row come from the same score bank. Each SMD machine receives equal weight within a seed. Standard deviations are sample deviations across the three resulting seed means. For a single-seed external row the standard deviation is unavailable. Missing external coverage retains its archived status. F eligibility is fixed in the [support manifest](../receiver_response_gap/support_eligibility.csv). The paired entity file retains the absolute panel bounds and number of positives. Identical dates in different training-permission panels do not imply identical input access.

## From numerical banks

The server retains numeric input arrays, public and QUERY ranges, disjoint support plans and per-model score banks. The label-side evaluator checks the score hash, computes AP and ROC by two routes and uses the inherited pinned VUS calculation. The rank analysis reads scores only after the corresponding model and bank have been written. Normal means all 72 footprint observations are event-free in the primary rank reference. Event denotes a labeled endpoint; a system label does not identify a faulty sensor. The remaining group has an unlabeled endpoint with an affected footprint. Fractions, score quantiles and rank changes use the documented denominator; a clean percentile is a retrospective rank scale.

For the descriptive coverage split, sample every 72nd *distinct scheduled* U-FIT endpoint. Compute the mean and log SD of each channel's strictly past 64 values. Normalize by the median and MAD of the alternating reference rows with a scale floor of 0.1. Each probe window's distance is its nearest reference distance divided by the square root of the feature count. The held-out alternating U-FIT rows set the 95th percentile cutoff. Apply it to every 72nd QUERY endpoint within each fixed task. The reference contains mixed exposures; this cutoff describes sampled context coverage. It does not authenticate normal operating conditions or enter a predictor. Event-rank shifts use the corresponding model's full-footprint-clean QUERY scores as the retrospective reference. The per-event statistic weights contiguous labeled episodes equally on the QUERY axis.

## From archived parents and input plans

Use the project GPU environment and licensed data described in the [preceding reproducibility record](../protected_target_response/REPRODUCTION.md). On the author host, the research root contains the private protected parents, the project-training and random initializations and the existing numeric input identities under results/native_fraction_v1/inputs. Place this repository's src on PYTHONPATH and use the following commands in that research root. Paths in these commands assume REPO points to this checkout.

~~~sh
export PYTHONPATH="$REPO/src"
bash "$REPO/scripts/run_peer_state.sh" source
bash "$REPO/scripts/run_peer_state.sh" target
bash "$REPO/scripts/run_peer_state.sh" diagnostics
bash "$REPO/scripts/run_peer_state.sh" metrics
python -m hybrid_tsad.native_fraction.peer_state_ranking
~~~

The normal panel uses the physically aligned one-step structural predictors with the legally observed lagged senders. For each receiver and eight-point block, level MSE is the square of the mean innovation and response MSE is the mean square after subtracting that mean. Their sum is the full structural prediction MSE under the same averaging. Each device contributes equally after window-level averaging. This statistic differs from the Gaussian conditional diagnostic in the mechanism bank, which also conditions on the other current variables through their likelihood.

The training process never calls the label evaluator. N uses target known-normal FIT plus ordinary source replay. N's normal SELECT is an evaluation stream only. Random-initialization F reuses the legal preprocessing, source-derived statistics, normal replay windows and event support while skipping project neural source training. No SMD target data enter project source training. Neural parameters and displacements are stored on the author host, along with the numeric banks and support inputs. The [asset manifest](asset_manifest.csv) binds source weight, target displacement, fixed inputs, plan and sealed score bank for each readout. Readers need access to those assets to regenerate scores or train from the same parents. Public CSV reconstruction alone reproduces the tables.

The source-learning file gives both domain curves, shared sampler identity, selected weight and initial/selected step. Runtime receipts report grouped process seconds including feature preparation, adaptation and scoring. Inputs and frozen components are shared across structure arms within a task–seed–initialization job. Count those times once per job. Local checks compare the actual physical-residual gradient with the cached-quadratic gradient and the conditional diagnostic with independent dense Gaussian marginalization. On the checked batches, the maximum score and full gradient discrepancies were 1.2e−7 and 1.9e−8. Changing hidden receiver values left its tested level reference unchanged, and translating its history gave a maximum reference shift of 1.5e−6 across the reported endpoints. The dense validation for random parents required forming covariance blocks in double precision before marginalization. This affected the independent check only. The deployment scorer receives no generator identities. [Physical and gradient checks](implementation.json)

The three matched source fits per seed and shared target preparation/training/scoring consumed 0.7560 A40 process-hours by the grouped receipts. This subtotal excludes separate CPU metrics and the additional mechanism/coverage diagnostics. Wall time for these auxiliary jobs includes a retry of the random-parent dense validation. A clean temporary directory reproduced the 18 main table files and four figure/diagnostic outputs byte for byte from the published numerical inputs. [Measured stages](cost.csv)
