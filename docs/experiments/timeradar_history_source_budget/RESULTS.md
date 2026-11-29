# TimeRadar history under a fixed 1,920-step source budget

All six tracks continued from the verified step-240 model and AdamW states for 1,680 additional updates each. Both source plans reproduce the entire old prefix and keep the same normal SELECT panel. Five tracks select step 1,920. The full-history TEP + HAI track selects step 1,880 and still completes step 1,920. All 224 score shards and both fixed probes are complete. [Source state and plans](budget_contract.json) · [Selected and terminal checkpoints](training_manifest.csv) · [Continuation checks](continuation_checks.csv)

| Public common-axis AP | PSM | SWaT | SMD, 28 machines |
| --- | ---: | ---: | ---: |
| History / matched native, 240 budget | 0.495524 / 0.492870 | 0.728971 / 0.722847 | 0.450046 / 0.447659 |
| History / matched native, 1,920 budget | 0.483260 / 0.495110 | 0.714761 / 0.715870 | 0.463532 / 0.448063 |
| History minus matched native, 240 budget | +0.002653 | +0.006124 | +0.002387 |
| History minus matched native, 1,920 budget | −0.011850 | −0.001109 | +0.015469 |
| Change in the history advantage | −0.014503 | −0.007233 | +0.013082 |
| History, 1,920 minus 240 | −0.012264 | −0.014210 | +0.013486 |
| History, 1,920 minus official TimeRadar | −0.010811 | −0.019417 | +0.018513 |

The longer budget strengthens the SMD history advantage. Absolute history AP increases by 0.013486 and matched native AP also rises slightly, by 0.000404. History leads the longer native continuation on all four macro metrics and 20 of 28 machines in AP, with median AP difference +0.006579. Against its own earlier checkpoint it improves all four macro metrics. This is a task-specific detector gain alongside the normal modeling improvement. LEFT and TimeRCD retain higher SMD AP. [Four-metric tables](TABLES.md) · [Per-machine contrasts](entity_pairs.csv)

On PSM and SWaT, the old history AP advantages reverse. On PSM the longer history model gains VUS-PR and VUS-ROC relative to its earlier value while losing AP and ROC-AUC. On SWaT both longer continuations lose AP relative to their earlier values, and the full history model loses more. The selected history model from the longer budget remains below official TimeRadar AP on both domains. The ranking results remain mixed even though every source track lowers normal validation Copy MSE. [Public and isolated Z data](entity.csv)

At the longer budget, full history trails both the own-variable and fine-scale variants in AP on PSM and SWaT. The own-variable and fine-scale differences are −0.004429 and −0.003867 on PSM and −0.002453 and −0.001199 on SWaT. Some secondary PSM comparisons favor full history. The SMD comparison has no matching structural arms, so its stronger long-budget result supports the full model without isolating the individual contributions. [Ablation contrasts](difference_summary.csv)

The expanded full-history fixed shift-versus-clean AUC is 0.500461 on PSM and 0.499961 on SWaT. The previous qualified edit streams, identical scoring ticks, and energy-matched amplitude controls are retained. This longer source budget supplies no new shift-discrimination evidence on the fixed probes. [Probe table](probe_comparison.csv)

The two full-history normal SELECT Copy MSEs move from 0.919520 to 0.836942 on TEP + SMD and from 0.575587 to 0.550843 on TEP + HAI. Means of reconstruction error and sample variance were recorded on the same SELECT ticks at all 49 validation steps per arm. [Normal SELECT curves](source_select_curves.csv) · [Complete optimizer trajectories](source_update_curves.csv)

The new source work takes 3.007 A40 process-hours; public scoring takes 12.748 process-hours for 3,528,136 new scores; the two probe jobs take 26.9 process-seconds. Total GPU process time is 15.76 hours and the four-card queue takes 4.01 wall-clock hours. Peak allocated training memory is 0.53 GiB. New AP and ROC-AUC agree with the independent tie-aware computation within 3.34e−16; VUS uses the archived evaluator. The isolated Z panel reads slices of the new public scores after numeric dependencies agree with the dedicated QUERY footprint. The earlier 240-budget U and F assets retain their separate version. [Score and footprint manifest](score_manifest.csv) · [Metric check](metric_review.json) · [Timing](cost.json)
