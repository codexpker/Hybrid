# Source-learning effectiveness supplement (fixed before P/C training)

This is a supplement to the completed A/B/G experiment, not a new model or replacement conclusion. The question is whether the same relation task is learnable under this model/score, whether the old dose was weak, whether normal likelihood conflicts with discrimination, or whether source discrimination fails to transfer. No target training, target score selection, new seed, coordinate control or new readout is authorized here.

## Fixed objects and exposure

Use seed 2025, the exact working-parent initialization, all 7,484 trainable parameters, the same normal per-dimension joint NLL, the same cached raw normal source and frozen-teacher relation pairs. The raw pool checksum, source split, historical qualification and scoring footprints remain those in pool.json and PROTOCOL.md. Source normal FIT/SELECT roles are separate, but these assets and all three old simulated banks have prior development exposure. No claim of new blind validation or target false-positive coverage follows. P/C use exactly the original B's 960-step normal-index stream (2058), pair-index stream (7811), four attempted pairs per domain per update, and balanced 16+16 clean draws. P draws the clean indices for plan identity but receives no clean-loss gradient.

## Once-only dose calibration

Before either new fit, use the exact parent and eight fixed, balanced SOURCE FIT batches from RNG 724901. Each has 16 clean windows and four attempted qualified-pool draws per source. As in B, absent teacher-qualified draws abstain. Compute the average two-source normal gradient g_N and UNWEIGHTED pair-loss gradient g_P. Set lambda_star=median_b(||g_N||/(||g_P||+1e-12)), with no grid, clipping of the ratio, SELECT tuning or target tuning. Store all indices, global and disjoint functional-group gradients, cosines and norms. The score scale a remains the old 1.14815354347229. Calibrating gradient norms does not assert equal Adam steps or an optimal objective.

## Two fits only

P optimizes the original unweighted a*softplus[1+(S_preserve-S_disrupt)/a]. It is a learnability diagnostic, not a deployed candidate. C optimizes true normal NLL + lambda_star times that same loss. Architecture, physical lag, proxy construction, normal reference, system score and reduction do not change. AdamW, learning rate 1e-4, weight decay 1e-4, 80-step warmup and global norm clip 1 match the previous fit. Both receive 960 attempts and the same effective relation exposure as B.

Evaluate every 80 steps. Keep exact checkpoints 880 and 960. The old normal-risk qualification is the balanced SELECT mean <= initial balanced mean + 0.1a; report both source risks and each individual crossing without silently replacing this existing rule by a stricter or looser one. C selects the earliest minimum balanced normal NLL + lambda_star*pair loss among eligible endpoints, including step zero fallback. P can report the earliest minimum SELECT pair loss, clearly labeled a pair-diagnostic selection; its normal qualification is reported but not a license to deploy it. Fixed-step comparisons remain primary evidence separating learning and selection.

## Actual optimizer intervention

Old A/B/G receipts contain model weights but no saved Adam moments, so historical moments will not be invented. Save actual P/C model and Adam state immediately before attempts 1,81,481,881, together with that next batch's indices. On cloned model/optimizer states, compare normal-only, normal+0.1pair and normal+lambda_star pair. Record preclip gradients/cosines, disjoint functional-group actual displacement and displacement differences, and after-step SELECT normal risk and paired-score difference. Diagnostic clones never feed back into official fits. Weight decay, clipping, step counters and moments are identical within each counterfactual triplet.

## Learning chain and controls

Evaluate initial, A/B at archived 880/960, and P/C at 880/960 and their explicitly named selected endpoints. Use all qualified source FIT pairs and the separate SELECT pairs. Report score-difference mean, median, tails, paired win rate, pair loss and unpaired cross-background system AUC. Normal diagnostics report NLL, actual full-mean residual MSE, physical innovation precision/variance and score tails, not a system false-positive rate.

Known edited receivers may be recovered only for diagnosis. Keep local physical innovation and local normal scores separate from deployed joint NLL. Re-evaluate all original lag4/8/16 and noise .04/.4 records, the unchanged 8-point .35-sigma weak change, and legal/illegal platform comparisons on all three prior draws. Distinguish the lag4 two-point teacher proxy from those mechanism tasks and report both local and unknown-receiver system effects. Generator identities never enter training or deployment.

This supplement ends after P/C and an evidence-based classification. It does not automatically launch U/F, more doses, templates, heads, thresholds or source seeds. The ordinary-edit G remains the OLD weak-dose control; its unequal effective source exposure and lack of a matched effective-dose generic fit prevent a claim that C beats generic supervision at equal dose.

For the requested fixed-step weak-control comparison, archived G880 and G960 are also re-evaluated on the same source and mechanism panels. They remain old weak-dose fits, not an effective-dose generic competitor. This adds diagnostic forwards only and changes none of the frozen P/C training or selection rules.
