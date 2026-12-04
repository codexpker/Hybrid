# What the learning-dose supplement establishes

## Did the relationship task become learnable?

Yes, within a limited sense: the same-base pair ordering improves on training AND separate source validation. The model and deployed system NLL are unchanged. Increasing the explicitly measured dose changes actual optimization, rather than merely setting cached inputs to require gradients. This is not yet strong cross-background anomaly discrimination.

At fixed step 880, SELECT paired win rates for TEP/HAI are 0.631148/0.757812 for old B and 0.778689/0.789062 for C. Their median system-score differences increase from 0.000059/0.000087 to 0.000320/0.000284. C also improves FIT pair ordering. Thus the change is not solely a few large positive differences or exclusively training memorization. However, its means 0.033089/0.015643 are much larger than its medians, and cross-background system AUC is only 0.531040/0.514069. Pair losses decline modestly relative to their approximately 1.507 initial value.

Pure-pair P at 960 reaches SELECT paired wins 0.803279/0.796875, with medians 0.005553/0.001104 and means 0.080811/0.031882. Its cross-background AUC remains only 0.522306/0.519226. The model can change the teacher-proxy partial ordering, but this should not be called successful general system discrimination. [All FIT/SELECT distributions, fixed 880/960 and selected endpoints](dose_pair_learning.md) · [Local evidence](dose_local_pair.md)

## What does normal modeling cost?

P pays a large normal-modeling cost. At 960, SELECT NLL changes from initial 1.215811/−0.326089 to 3.204760/0.543487. Normal MSE changes from 0.811537/0.830353 to 0.903516/1.330720. The diagnostic pair-selected P endpoint is not normal-risk qualified.

C at 880 has SELECT NLL 1.274644/−0.159498 and MSE 0.857811/0.915952. Both worsen relative to the parent and normal-only A. Its balanced normal excess is 0.112712, just inside the original 0.114815 allowance. HAI alone has excess 0.166591 and exceeds that individual comparison. C therefore passes the OLD balanced eligibility rule, not a source-wise normal-risk guarantee. Step 960 fails even the balanced rule. This distinction is preserved, without changing the rule after seeing the result.

Normal SELECT score P99 rises from 1.351828/0.090181 at the parent to 1.624883/0.567801 at C880. TEP mean geometric physical precision approximately doubles, while mean physical innovation variance changes much less. P inflates TEP precision more strongly and worsens normal prediction. These simultaneous mean/precision/tail changes rule out describing the improvement as cost-free normal learning. They do not causally isolate all gain to precision alone. The normal tails are not false-positive rates. [Normal-risk table](dose_normal_risk.md) · [Full trajectories](dose/source_curves.csv)

## Is the effect beyond the exact teacher edit?

There is a narrow mechanism signal, mostly retention of the working parent's ability. Original-bank system delay AUC, averaged over the unchanged lag/noise strata, is 0.667553 for the parent, 0.512460 for A880, 0.512623 for B880, 0.581416 for P880 and 0.664695 for C880. The corresponding generated-receiver conditional AUC is 0.796803/0.535138/0.535645/0.708008/0.775608. C therefore prevents much of the extra normal-learning loss in both local and deployed system evidence.

This is not uniform improvement over the working parent. At lag4/noise .4, C raises system AUC from 0.591146 to 0.796875, but at lag8/noise .04 it falls from 0.779188 to 0.649414. Other strata and all negative differences are retained. On the resampled and previously fresh-named banks, C's mean system delay AUC is 0.690719/0.685456, close to but below parent 0.696253/0.688368. Those are repeated draws under an already used generator, not independent real-domain confirmation.

The original weak task remains near chance: original-bank C system AUC 0.503942 versus parent 0.504051. Persistent violation/legal-platform AUC is 0.838650 versus parent 0.957791; legal-platform/clean AUC remains high at 0.949870 and is not a calibrated false-alarm rate. The dose supplement does not solve the weak-change or legal-platform problem. [Mechanism means](dose_mechanism_summary.md) · [Every lag and noise](dose_mechanism_strata.md) · [Physical local residuals](dose/mechanism_physical.csv)

## What actual optimization changed

Lambda_star was frozen at 59.6916675568 using the initial FIT panel. In four actual saved C Adam states, adding .1 pair changes the complete parameter update by a median 0.176% of the normal-only update norm. At the calibrated dose the median difference is 53.05%, with range 20.42%–63.94%. The corresponding P-state results and every functional group are also retained. These are counterfactual differences on NEW saved states, not reconstructed historical B moments.

Post-step independent-source risks and paired differences do not all move in the same direction. At C attempt 481, normal/pair gradient cosine is −0.6545; the calibrated update raises normal risk in both sources and improves TEP pair separation while decreasing HAI pair separation. Neither a universal gradient conflict nor equal downstream effectiveness is implied by equal initial gradient norms. [Gradient versus real-update table](dose_optimizer_effect.md) · [Raw optimizer interventions](dose/interventions.csv) · [After-step functional effects](dose/intervention_panels.csv)

![Fixed-step learning, normal cost, actual Adam intervention and delay strata](dose_learning.png)

## Decision and next-stage evidence

The old .1-dose result alone did not establish that the relation task was unlearnable. A materially larger, once-calibrated intervention learns more within-background pair ordering, including on source holdout, and partly preserves parent delay ability under extra source learning. There is also a real normal-modeling tradeoff, concentrated differently by source. C is not disproved by a claim that P can learn while joint learning cannot at all: C meets the existing balanced risk rule and shows a delay-retention signal. It also does not demonstrate strong cross-background source discrimination, weak-change detection, or improvement over the working detector as a whole.

Seal C880 as the SINGLE predeclared source-selected supplement endpoint for a possible continuation, with its source-wise risk caveat attached. This is not a new paper candidate designation or an assertion of target benefit. No new target Z, U, F, seed or coordinate experiment is run here. If that endpoint is taken forward, the unresolved tests are its actual public/QUERY absolute detection and normal-tail behavior, then own-Z versus matched ordinary U and retained-task U. Those outcomes cannot be inferred from restored simulated AUC.

The old G is a weak-dose control with different effective source exposure. This supplement cannot claim that effective-dose relationship supervision beats effective-dose generic supervision. FRFT-specific contribution remains pending its trained representation controls. The working 4c parent, receiver_response_gap evidence and original A/B/G/U conclusions remain intact. No automatic further dose, template, precision or U/F search follows.

One development seed was used. FIT/SELECT role separation and all historical target/bank development exposure remain explicit. This supplement supplies a bounded learning-strength result and a continuation checkpoint with limitations, not an established full method contribution.

[Mathematics](DOSE_METHOD.md) · [Source-only pretraining contract](DOSE_PROTOCOL.md) · [Reproduction and cost](DOSE_REPRODUCTION.md)
