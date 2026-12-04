# Source relation supervision and mixed-task retention

## What was tested

The experiment reopens the actual protected parent encoder, FRFT order, relation read, decoder, conditional precision, mixture and trained peer-level networks. The score stays the parent's per-dimension normal joint NLL. The initial live graph matches the archived parent, actual finite gradients update the network, and source-selected checkpoints define all target initializations. No classifier or fused readout is added. [Method](METHOD.md) · [Gradient witness](gradient_named.csv) · [Initial target equivalence](initial_target_equivalence.csv)

The fixed development seed is 2025. A learns normal NLL, B adds history-supported relation pairs, and G uses ordinary amplitude editing. All source arms have the same normal batch plan, initial tensors, parameter permissions and 960 updates. U uses the original 2000-step target plan and shared source replay. Ordinary and retained-task variants open the same complete networks. Teacher proxies and source scale are fixed before target evaluation. Edited presentations and compute are additional. This is one fixed development experiment, with no sample training-seed SD. Source B has fewer effective edited pairs than G after historical qualification, while their raw source sampling stream, normal batches and optimizer counts match. This exposure limitation is explicit in the reproduction appendix. Retained U uses the same qualified bases for the two proxy types.

## Source discrimination did not separate from normal learning

On source SELECT, initial relation-proxy system-score differences are .000457/.000813 for TEP/HAI. Normal learning A raises them to .002989/.004260. Adding relationship supervision B yields .003099/.004387, and generic supervision G gives .003019/.004302. A and B have identical paired win rates, .6311/.7578. Their unpaired source-system AUCs remain close to chance. The additional gradient is real, but its weighted norm is approximately 0.26%–1.21% of the normal gradient in the selected-source witness. [Score and normal risk diagnostics](source_diagnostics.csv) · [Loss gradient comparison](source_loss_gradients.csv)

Source normal NLL improves in all arms. This does not imply uniformly better normal means. HAI MSE changes from .83035 at initialization to .83820/.83832/.83823 for A/B/G. TEP MSE slightly improves. The observed extra source score separation is too small to establish a new relationship discrimination capability relative to A or G.

A held-source phase reversal moves the common driver pulse later and places the broken response earlier. The preserving structural identity and matched energy continue to hold. B's score-difference advantage over A remains small in both phases. This countercheck reduces the explanation that the reported sign depends only on late-block energy, but does not prove general lag learning or causal relations in real data. It is a post-lock diagnostic, not additional training or model selection. [Phase countercheck](phase_diagnostics.csv) · [Physical identity audit](phase_audit.csv)

## Complete real detection

| Public AP, development seed 2025 | PSM | SWaT | SMD (28 machines) |
|---|---:|---:|---:|
| A normal source | .436176 | .689437 | .274477 |
| B normal + relation pairs | .436233 | .689424 | .274449 |
| G normal + generic pairs | .436193 | .689418 | .274503 |

The B−A public AP differences are +.000057/−.000013/−.000028. Every comparison retains the original public axis. Four-metric absolute tables include the matched parent seed and archived strong baselines with their own training and preprocessing permissions. Different target-normal permissions are not a matched zero-shot comparison. [Public table](public_comparison.md) · [Full precision](entity.csv)

| QUERY AP | PSM | SWaT | SMD (28 machines) |
|---|---:|---:|---:|
| A Z | .441627 | .758699 | .304912 |
| A ordinary U | .462412 | .755259 | .305801 |
| A retained relation U | .462363 | .755301 | .305849 |
| B Z | .441706 | .758685 | .304911 |
| B ordinary U | .462417 | .755268 | .305766 |
| B retained relation U | .462368 | .755308 | .305803 |
| G Z | .441649 | .758679 | .304948 |
| G ordinary U | .462414 | .755263 | .305778 |
| G retained generic U | .462403 | .755274 | .305806 |

The working parent seed before the extra source-learning stage has QUERY Z AP .439454/.762949/.312298. Ordinary U improves PSM beyond that initialization, while the two SWaT and SMD source/U paths remain below their original parent Z. A net change relative to the new source Z alone therefore does not establish a gain over the working detector. [QUERY with original initialization](query_with_initial.md)

The B retained−ordinary differences are −.000049/+.000040/+.000037. B retained−G retained is −.000034/+.000034/−.000002. The source-objective × retention interaction is close to zero in each domain. These are descriptive paired effects, not equivalence tests. Ordinary learning gives a meaningful PSM net improvement over its own Z, a small SMD macro gain and a SWaT AP loss, with secondary-metric tradeoffs. Those changes do not establish an independent benefit of the relation task. [All four QUERY metrics](table2_query.md) · [Paired contrasts](paired.md) · [Interaction](interaction.md)

On SMD, B retained beats B ordinary on 14 machines and loses on 14, with device-median AP difference −.0000014. B retained versus G retained has eight wins and 20 losses, median −.0000195. B ordinary/retained each improve on their own Z on 17 machines and lose on 11. Source initialization B changes Z relative to A with ten wins and 18 losses. Devices are not independent training seeds. [All device effects](paired_entity.csv) · [Distribution](smd_spread.md)

## Mechanism and retention

The exact working-parent seed 2025 has archived system delay AUC .667553 on the original controlled bank. Its normal-only, source-paired and generic descendants give .51246/.51262/.51244. Weak AUC is .504051 at that parent and .50234/.50244/.50237 at A/B/G. These comparisons use the same system normal NLL and original bank, with the correct single parent seed. The loss therefore occurs in the additional source-learning stage, before mixed adaptation. [Matched parent mechanism reference](parent_mechanism_summary.md) The source relation term does not establish additional delay or weak-change discrimination. For SMD-adapted models, mean delay AUC is approximately .5098–.5099 after ordinary or retained learning, and weak AUC approximately .5028. Both original banks and the earlier fresh-named archive are retained, with their prior development exposure. Known-receiver local results and lag/noise strata remain separately available. [Mechanism table](table3_mechanism.md) · [Lag/noise breakdown](mechanism_strata.md)

The retained auxiliary objective slightly increases source-proxy score differences after adaptation on the held source panel. For PSM B this changes mean difference from .004889 under ordinary U to .005074 under retained U. SWaT changes from .005055 to .005374. These increases do not become a useful extra QUERY benefit. This is not evidence that U destroyed a source discrimination gain that had already been established. Source B was already close to A/G before U. [Held-source retention checks](source_retention.csv)

![Fixed source objectives and all-device retention effects](learning_effects.png)

## Decision and remaining method claims

Do not expand this fixed configuration into two further seeds, event F or new coordinate/frozen-representation matrices. The full core comparison is complete, including Z and all planned U despite weak source evidence. Source-specific and retention-specific effects are tiny, alternate generic supervision is comparable, and the original mechanism goals remain unsupported by the new source endpoints.

The independent value of adaptive FRFT, learned representation versus frozen features, source initialization versus an untrained network and few-event transfer remains untested by this core. Gradient flow is an engineering fact, not an ablation result. F eligibility stays unchanged at PSM/SWaT and the original ten SMD machines. No current-version F result is substituted from a previous model, and the other 18 machines retain insufficient support eligibility.

The current result supports a working end-to-end learning implementation and a controlled negative result for this particular relation task, scale and auxiliary weight. It does not reject all detection-directed learning, change the method-paper question or establish robustness to mixed contamination. A source task with independently useful final-score discrimination is still missing in this configuration. The protected working parent and all previous positive and negative assets remain available. [Reproduction and access](REPRODUCTION.md)

## Subsequent source-only dose supplement

The once-calibrated P/C supplement shows that the old .1-dose conclusion does not establish task unlearnability. Stronger supervision improves within-background source pair ordering and largely retains the working parent's delay ability, with explicit normal-risk costs and weak cross-background ranking. No new target Z/U/F is inferred or executed. The fixed A/B/G/U numbers and conclusions above remain unchanged. [Complete supplement and decision](DOSE_RESULTS.md) · [Fixed mathematical intervention](DOSE_METHOD.md)

## Subsequent fixed C880 real-data continuation

The completed C880 Z/U/S package finds no general public AP gain from the stronger source endpoint. Retained U partly preserves controlled delay capability, but its real effects differ by domain; the shared S control separates target-likelihood benefit from source-only continuation. All earlier fixed-dose and P/C numbers above remain unchanged. [Complete same-version comparison](C880_RESULTS.md) · [Matched objective and source-only control](C880_METHOD.md)
