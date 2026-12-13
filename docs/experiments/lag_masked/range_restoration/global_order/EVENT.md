# Why one event leaves the model unchanged

A comparison of all 60 support pairs in [the original archive](../confirmation/sealed/entity.csv) and [the repetitions](../paper_completion/entity.csv) found only machine-3-4 with identical final checkpoint digests and all four query metrics in all six pairs. The following check includes all of its steps. It does not infer a cause from a hash.

## Input and paths

In [engine.py](../../../../../src/hybrid_tsad/lag_masked/engine.py), train_target updates both runs on the same known-normal windows and the same replay from the two sources. Only F evaluates the additional event ranking loss. [The replay](../../../../../src/hybrid_tsad/lag_masked/range_support_audit.py) resolves the endpoints through ConfirmationRun for 2025 and PaperRun for 2026 and 2027. Under results/lag_masked_range_{confirmation,paper}_v1/models/<seed>/<arm>/, F_machine-3-4 and normal_support_machine-3-4 have distinct initial.pt, curve.jsonl, final.pt and done.json paths. The corresponding banks/<seed>/<arm>/machine-3-4/<mode>/scores.npz store different named arrays, with identical numerical scores for a matched pair. We verified both parent digests, the optimizer initialization and every bank digest. The normal-only path has no call to the event term. Archived training logs only sample steps 1, 100 and 200. The replay reproduces the F entries at those points and checks exact final states for both paths. It never overwrites an endpoint.

All sample indices are zero based. The labeled event is [2734,3520), normal support [512,1024), and query starts at 9050. All 240 steps use 15 positive endpoints between 2833 and 3519 inclusive and 15 negatives between 611 and 1023. The scored final 16 samples lie inside each annotation. Earlier context can be unlabeled. Each positive stratum has 229 eligible endpoints, so the normalized weights are 1/15. The other 32 endpoints per step are in 703–1023 and their entire 192 samples lie inside normal support. The plan checksum is identical in [the six replay receipts](audit/). No labels from the query were needed.

## What happened numerically

The source scale is the unscaled median absolute deviation of the endpoint scores on 120 normal TEP windows and 128 normal HAI windows, pooled (248 in each rank_scale.json, after integer allocation per source record), floored at 1e-6. Each pair contributes softplus(1 − gap/scale), with gap defined as positive minus negative. The two architectures are complete MMA (A) and the proposed detector (C).

|Model|Run|MAD|Minimum gap|Largest argument|Largest softplus|Exact zero terms / 3600|Steps with any accumulated difference|
|---|---:|---:|---:|---:|---:|---:|---:|
|MMA|1|0.207675|7.5180|−35.20|5.16e−16|1664|0|
|MMA|2|0.192474|7.4454|−37.68|4.31e−17|1806|0|
|MMA|3|0.193707|7.5444|−37.95|3.31e−17|1789|0|
|Full|1|0.162701|8.5928|−51.81|3.15e−23|2612|6|
|Full|2|0.156770|9.0455|−56.70|2.38e−25|2684|9|
|Full|3|0.157094|8.3344|−52.05|2.47e−23|2689|10|

Across 21,600 pairs, the argument ranged from −214.976 to −35.201. Mathematically softplus is positive. In float32, 13,244 terms rounded or underflowed to zero. The weighted loss per step was still positive, ranging from 4.20e−45 to 3.44e−17. The evidence of saturation begins on the first batch. A high score on an already easy support example leaves very little ranking signal.

Parameter hooks captured the incoming ranking gradient before accumulation into existing float32 gradients. The hook buffer used float32 and we measured norms in float64. The ranking gradient norm was nonzero on 1,437 steps and never exceeded 9.26e−16. In contrast, the total norm before clipping was 0.128–3.310. Only 25 accumulated gradients differed at all from omitting the event, by at most 2.61e−37 in norm, before and after clipping. Clipping at one was active in 13 steps overall, none among the 25 with a gradient difference. At each step a copied AdamW state received the same support and source gradients without the ranking term. The actual parameter displacement norm ranged from 0.01054 to 0.04248. The difference between paired parameter updates was exactly zero in all 1,440 steps. The final model and full AdamW state matched both archived runs exactly in each pair. This is a local comparison at each archived trajectory state, with separate endpoint verification.

The first audit pass reached model equality but encountered a CPU versus GPU placement mismatch when comparing the Adam step counter. The comparator now aligns devices with no dtype conversion. The rerun reproduces both optimizer states. Neither training nor the original results changed. The replay took 2,449.5 process seconds for the six successful traces, plus roughly five minutes for the first verification attempt.

**Scope.** This case is consistent with finite-precision saturation of an already satisfied margin. There is no evidence here for an invalid pair plan, copied endpoint, or disabled optimizer. Other machines need not have large margins. All ten remain in the denominator. [Step summaries](support.csv) and [per-step records](audit/) distinguish positive/negative means, pair extrema, softplus zeros, raw gradient norms, accumulated differences and parameter steps.
