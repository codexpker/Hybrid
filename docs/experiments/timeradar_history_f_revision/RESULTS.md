# Fixed decoder-only pair-gradient revision

Completed all 24 revised F fits and all 56 QUERY score shards. The original arms remain sealed. The new runs share the first planned copy and pair losses with their corresponding original initializations. Support plans, support inputs, scaler-dependent QUERY input hashes, axes and optimizer scope match. The 48 early-update checks preserve the accumulated history and interaction copy gradients bitwise, and show nonzero decoder pair gradients. At step two the copy gradients in both new paths are nonzero for every run. [Update definition](PROTOCOL.md) · [Gradient checks](gradient_checks.csv) · [Checkpoint and initialization records](training_manifest.csv) · [Score and footprint hashes](score_manifest.csv)

| AP comparison | PSM | SWaT | SMD, ten eligible devices |
| --- | ---: | ---: | ---: |
| Revised History F, absolute | 0.469868 | 0.775890 | 0.485425 |
| Revised History F minus original History F | +0.055388 | +0.568334 | +0.094920 |
| Revised History F minus Native F | −0.021043 | −0.009783 | +0.002990 |
| Revised History F minus History Z | −0.024936 | −0.011703 | −0.049953 |
| Revised History F minus normal-support-only | −0.019898 | −0.010769 | NA |
| Revised History F minus official-start revised History F | −0.010065 | −0.005127 | +0.005418 |

**Recovery from the original F failure.** The project-source revision improves all four metrics in each domain relative to its original History F. SWaT AP recovers from 0.207556 to 0.775890. The corresponding official-start SWaT arm also recovers from 0.189456 to 0.781017. The official-start PSM arm loses 0.020450 AP but improves the other three metrics. The SMD project-source AP recovery has nine wins and one loss, and a median of +0.006389 against the original F. Two devices, machine-1-8 and machine-2-4, contribute substantial AP gains of +0.451808 and +0.249764. [Four-metric absolutes and contrasts](TABLES.md) · [Device-level pairs](entity_pairs.csv)

**Performance against matched Native F and History Z.** The revised method remains below Native F in AP on PSM and SWaT. It gains 0.002990 AP on SMD across six wins and four losses, with losses on ROC-AUC and both VUS metrics. Relative to the same-axis History Z, AP decreases in all three domains. PSM and SWaT also favor their normal-support-only controls in AP. Recovery from the severe degradation establishes a useful training intervention within this fixed setup. Evidence for a reliable F detection advantage remains limited. [Endpoint-level metrics](entity.csv)

**Value of project source initialization.** Under the same revised update, project source initialization lowers AP on PSM and SWaT relative to the official-start history model. It yields a small positive macro AP contrast on SMD, with seven device wins and three losses, while the other three SMD metrics decrease. The official-start arm retains the upstream official checkpoint. This study establishes no consistent benefit of the additional project source stage for the revised F. [Full-precision paired aggregation](difference_summary.csv)

**Mechanistic evidence and scope.** The original F enlarges the support margin, while normal COPY-MSE and the high tail of normal QUERY V rise. The revised endpoints bring normal validation COPY-MSE close to History Z on PSM and SWaT. At the same time, their RMS injection ratio can be higher than the original F. The intervention changes the direct gradient route, and the representation still adapts through copy loss. The findings distinguish reconstruction preservation and F recovery from independent scoring, structure or shift evidence. Public Z gains over matched continuation remain small. The existing U and structural conclusions retain their original evidence. [E/V, derivatives and displacement](DIAGNOSTICS.md)

**Cost and reuse.** Training took 3.036 A40 process-hours and scoring took 4.637 process-hours for 1,107,884 endpoints. The two original and two revised diagnostic jobs used 106.69 process-seconds. Total GPU process time was 7.703 hours. The four-card training/scoring queue took 1.97 wall-clock hours; peak allocated training memory was 6.47 GiB. New AP/ROC values agree with the independent tie-aware calculation within 2.23e−16. VUS uses the fixed implementation. There are no new public baseline, U, structure, source-budget or threshold runs. [Cost](cost.json) · [Metric check](metric_review.json)

The durable research-server directory is `results/timeradar_history_revision_v1`. The repository publishes the recorded metrics and identities. The 24 weights and 56 shards remain on the research server.
