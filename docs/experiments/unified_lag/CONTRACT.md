# Unified lag-reference TimeRadar development contract

The previous window-averaged representation statistics showed little selectivity for relative timing edits. Averaging signed changes across variables or distant patches is one possible explanation. This study compares the last 16 observations with past local relationship estimates in the same sample-lag coordinates.

## Model and score

One record supplies 256 (TEP) or 512 (other records) past points and 100 current points from one data role. The established FIT scaler is shared by history and current observations. Official norm=0 and B=1 preserve signed level and avoid joint order prediction across records. The original ten complementary copies, FRFT encoder and inverse reconstruction are retained. Project history encoding uses the existing shared 32-point patch encoder, temporal scales 1/2/4 and attention over this record's variables. Its last multiscale token for variable c is h_c. A shared scalar map of the mean token offsets the official order logit by tanh(linear(mean h)); sigmoid gives one order in (0,1) for this window and all its variables. Project modules implement history processing; the code imports neither TimesFM nor LEFT weights.

Each variable uses the same history-conditioned filter on both sides of the comparison: f_c(t)=x_c(t)+0.25 tanh(linear(h_c)) [x_c(t)-x_c(t-1)]. Across the current and the past segments, each difference draws its predecessor from within the same record. The end window uses the last 16 filtered points; its lagged partner is shifted back by l in {1,4,8}. In each of the last four disjoint 32-point historical blocks take the same terminal aligned observations and their lagged partners. For the centered length-16 vectors u and v, K_l(c,d)=dot(u,v)/sqrt((dot(u,u)+0.001)(dot(v,v)+0.001)). A constant sequence has zero correlation. Centering removes constant offsets from these coordinates. Scaled levels remain visible to the native and past encoders. Historical reference is the mean of the four matrices. This reference is local to the record. Keep diagonal (self) and ordered off-diagonal (cross) deviations separately. For each of the six groups take RMS over the largest ceil(10% of coordinates) absolute errors with epsilon 1e-8 under the square root. This preserves unsigned sparse deviations without searching for a new lag in the current window. Common changes can alter any of these statistics; their specificity requires a matched control. Lags are sample counts.

The seventh coordinate is native endpoint copy variance (correction=1, channel mean). Freeze seven component medians a>=1e-6 on the first 64 planned normal SOURCE FIT presentations using the official-start candidate before training. Given feature vector r, let z=log1p(r/a). The score is S=0.5 z_V + (1/12) sum_{six groups} softplus(z_j-b_j)-softplus(-b_j), where the difference is inside the sum. b=0 at Z. Positive evidence is available at the last current observation and reflects a 16-point local relationship. No independent physical delay or channel diagnosis is assumed.

## Source and target learning

Seed 2025; unchanged TEP FaultFree + HAI 21.03 fold, run/file boundaries and domain-balanced 240 x 32 clean source plan, normal SELECT at 0:40:240, earliest minimum copy MSE for both arms. Source loss is native copy MSE plus 0.1 times the mean softplus(1+S_common-S_relative) over the first two planned clean windows per step. To each apply opposing smooth shifts ±4 to the interior of the current tail, with cosine taper from position 67 to 97 (its trailing portion overlaps the scored block). Two shared-direction and two complementary half-variable relative edits have identical aggregate changed values and energy in pairs; point 99 is a system endpoint label for the edited tail. Separate SELECT, mechanism records and training seeds. On common edits the comparison requests lower relative evidence, never treats editing alone as a fault. Normal reconstruction updates the history encoder, conditional order, complex injection and native decoder; ranking reaches those same parameters through V plus the shared lag filter through local evidence. The published native control retains its original order, decoder training, full native scoring and normal SELECT. Reuse its compatible 240-step checkpoint and two public banks after identity checks. Zero target gradients at Z; legitimate normal target FIT scaling remains in use.

U and F start independently at Z. The six relation tolerances b=0.5 tanh(theta) are target trainable, with all feature-generating parameters and the source scales frozen. U fits 2000 fixed AdamW steps to a robust location shift: minimize mean smooth-L1(z_target - mu_source - b) + mean smooth-L1(z_source_replay - mu_source - b) + mean(b^2), on the relation coordinates, mu_source the 64-window coordinate median. Only numerical observations enter U; bounded influence is a modeling assumption about background shifts. F fits 240 steps on the same relation tolerances using the normal support location/anchor objective and weighted softplus(1-S_pos+S_neg) on preassigned strata. Normal-support continuation drops only the pair term. Initial-state F uses the official backbone and initial project modules. Each tolerance fit uses fresh AdamW lr .01 betas (.9,.95), zero decay and 10% warmup. Native U updates its decoder with the full original source replay and target copy objective; native F uses the original normal support copy + paired endpoint V ranking. These adaptation objectives and costs differ.

## Matrix and resource policy

| Formal group after development | Fixed population | Primary matched comparison and its question |
| --- | --- | --- |
| Public detection | PSM, SWaT, all 28 SMD devices | One unified source checkpoint versus the matched native checkpoint on each legal external common axis. Include compatible official TimeRadar, LEFT, DADA, TimeRCD, CATCH and simple score banks with their original information permissions. |
| Source and target learning | Z/U on PSM, SWaT and all 28 machines. F on both development domains and the 10 eligible machines. | Compare each method's U against its own Z on the same isolated QUERY. Compare full F against native F, normal support continuation and the official-start project model. Reaggregate Z and U on the eligible ten for any F comparison. |
| Mechanism | Two development domains plus an independent controlled bank | Match the learned detector against a history-independent order predictor with the same score, and a fixed history-reference correspondence control. Compare deployed responses with matched common, temporal and energy controls. An observed sensitivity can reflect waveform or frequency changes as well as lag. |

The archived window-level Gram discrepancy pooled transformed patches before positioning evidence. Here the measured variation is an explicitly time-indexed, directed lag matrix. The previous Pearson head predicted future block correlations. This version filters both observed periods in the same history-conditioned coordinates and compares fixed lags directly, without a separately trained correlation predictor, a confirmation search, or a delay argmax. A sparse change can still be diluted by the top-decile mean when few pairs change. A sustained level shift with unchanged correlation can have little local lag evidence. Detectability requires an observed relationship in the reference and adequate variation within the measurement interval. These are properties of the proposed measurement and motivate the controlled comparisons.

Development uses PSM and SWaT, public common causal endpoints for Z and independent historical suffix for Z/U/F; fixed full-normal-block supports. Use project seed 2025. One native checkpoint and native Z are reusable. New jobs: one candidate source, two native U, two native F, two candidate U and six candidate F/normal endpoints including official-start. At previous 9–15 ms per frozen window estimate ~0.94M candidate public/official-start, ~0.80M native adapted endpoints plus support/replay features; allocate 6–11 A40-hours extraction, 1–3 training and overhead within previous 24 A40-hour allowance. Log actual costs. Reuse existing scoring axes and VUS implementation. Synthetic checks retain clean, common change, relative timing, self temporal change, weak level and energy controls with fixed independently generated known delayed signals. Report per-sample scores. Public targets have previous project development exposure.

After version freeze use the same source model on all three targets. Public/Z/U include all 28 SMD machines, F and its comparators on the ten prespecified qualified machines. Mechanism ablations will use the same score and source budget, including conditional order removed and reference correspondence removed. No target-specific fitting choice, source expansion, PDF or all-mode ablation grid in this development run.

```mermaid
flowchart LR
H[Past 256/512] --> P[Shared patch encoding and multiscale variable attention]
P --> O[Per-window order offset]
X[Current W100] --> T[Official FRFT and masked encoder]
O --> T
P --> I[Complex contextual injection]
T --> I --> D[Native decoder, ten reconstructions] --> V[Endpoint variance]
H --> R[Four historical lag matrices]
X --> K[Local current lag matrix]
P --> G[Shared time-domain filter]
G --> K
G --> R
R --> E[Top-decile self and ordered cross deviations]
K --> E
E --> S[Source-scaled endpoint score]
V --> S
```
