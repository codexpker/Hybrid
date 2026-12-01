# Selecting cross-variable edges from strictly past relationships

On the reference implementation at 7909fe8, each pair's current-minus-history correlation is squared before ranking. The largest tenth of errors is averaged and square-rooted. A common edit can move many unrelated edges and dominate that ordering. The old reduction already removes sign. The experiment tests whether defining the measured relationships before the current window preserves a relative-delay response.

For each sample lag $\ell\in\{1,4,8\}$, let $K_1,\ldots,K_4$ be four historical correlation matrices after the existing history-conditioned filter. Compute the elementwise mean $M$ and population standard deviation $D$. Choose $k=\lceil0.1C(C-1)\rceil$ ordered off-diagonal entries with the largest quality $q_{cd}=|M_{cd}|-D_{cd}$. PyTorch top-k uses the record's fixed channel order; a tie at the cutoff does not increase $k$. With selected set $I_\ell$, the cross coordinate is

$$
r_\ell=\sqrt{10^{-8}+k^{-1}\sum_{(c,d)\in I_\ell}(K_{\mathrm{current},cd}-M_{cd})^2}.
$$

Self-lag keeps the original current-error ranking. The discrete selection receives no straight-through gradient. The selected correlations, historical reference and learned filter remain differentiable. The deployable code receives numerical windows only; generating-pair identities are confined to the simulation evaluator.

The seven coordinate scales are recomputed from the same 64 initial normal source windows. The official-start calibration, 240-step TEP＋HAI source plan, source SELECT rule, score, support, target scaling and six-parameter adaptation contract follow the [original definition](../unified_lag/CONTRACT.md). One revised source is fitted. For the fixed-weight diagnostic the original selected checkpoint is read using the new rule and new common calibration. Compare old → replaced → refitted on the same records. The second contrast covers parameter learning and source checkpoint selection under that rule. Normal support, official-start F and native controls retain their original identities.

[Development findings](RESULTS.md) · [Complete four-metric comparisons](TABLES.md) · [Measured costs](cost.json)

## Measurements

The original 32 records per width and the original edit bank serve as development diagnostics. The fresh bank is fixed in `simulation_plan.json`: widths 25 and 31, generating delays of 1, 4 or 8 samples, and 16 new independent record seeds in each cell. Within each record every edit shares the same clean series. The shift and pulse controls match energy, and common shifts use the original time-varying envelope. Even a coordinated tapered edit can change correlations. Report edit versus clean and edit versus its matched control separately, including weak and alternating changes. The same records are paired across model states. Fresh simulation seeds do not repeat source or target training.

Public and isolated QUERY endpoints have separate denominators. Component readings are descriptive; all operational Z/U/F endpoints retain the combined source-scaled score. For F, gradients are differentiated with respect to the six unconstrained optimizer coordinates, with the same parameterization as the original trainer. Location, quadratic regularization and weighted ranking use the fixed 240-step support plan; diagnostics are evaluated at the initial and fitted F states. Their norms refer to the average support objective, not the sum of minibatch gradient norms.

## Reproduction and resources

Use the same author workspace, dataset access and environment as the [previous run](../unified_lag/REPRODUCTION.md). Overlay the changed source files on that runtime in a separate directory. Run:

```bash
python scripts/run_unified_lag_edge.py WORKSPACE ORIGINAL_RUN NEW_RUN
```

The original compatible native endpoints and score banks are reused. V and self coordinates from the unchanged fitted and initial states are reusable. Cross coordinates are recomputed from the numerical histories and inputs. The refitted model requires new forward passes for every changed feature bank. At launch the four A40s were idle and no old SMD expansion was running. The preceding development used 7.2614 A40 process-hours of the registered 24. Based on the earlier shard times the new package schedules about 0.57 million full forwards including source/replay features, approximately 3–4 additional A40 process-hours plus CPU evaluation. Weight, donor and dense bank access remain subject to the original data permissions.
