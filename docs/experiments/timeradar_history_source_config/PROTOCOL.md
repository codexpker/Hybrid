# Fixed TimeRadar source-configuration comparison

Starting archive: [e9e01d1a566c8c5a73c1fbc1cf52950be5cd6074](https://github.com/codexpker/Hybrid/tree/e9e01d1a566c8c5a73c1fbc1cf52950be5cd6074). This is a development comparison motivated by earlier results on the same targets. It uses the existing 240- and 1,920-step budgets, seed 2025, and the checkpoints chosen by normal SOURCE SELECT.

| Source configuration | 240-step selection, Native / Full History | 1,920-step selection, Native / Full History | Target evidence |
| --- | --- | --- | --- |
| TEP + SMD | 240 / 240 | 1,920 / 1,920 | Archived PSM and SWaT |
| TEP + HAI, all SMD excluded | 240 / 240 | 1,920 / 1,880 | New PSM and SWaT scoring, archived SMD |

The eight new banks use the four TEP + HAI checkpoints on each of PSM and SWaT. The score launch requires an explicit source fold, budget, model arm and target. The pre-scoring lock binds checkpoint and plan hashes, selected step, target standardized inputs, and public and QUERY bounds. Each score shard records its input hash and model identity. Native and Full History preserve the target arrays, variable order, normal scaler, causal footprint, original masking, and sample variance at the current window's last point. No training, optimization, checkpoint selection or new threshold fitting takes place.

The PSM axes are `[611,87744)` for public and `[23115,87744)` for isolated QUERY, in test-relative coordinates. SWaT uses `[495611,944856)` and `[608634,944856)` in absolute coordinates. Full causal endpoints and the external common grid coincide for these two targets. The code verifies that the standardized QUERY input is byte-identical to the corresponding region of the public input and that all required history is inside the QUERY role. It evaluates the QUERY slice from each new public bank without an additional forward pass. The same score is available at the last point of the current window.

SMD retains all 28 machines and both original panels. For the fixed descriptive diagnostic, the complete causal public endpoint range on each machine is the parent range. The archived isolated QUERY and the remaining public endpoints form a disjoint partition. The external common public axis has a separate tail crop. AP is evaluated on each diagnostic range with positive support. Ranges with zero positive points keep their counts and an NA AP. AP ranks observations jointly within a range, so differences across the subsets cannot decompose the public AP. Formal SMD statistics stay as equal-device means.

All comparisons are within a target and its fixed evaluation scope. Changing the entire source configuration changes both source data and the sampling contract. The comparison cannot isolate an attribute of HAI. One configuration and one budget represent the same source checkpoints across targets. The existing U/F, structural ablations and fixed shift probes retain their original source identities. SMD still lacks matched structural controls.

## Rebuild

Use the existing research TimeRadar environment and put the repository's `src` directory on `PYTHONPATH`. The first command records the lock before scoring. The third and fourth commands use CPU only. The table builder reads the archived CSVs and requires no raw bank access.

```sh
python -m hybrid_tsad.timeradar_history_source_config prepare WORKSPACE OUTPUT
python scripts/run_timeradar_history_source_config.py WORKSPACE OUTPUT
python -m hybrid_tsad.timeradar_history_source_config_metrics diagnostics WORKSPACE OUTPUT
python -m hybrid_tsad.timeradar_history_source_config_metrics evaluate WORKSPACE OUTPUT
python scripts/build_timeradar_history_source_config.py OUTPUT
```

Raw score shards and logs are retained under `results/timeradar_history_source_config_v1` on the research server. The checkpoint lock and score manifest resolve paths relative to the research workspace and the run directory, respectively. The repository records full-precision metrics, score and input identities and per-device diagnostics. Original arrays, checkpoint binaries and score arrays remain access-controlled.
