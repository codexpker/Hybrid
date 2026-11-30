# Formal package reproduction

Use the numerical data workspace, official TimeRadar dependency and environment described in the [development instructions](../timeradar_history_deviation/REPRODUCTION.md). The [fixed algorithm](../timeradar_history_deviation/PROTOCOL.md) applies to each fold. The source sampler names the fold explicitly. The SMD contract checks the TEP/HAI raw identities, all standardized records, existing 240-step plan, target scaler, and isolation of the U, F and QUERY numerical footprints. Target support eligibility is read from the archived list. SMD numerical observations never enter the TEP/HAI source pool.

With the checkout's src directory on PYTHONPATH, define WORKSPACE as the existing research data root, OUT as a new results directory and DEV as the sealed a8f1572 development directory containing its feature banks. Run:

```bash
python scripts/run_history_formal.py "$WORKSPACE" "$OUT"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m hybrid_tsad.timeradar_history_formal_eval "$WORKSPACE" "$OUT" "$DEV" --workers 8
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python scripts/check_formal_weak.py "$WORKSPACE" "$OUT" "$DEV"
```

In the archived run the CPU evaluation and the small GPU probe ran concurrently after the extraction queue. Fit/readout selection uses source SELECT. Target metric updates read only the gathered numerical support or replay slots. The SMD public features include all legal endpoints through the final observation. The evaluator applies the archived public common-axis tail cut; isolated QUERY retains its own complete legal range. Normal source calibration retains all 64 original sampling positions including multiplicities. Overlapping replay keys reference the calibration feature before assembling the replay plan.

The private run keeps source weights, fitted logits, source curves, feature shards and indexed score banks. Each device's score bank carries endpoint indices and earliest historical use. After sealing scores, the evaluator reads the existing authorized labels and applies the pinned four metrics; VUS uses the existing implementation (windowSize=100, thre=250). Rebuild the paper tables from the shareable CSVs:

```bash
python scripts/build_history_formal_tables.py docs/experiments/timeradar_history_formal
```

The method rows report equal-device means. Each F comparison is recomputed on the eligible ten; missing support is flagged in eligibility.csv. In paired_summary.csv, sample SD describes the spread across devices. A device represents one member of the evaluation population, and all model training uses project seed 2025. The controlled H1 probe uses all four predefined dose-duration combinations in each of four backgrounds per domain. Its descriptive AUC pools the per-case event-interval mean scores; trajectories with the same background share inputs. The original relative/common-shift evidence remains at its [source panel](../timeradar_history_deviation/probe_metrics.csv).
