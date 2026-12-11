# Unified target experiment results

Target-only normal training: 16/360. Additional fixed-support endpoints: 14/156. External endpoints: 90/90.

The three-seed contrasts below require all seeds and the entire cohort for that dataset. Device means are computed before seed dispersion. Public N and isolated QUERY are reported separately.

| domain   | panel   | contrast                             |   devices |      AP |   ROC_AUC |   VUS_PR |   VUS_ROC |
|:---------|:--------|:-------------------------------------|----------:|--------:|----------:|---------:|----------:|
| PSM      | QUERY   | A-F minus A-Z                        |         1 |  0.1176 |    0.0898 |   0.1200 |    0.0880 |
| PSM      | QUERY   | A-F minus A-normal_support           |         1 |  0.0903 |    0.0635 |   0.0928 |    0.0621 |
| PSM      | QUERY   | A-F minus A-scratch_F                |         1 |  0.0987 |    0.0396 |   0.1295 |    0.0747 |
| PSM      | QUERY   | C-F minus A-F                        |         1 | -0.0190 |   -0.0024 |  -0.0182 |   -0.0037 |
| PSM      | QUERY   | C-F minus C-Z                        |         1 |  0.0388 |    0.0401 |   0.0374 |    0.0370 |
| PSM      | QUERY   | C-F minus C-normal_support           |         1 |  0.0450 |    0.0397 |   0.0448 |    0.0364 |
| PSM      | QUERY   | C-F minus C-scratch_F                |         1 |  0.0872 |    0.0726 |   0.1246 |    0.0995 |
| PSM      | PUBLIC  | MMA N source init minus random init  |         1 | -0.0376 |   -0.0248 |  -0.0334 |   -0.0205 |
| PSM      | QUERY   | MMA N source init minus random init  |         1 | -0.0459 |   -0.0271 |  -0.0415 |   -0.0227 |
| PSM      | PUBLIC  | Ours N source init minus random init |         1 | -0.0328 |   -0.0231 |  -0.0228 |   -0.0165 |
| PSM      | QUERY   | Ours N source init minus random init |         1 | -0.0393 |   -0.0242 |  -0.0282 |   -0.0184 |

[All fixed-support pairs](fewshot_pairs.csv) · [Target-only initialization pairs](normal_init_pairs.csv) · [Seed SD](target_paired_summary.csv)
