# Unified target experiment results

Target-only normal training: 127/360. Additional fixed-support endpoints: 85/156. External endpoints: 90/90.

The three-seed contrasts below require all seeds and the entire cohort for that dataset. Device means are computed before seed dispersion. Public N and isolated QUERY are reported separately.

| domain   | panel   | contrast                             |   devices |      AP |   ROC_AUC |   VUS_PR |   VUS_ROC |
|:---------|:--------|:-------------------------------------|----------:|--------:|----------:|---------:|----------:|
| PSM      | QUERY   | A-F minus A-Z                        |         1 |  0.1176 |    0.0898 |   0.1200 |    0.0880 |
| SWaT     | QUERY   | A-F minus A-Z                        |         1 | -0.0087 |   -0.0198 |  -0.1267 |   -0.1114 |
| PSM      | QUERY   | A-F minus A-normal_support           |         1 |  0.0903 |    0.0635 |   0.0928 |    0.0621 |
| SWaT     | QUERY   | A-F minus A-normal_support           |         1 | -0.0071 |   -0.0101 |  -0.1054 |   -0.0649 |
| PSM      | QUERY   | A-F minus A-scratch_F                |         1 |  0.0987 |    0.0396 |   0.1295 |    0.0747 |
| SWaT     | QUERY   | A-F minus A-scratch_F                |         1 | -0.0110 |   -0.0123 |  -0.0116 |   -0.0085 |
| PSM      | QUERY   | C-F minus A-F                        |         1 | -0.0190 |   -0.0024 |  -0.0182 |   -0.0037 |
| SWaT     | QUERY   | C-F minus A-F                        |         1 | -0.0020 |    0.0068 |   0.0583 |    0.0303 |
| PSM      | QUERY   | C-F minus C-Z                        |         1 |  0.0388 |    0.0401 |   0.0374 |    0.0370 |
| SWaT     | QUERY   | C-F minus C-Z                        |         1 | -0.0094 |   -0.0153 |  -0.0471 |   -0.0447 |
| PSM      | QUERY   | C-F minus C-normal_support           |         1 |  0.0450 |    0.0397 |   0.0448 |    0.0364 |
| SWaT     | QUERY   | C-F minus C-normal_support           |         1 | -0.0091 |   -0.0087 |  -0.0062 |   -0.0087 |
| PSM      | QUERY   | C-F minus C-scratch_F                |         1 |  0.0872 |    0.0726 |   0.1246 |    0.0995 |
| SWaT     | QUERY   | C-F minus C-scratch_F                |         1 | -0.0302 |   -0.0255 |  -0.0078 |   -0.0404 |
| PSM      | PUBLIC  | MMA N source init minus random init  |         1 | -0.0376 |   -0.0248 |  -0.0334 |   -0.0205 |
| SWaT     | PUBLIC  | MMA N source init minus random init  |         1 | -0.0215 |   -0.0172 |   0.0202 |    0.0165 |
| PSM      | QUERY   | MMA N source init minus random init  |         1 | -0.0459 |   -0.0271 |  -0.0415 |   -0.0227 |
| SWaT     | QUERY   | MMA N source init minus random init  |         1 | -0.0252 |   -0.0250 |   0.0041 |   -0.0155 |
| PSM      | PUBLIC  | Ours N source init minus random init |         1 | -0.0328 |   -0.0231 |  -0.0228 |   -0.0165 |
| SWaT     | PUBLIC  | Ours N source init minus random init |         1 | -0.0231 |   -0.0164 |   0.0079 |    0.0005 |
| PSM      | QUERY   | Ours N source init minus random init |         1 | -0.0393 |   -0.0242 |  -0.0282 |   -0.0184 |
| SWaT     | QUERY   | Ours N source init minus random init |         1 | -0.0269 |   -0.0224 |  -0.0026 |   -0.0270 |

[All fixed-support pairs](fewshot_pairs.csv) · [Target-only initialization pairs](normal_init_pairs.csv) · [Seed SD](target_paired_summary.csv)
