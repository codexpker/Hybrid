# Unified target experiment results

Target-only normal training: 360/360. Additional fixed-support endpoints: 156/156. External endpoints: 90/90.

The three-seed contrasts below require all seeds and the entire cohort for that dataset. Device means are computed before seed dispersion. Public N and isolated QUERY are reported separately.

| domain   | panel   | contrast                             |   devices |      AP |   ROC_AUC |   VUS_PR |   VUS_ROC |
|:---------|:--------|:-------------------------------------|----------:|--------:|----------:|---------:|----------:|
| PSM      | QUERY   | A-F minus A-Z                        |         1 |  0.1176 |    0.0898 |   0.1200 |    0.0880 |
| SMD      | QUERY   | A-F minus A-Z                        |        10 | -0.0081 |    0.0034 |  -0.0362 |   -0.0103 |
| SWaT     | QUERY   | A-F minus A-Z                        |         1 | -0.0087 |   -0.0198 |  -0.1267 |   -0.1114 |
| PSM      | QUERY   | A-F minus A-normal_support           |         1 |  0.0903 |    0.0635 |   0.0928 |    0.0621 |
| SMD      | QUERY   | A-F minus A-normal_support           |        10 | -0.0052 |    0.0028 |  -0.0320 |   -0.0091 |
| SWaT     | QUERY   | A-F minus A-normal_support           |         1 | -0.0071 |   -0.0101 |  -0.1054 |   -0.0649 |
| PSM      | QUERY   | A-F minus A-scratch_F                |         1 |  0.0987 |    0.0396 |   0.1295 |    0.0747 |
| SMD      | QUERY   | A-F minus A-scratch_F                |        10 |  0.0177 |    0.0030 |   0.0202 |    0.0087 |
| SWaT     | QUERY   | A-F minus A-scratch_F                |         1 | -0.0110 |   -0.0123 |  -0.0116 |   -0.0085 |
| PSM      | QUERY   | C-F minus A-F                        |         1 | -0.0190 |   -0.0024 |  -0.0182 |   -0.0037 |
| SMD      | QUERY   | C-F minus A-F                        |        10 |  0.0499 |    0.0160 |   0.0891 |    0.0180 |
| SWaT     | QUERY   | C-F minus A-F                        |         1 | -0.0020 |    0.0068 |   0.0583 |    0.0303 |
| PSM      | QUERY   | C-F minus C-Z                        |         1 |  0.0388 |    0.0401 |   0.0374 |    0.0370 |
| SMD      | QUERY   | C-F minus C-Z                        |        10 |  0.0240 |    0.0304 |   0.0200 |    0.0087 |
| SWaT     | QUERY   | C-F minus C-Z                        |         1 | -0.0094 |   -0.0153 |  -0.0471 |   -0.0447 |
| PSM      | QUERY   | C-F minus C-normal_support           |         1 |  0.0450 |    0.0397 |   0.0448 |    0.0364 |
| SMD      | QUERY   | C-F minus C-normal_support           |        10 |  0.0237 |    0.0121 |   0.0169 |    0.0002 |
| SWaT     | QUERY   | C-F minus C-normal_support           |         1 | -0.0091 |   -0.0087 |  -0.0062 |   -0.0087 |
| PSM      | QUERY   | C-F minus C-scratch_F                |         1 |  0.0872 |    0.0726 |   0.1246 |    0.0995 |
| SMD      | QUERY   | C-F minus C-scratch_F                |        10 |  0.0564 |    0.0210 |   0.0878 |    0.0242 |
| SWaT     | QUERY   | C-F minus C-scratch_F                |         1 | -0.0302 |   -0.0255 |  -0.0078 |   -0.0404 |
| PSM      | PUBLIC  | MMA N source init minus random init  |         1 | -0.0376 |   -0.0248 |  -0.0334 |   -0.0205 |
| SMD      | PUBLIC  | MMA N source init minus random init  |        28 |  0.0131 |    0.0135 |   0.0251 |    0.0127 |
| SWaT     | PUBLIC  | MMA N source init minus random init  |         1 | -0.0215 |   -0.0172 |   0.0202 |    0.0165 |
| PSM      | QUERY   | MMA N source init minus random init  |         1 | -0.0459 |   -0.0271 |  -0.0415 |   -0.0227 |
| SMD      | QUERY   | MMA N source init minus random init  |        28 |  0.0100 |    0.0085 |   0.0225 |    0.0089 |
| SWaT     | QUERY   | MMA N source init minus random init  |         1 | -0.0252 |   -0.0250 |   0.0041 |   -0.0155 |
| PSM      | PUBLIC  | Ours N source init minus random init |         1 | -0.0328 |   -0.0231 |  -0.0228 |   -0.0165 |
| SMD      | PUBLIC  | Ours N source init minus random init |        28 |  0.0183 |    0.0172 |   0.0286 |    0.0128 |
| SWaT     | PUBLIC  | Ours N source init minus random init |         1 | -0.0231 |   -0.0164 |   0.0079 |    0.0005 |
| PSM      | QUERY   | Ours N source init minus random init |         1 | -0.0393 |   -0.0242 |  -0.0282 |   -0.0184 |
| SMD      | QUERY   | Ours N source init minus random init |        28 |  0.0139 |    0.0108 |   0.0208 |    0.0086 |
| SWaT     | QUERY   | Ours N source init minus random init |         1 | -0.0269 |   -0.0224 |  -0.0026 |   -0.0270 |

[All fixed-support pairs](fewshot_pairs.csv) · [Target-only initialization pairs](normal_init_pairs.csv) · [Seed SD](target_paired_summary.csv)
