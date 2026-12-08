Absolute metrics use [0,1]. New and strict paired results use only network seed2025; no training-seed SD is invented. SMD averages all28 device metrics equally. Device dispersion is not seed dispersion. QUERY labels are post-seal explanation only.

| domain   | context   | objective   |       AP |   ROC-AUC |   VUS-PR |   VUS-ROC |
|:---------|:----------|:------------|---------:|----------:|---------:|----------:|
| PSM      | raw       | Huber       | 0.477211 |  0.688199 | 0.536198 |  0.732957 |
| PSM      | raw       | quadratic   | 0.478542 |  0.689291 | 0.537861 |  0.734105 |
| PSM      | repair    | Huber       | 0.465641 |  0.682141 | 0.521097 |  0.725761 |
| PSM      | repair    | quadratic   | 0.477797 |  0.690302 | 0.536790 |  0.734354 |
| SWaT     | raw       | Huber       | 0.641337 |  0.849071 | 0.608501 |  0.809507 |
| SWaT     | raw       | quadratic   | 0.645863 |  0.852710 | 0.610498 |  0.813618 |
| SWaT     | repair    | Huber       | 0.662072 |  0.838518 | 0.608107 |  0.787826 |
| SWaT     | repair    | quadratic   | 0.683354 |  0.840470 | 0.619836 |  0.789173 |
