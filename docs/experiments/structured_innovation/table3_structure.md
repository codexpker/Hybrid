| domain   | model        |   entities |   seeds | intervention                                                       | AP              | ROC_AUC         | VUS_PR          | VUS_ROC         |
|:---------|:-------------|-----------:|--------:|:-------------------------------------------------------------------|:----------------|:----------------|:----------------|:----------------|
| PSM      | NLL          |          1 |       3 | same selected weights, joint NLL readout                           | 0.3178 ± 0.0002 | 0.5737 ± 0.0006 | 0.3486 ± 0.0002 | 0.6094 ± 0.0006 |
| PSM      | Z            |          1 |       3 | source-selected normal fit, adaptive precision and bounded test    | 0.3651 ± 0.0069 | 0.6098 ± 0.0078 | 0.3790 ± 0.0065 | 0.6201 ± 0.0085 |
| PSM      | fourier      |          1 |       3 | matched normal-source fit, fixed Fourier precision direction       | 0.3630 ± 0.0066 | 0.6074 ± 0.0074 | 0.3770 ± 0.0062 | 0.6176 ± 0.0085 |
| PSM      | initial      |          1 |       3 | same protected parent, analytic propagation before new corrections | 0.3549 ± 0.0059 | 0.5965 ± 0.0043 | 0.3674 ± 0.0047 | 0.5954 ± 0.0070 |
| PSM      | parent_edges |          1 |       3 | matched normal-source fit, inherited propagation only              | 0.3631 ± 0.0058 | 0.6010 ± 0.0056 | 0.3699 ± 0.0048 | 0.6000 ± 0.0072 |
| PSM      | time         |          1 |       3 | matched normal-source fit, fixed time precision direction          | 0.3653 ± 0.0089 | 0.6110 ± 0.0093 | 0.3799 ± 0.0084 | 0.6193 ± 0.0106 |
| SMD      | NLL          |         28 |       3 | same selected weights, joint NLL readout                           | 0.1096 ± 0.0007 | 0.7058 ± 0.0032 | 0.1330 ± 0.0012 | 0.7731 ± 0.0024 |
| SMD      | Z            |         28 |       3 | source-selected normal fit, adaptive precision and bounded test    | 0.1584 ± 0.0213 | 0.6646 ± 0.0150 | 0.1409 ± 0.0122 | 0.7456 ± 0.0123 |
| SMD      | fourier      |         28 |       3 | matched normal-source fit, fixed Fourier precision direction       | 0.1535 ± 0.0212 | 0.6548 ± 0.0155 | 0.1363 ± 0.0119 | 0.7376 ± 0.0126 |
| SMD      | initial      |         28 |       3 | same protected parent, analytic propagation before new corrections | 0.1558 ± 0.0102 | 0.6732 ± 0.0098 | 0.1375 ± 0.0039 | 0.7416 ± 0.0057 |
| SMD      | parent_edges |         28 |       3 | matched normal-source fit, inherited propagation only              | 0.1803 ± 0.0098 | 0.6985 ± 0.0104 | 0.1452 ± 0.0043 | 0.7482 ± 0.0065 |
| SMD      | time         |         28 |       3 | matched normal-source fit, fixed time precision direction          | 0.1552 ± 0.0196 | 0.6642 ± 0.0151 | 0.1346 ± 0.0096 | 0.7397 ± 0.0131 |
| SWaT     | NLL          |          1 |       3 | same selected weights, joint NLL readout                           | 0.1532 ± 0.0004 | 0.4492 ± 0.0029 | 0.1521 ± 0.0004 | 0.4476 ± 0.0029 |
| SWaT     | Z            |          1 |       3 | source-selected normal fit, adaptive precision and bounded test    | 0.7084 ± 0.0036 | 0.8132 ± 0.0041 | 0.5602 ± 0.0156 | 0.7783 ± 0.0156 |
| SWaT     | fourier      |          1 |       3 | matched normal-source fit, fixed Fourier precision direction       | 0.7081 ± 0.0039 | 0.8129 ± 0.0043 | 0.5605 ± 0.0145 | 0.7786 ± 0.0149 |
| SWaT     | initial      |          1 |       3 | same protected parent, analytic propagation before new corrections | 0.6944 ± 0.0208 | 0.8069 ± 0.0032 | 0.5159 ± 0.0215 | 0.7316 ± 0.0339 |
| SWaT     | parent_edges |          1 |       3 | matched normal-source fit, inherited propagation only              | 0.7271 ± 0.0063 | 0.8128 ± 0.0034 | 0.4482 ± 0.0171 | 0.6332 ± 0.0302 |
| SWaT     | time         |          1 |       3 | matched normal-source fit, fixed time precision direction          | 0.7081 ± 0.0067 | 0.8143 ± 0.0051 | 0.5574 ± 0.0222 | 0.7770 ± 0.0209 |
