# Fixed F revision

All comparisons share the archived F QUERY axes. SMD means are over ten eligible devices.
Each paired SMD difference is computed within device before aggregation.

## PSM absolute metrics

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| History Z | 0.494804 | 0.711088 | 0.456147 | 0.633278 |
| History frozen U | 0.479989 | 0.706731 | 0.476365 | 0.672431 |
| Native F | 0.490911 | 0.709871 | 0.445992 | 0.657114 |
| History F | 0.414480 | 0.699875 | 0.405909 | 0.596017 |
| History F without project source training | 0.500383 | 0.706939 | 0.432083 | 0.594296 |
| History normal support only | 0.489766 | 0.705545 | 0.464848 | 0.653762 |
| History F, decoder-only pair gradient | 0.469868 | 0.718914 | 0.439200 | 0.650751 |
| Official-start History F, decoder-only pair gradient | 0.479933 | 0.710442 | 0.439439 | 0.648239 |

### PSM paired differences

| Comparison | AP | ROC-AUC | VUS-PR | VUS-ROC | AP W/T/L |
| --- | --- | --- | --- | --- | --- |
| History F, decoder-only pair gradient − History F | +0.055388 | +0.019039 | +0.033291 | +0.054734 | 1/0/0 |
| History F, decoder-only pair gradient − Native F | -0.021043 | +0.009043 | -0.006791 | -0.006363 | 0/0/1 |
| History F, decoder-only pair gradient − History Z | -0.024936 | +0.007826 | -0.016946 | +0.017473 | 0/0/1 |
| History F, decoder-only pair gradient − History normal support only | -0.019898 | +0.013368 | -0.025647 | -0.003011 | 0/0/1 |
| History F, decoder-only pair gradient − Official-start History F, decoder-only pair gradient | -0.010065 | +0.008472 | -0.000239 | +0.002512 | 0/0/1 |
| Official-start History F, decoder-only pair gradient − History F without project source training | -0.020450 | +0.003502 | +0.007356 | +0.053943 | 0/0/1 |
| Official-start History F, decoder-only pair gradient − Native F | -0.010978 | +0.000571 | -0.006552 | -0.008875 | 0/0/1 |

## SWaT absolute metrics

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| History Z | 0.787593 | 0.855493 | 0.563266 | 0.702569 |
| History frozen U | 0.759666 | 0.849667 | 0.612149 | 0.772340 |
| Native F | 0.785673 | 0.864714 | 0.570619 | 0.729388 |
| History F | 0.207556 | 0.682016 | 0.212370 | 0.612702 |
| History F without project source training | 0.189456 | 0.631232 | 0.193316 | 0.532711 |
| History normal support only | 0.786659 | 0.856745 | 0.573390 | 0.711603 |
| History F, decoder-only pair gradient | 0.775890 | 0.851739 | 0.549318 | 0.707864 |
| Official-start History F, decoder-only pair gradient | 0.781017 | 0.866090 | 0.573464 | 0.738612 |

### SWaT paired differences

| Comparison | AP | ROC-AUC | VUS-PR | VUS-ROC | AP W/T/L |
| --- | --- | --- | --- | --- | --- |
| History F, decoder-only pair gradient − History F | +0.568334 | +0.169722 | +0.336947 | +0.095162 | 1/0/0 |
| History F, decoder-only pair gradient − Native F | -0.009783 | -0.012976 | -0.021301 | -0.021524 | 0/0/1 |
| History F, decoder-only pair gradient − History Z | -0.011703 | -0.003754 | -0.013948 | +0.005295 | 0/0/1 |
| History F, decoder-only pair gradient − History normal support only | -0.010769 | -0.005007 | -0.024072 | -0.003740 | 0/0/1 |
| History F, decoder-only pair gradient − Official-start History F, decoder-only pair gradient | -0.005127 | -0.014352 | -0.024146 | -0.030749 | 0/0/1 |
| Official-start History F, decoder-only pair gradient − History F without project source training | +0.591561 | +0.234858 | +0.380147 | +0.205902 | 1/0/0 |
| Official-start History F, decoder-only pair gradient − Native F | -0.004657 | +0.001376 | +0.002845 | +0.009225 | 0/0/1 |

## SMD absolute metrics

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| History Z | 0.535378 | 0.798026 | 0.491838 | 0.842160 |
| History frozen U | 0.579185 | 0.839373 | 0.570898 | 0.885383 |
| Native F | 0.482435 | 0.810085 | 0.442484 | 0.822987 |
| History F | 0.390505 | 0.675853 | 0.342528 | 0.710838 |
| History F without project source training | 0.425551 | 0.729163 | 0.389340 | 0.756812 |
| History F, decoder-only pair gradient | 0.485425 | 0.787592 | 0.439467 | 0.815661 |
| Official-start History F, decoder-only pair gradient | 0.480007 | 0.800506 | 0.440018 | 0.817841 |

### SMD paired differences

| Comparison | AP | ROC-AUC | VUS-PR | VUS-ROC | AP W/T/L |
| --- | --- | --- | --- | --- | --- |
| History F, decoder-only pair gradient − History F | +0.094920 | +0.111740 | +0.096939 | +0.104823 | 9/0/1 |
| History F, decoder-only pair gradient − Native F | +0.002990 | -0.022493 | -0.003017 | -0.007326 | 6/0/4 |
| History F, decoder-only pair gradient − History Z | -0.049953 | -0.010433 | -0.052371 | -0.026499 | 3/0/7 |
| History F, decoder-only pair gradient − Official-start History F, decoder-only pair gradient | +0.005418 | -0.012913 | -0.000552 | -0.002181 | 7/0/3 |
| Official-start History F, decoder-only pair gradient − History F without project source training | +0.054456 | +0.071342 | +0.050678 | +0.061030 | 7/0/3 |
| Official-start History F, decoder-only pair gradient − Native F | -0.002428 | -0.009579 | -0.002466 | -0.005146 | 3/0/7 |

The two revised rows use the same ranking-gradient restriction.
No-project-source uses the official TimeRadar initialization and the original history-path state.
Normal-support-only is available for PSM and SWaT.
