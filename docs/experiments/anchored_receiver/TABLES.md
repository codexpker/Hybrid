# Receiver-conditional detection from a normal reference

Raw metrics. Network entries are means with sample SD over three paired training seeds. Public and mixed panels include all 28 SMD machines; every one-event row uses the same ten eligible machines. Each machine has equal weight within seed. Fixed weights have no repeat SD. External detectors keep their archived standardization, training rights and timing. CATCH has three archived repeats where available. An endpoint becomes available at the last of the eight observations.

## Public detection — AP

| Permission               | Method                  | PSM               | SWaT              | SMD               |
|:-------------------------|:------------------------|:------------------|:------------------|:------------------|
| Official pretrained      | TimeRadar               | 0.49407           | 0.73418           | 0.44502           |
| Official pretrained      | DADA                    | 0.39664           | 0.50777           | 0.41522           |
| Official pretrained      | TimeRCD                 | 0.30321           | 0.21739           | 0.47404           |
| Normal statistics        | Level deviation         | 0.43926           | 0.74480           | 0.42206           |
| Target normal            | LEFT                    | 0.57741           | 0.54388           | 0.49928           |
| Target normal            | CATCH                   | 0.43728 ± 0.00844 | NA                | NA                |
| Target normal            | PCA                     | 0.53469           | NA                | NA                |
| Source normal statistics | Constrained persistence | 0.39170           | 0.73076           | 0.17319           |
| Source normal            | Previous receiver model | 0.36483 ± 0.01256 | 0.72332 ± 0.00368 | 0.11861 ± 0.01186 |
| Source normal            | Anchored conditional    | 0.33299 ± 0.00352 | 0.71724 ± 0.00111 | 0.15271 ± 0.00340 |

## Public detection — ROC-AUC

| Permission               | Method                  | PSM               | SWaT              | SMD               |
|:-------------------------|:------------------------|:------------------|:------------------|:------------------|
| Official pretrained      | TimeRadar               | 0.71466           | 0.83964           | 0.81190           |
| Official pretrained      | DADA                    | 0.60411           | 0.79934           | 0.85033           |
| Official pretrained      | TimeRCD                 | 0.47647           | 0.67652           | 0.85920           |
| Normal statistics        | Level deviation         | 0.65373           | 0.83160           | 0.78987           |
| Target normal            | LEFT                    | 0.77542           | 0.82067           | 0.87759           |
| Target normal            | CATCH                   | 0.64611 ± 0.00608 | NA                | NA                |
| Target normal            | PCA                     | 0.79204           | NA                | NA                |
| Source normal statistics | Constrained persistence | 0.61317           | 0.82804           | 0.76957           |
| Source normal            | Previous receiver model | 0.58524 ± 0.01135 | 0.82430 ± 0.00207 | 0.70453 ± 0.02655 |
| Source normal            | Anchored conditional    | 0.58454 ± 0.00565 | 0.82358 ± 0.00295 | 0.76875 ± 0.00165 |

## Public detection — VUS-PR

| Permission               | Method                  | PSM               | SWaT              | SMD               |
|:-------------------------|:------------------------|:------------------|:------------------|:------------------|
| Official pretrained      | TimeRadar               | 0.46238           | 0.47547           | 0.46744           |
| Official pretrained      | DADA                    | 0.44051           | 0.43490           | 0.47564           |
| Official pretrained      | TimeRCD                 | 0.34991           | 0.20888           | 0.51689           |
| Normal statistics        | Level deviation         | 0.44819           | 0.46424           | 0.42066           |
| Target normal            | LEFT                    | 0.57461           | 0.53472           | 0.54262           |
| Target normal            | CATCH                   | 0.52762 ± 0.00866 | NA                | NA                |
| Target normal            | PCA                     | 0.52924           | NA                | NA                |
| Source normal statistics | Constrained persistence | 0.37051           | 0.60620           | 0.21423           |
| Source normal            | Previous receiver model | 0.36827 ± 0.00930 | 0.63174 ± 0.00314 | 0.14832 ± 0.01180 |
| Source normal            | Anchored conditional    | 0.35263 ± 0.00278 | 0.63262 ± 0.00696 | 0.19189 ± 0.00563 |

## Public detection — VUS-ROC

| Permission               | Method                  | PSM               | SWaT              | SMD               |
|:-------------------------|:------------------------|:------------------|:------------------|:------------------|
| Official pretrained      | TimeRadar               | 0.65406           | 0.67138           | 0.86879           |
| Official pretrained      | DADA                    | 0.65121           | 0.76478           | 0.89866           |
| Official pretrained      | TimeRCD                 | 0.53235           | 0.64086           | 0.90940           |
| Normal statistics        | Level deviation         | 0.65555           | 0.64378           | 0.85445           |
| Target normal            | LEFT                    | 0.78491           | 0.80910           | 0.91732           |
| Target normal            | CATCH                   | 0.69557 ± 0.00667 | NA                | NA                |
| Target normal            | PCA                     | 0.76573           | NA                | NA                |
| Source normal statistics | Constrained persistence | 0.59628           | 0.76387           | 0.81870           |
| Source normal            | Previous receiver model | 0.59109 ± 0.01128 | 0.78397 ± 0.00405 | 0.77770 ± 0.01920 |
| Source normal            | Anchored conditional    | 0.58448 ± 0.00501 | 0.79220 ± 0.00434 | 0.82544 ± 0.00285 |

## Mixed adaptation — AP

| Permission     | Method                 | PSM               | SWaT              | SMD               |
|:---------------|:-----------------------|:------------------|:------------------|:------------------|
| Source normal  | Anchored conditional   | 0.32357 ± 0.00389 | 0.78802 ± 0.00125 | 0.16696 ± 0.00667 |
| Mixed          | Ordinary (32 target)   | 0.32502 ± 0.00407 | 0.78800 ± 0.00133 | 0.15307 ± 0.00703 |
| Mixed + source | Gaussian replay        | 0.32482 ± 0.00409 | 0.78800 ± 0.00133 | 0.15880 ± 0.00855 |
| Mixed + source | Robust replay          | 0.32435 ± 0.00367 | 0.78816 ± 0.00134 | 0.16641 ± 0.00826 |
| Mixed + source | No project pretraining | 0.39296 ± 0.00669 | 0.80353 ± 0.00167 | 0.20428 ± 0.00029 |
| Mixed + source | Previous robust replay | 0.37513 ± 0.01564 | 0.79419 ± 0.00393 | 0.13922 ± 0.01414 |

## Mixed adaptation — ROC-AUC

| Permission     | Method                 | PSM               | SWaT              | SMD               |
|:---------------|:-----------------------|:------------------|:------------------|:------------------|
| Source normal  | Anchored conditional   | 0.57467 ± 0.00593 | 0.85949 ± 0.00474 | 0.76012 ± 0.00374 |
| Mixed          | Ordinary (32 target)   | 0.57583 ± 0.00427 | 0.85946 ± 0.00485 | 0.70125 ± 0.00508 |
| Mixed + source | Gaussian replay        | 0.57623 ± 0.00417 | 0.85954 ± 0.00486 | 0.71694 ± 0.01130 |
| Mixed + source | Robust replay          | 0.57529 ± 0.00432 | 0.85969 ± 0.00484 | 0.75861 ± 0.00638 |
| Mixed + source | No project pretraining | 0.61111 ± 0.00167 | 0.86560 ± 0.00008 | 0.77107 ± 0.00014 |
| Mixed + source | Previous robust replay | 0.59594 ± 0.00784 | 0.86012 ± 0.00139 | 0.68941 ± 0.03214 |

## Mixed adaptation — VUS-PR

| Permission     | Method                 | PSM               | SWaT              | SMD               |
|:---------------|:-----------------------|:------------------|:------------------|:------------------|
| Source normal  | Anchored conditional   | 0.33853 ± 0.00236 | 0.73676 ± 0.00690 | 0.20617 ± 0.00919 |
| Mixed          | Ordinary (32 target)   | 0.33943 ± 0.00223 | 0.73614 ± 0.00778 | 0.18744 ± 0.00860 |
| Mixed + source | Gaussian replay        | 0.33948 ± 0.00222 | 0.73726 ± 0.00815 | 0.19514 ± 0.01084 |
| Mixed + source | Robust replay          | 0.33906 ± 0.00204 | 0.73792 ± 0.00818 | 0.20512 ± 0.01062 |
| Mixed + source | No project pretraining | 0.35514 ± 0.00168 | 0.71495 ± 0.00039 | 0.25573 ± 0.00067 |
| Mixed + source | Previous robust replay | 0.37453 ± 0.01083 | 0.73385 ± 0.00588 | 0.16769 ± 0.01321 |

## Mixed adaptation — VUS-ROC

| Permission     | Method                 | PSM               | SWaT              | SMD               |
|:---------------|:-----------------------|:------------------|:------------------|:------------------|
| Source normal  | Anchored conditional   | 0.57230 ± 0.00432 | 0.85207 ± 0.00628 | 0.81681 ± 0.00411 |
| Mixed          | Ordinary (32 target)   | 0.57346 ± 0.00248 | 0.85159 ± 0.00714 | 0.76597 ± 0.00337 |
| Mixed + source | Gaussian replay        | 0.57415 ± 0.00257 | 0.85287 ± 0.00731 | 0.78039 ± 0.01058 |
| Mixed + source | Robust replay          | 0.57280 ± 0.00248 | 0.85349 ± 0.00727 | 0.81566 ± 0.00532 |
| Mixed + source | No project pretraining | 0.57423 ± 0.00085 | 0.82626 ± 0.00025 | 0.81682 ± 0.00013 |
| Mixed + source | Previous robust replay | 0.59584 ± 0.00730 | 0.84634 ± 0.00735 | 0.76610 ± 0.02312 |

## One-event transfer — AP

| Permission              | Method                 | PSM               | SWaT              | SMD               |
|:------------------------|:-----------------------|:------------------|:------------------|:------------------|
| Source normal           | Anchored conditional   | 0.32357 ± 0.00389 | 0.78802 ± 0.00125 | 0.19995 ± 0.01802 |
| Mixed + source          | Robust replay          | 0.32435 ± 0.00367 | 0.78816 ± 0.00134 | 0.19939 ± 0.01955 |
| Normal support + source | Normal continuation    | 0.32517 ± 0.00420 | 0.78727 ± 0.00143 | 0.20230 ± 0.01956 |
| Event + source          | One-event F            | 0.33544 ± 0.01193 | 0.77830 ± 0.00424 | 0.22474 ± 0.02181 |
| Event + source          | No project pretraining | 0.40419 ± 0.00630 | 0.79614 ± 0.00125 | 0.29817 ± 0.00374 |
| Event + source          | Previous one-event F   | 0.38634 ± 0.01680 | 0.78176 ± 0.00207 | 0.19490 ± 0.00707 |

## One-event transfer — ROC-AUC

| Permission              | Method                 | PSM               | SWaT              | SMD               |
|:------------------------|:-----------------------|:------------------|:------------------|:------------------|
| Source normal           | Anchored conditional   | 0.57467 ± 0.00593 | 0.85949 ± 0.00474 | 0.81369 ± 0.01133 |
| Mixed + source          | Robust replay          | 0.57529 ± 0.00432 | 0.85969 ± 0.00484 | 0.81013 ± 0.01152 |
| Normal support + source | Normal continuation    | 0.57650 ± 0.00447 | 0.85739 ± 0.00423 | 0.81408 ± 0.01050 |
| Event + source          | One-event F            | 0.56881 ± 0.00868 | 0.84418 ± 0.00555 | 0.81639 ± 0.01418 |
| Event + source          | No project pretraining | 0.61240 ± 0.00359 | 0.85759 ± 0.00151 | 0.84646 ± 0.00081 |
| Event + source          | Previous one-event F   | 0.59156 ± 0.01133 | 0.84654 ± 0.00140 | 0.74294 ± 0.04052 |

## One-event transfer — VUS-PR

| Permission              | Method                 | PSM               | SWaT              | SMD               |
|:------------------------|:-----------------------|:------------------|:------------------|:------------------|
| Source normal           | Anchored conditional   | 0.33853 ± 0.00236 | 0.73676 ± 0.00690 | 0.25144 ± 0.02331 |
| Mixed + source          | Robust replay          | 0.33906 ± 0.00204 | 0.73792 ± 0.00818 | 0.25079 ± 0.02445 |
| Normal support + source | Normal continuation    | 0.33967 ± 0.00238 | 0.73369 ± 0.00852 | 0.25448 ± 0.02509 |
| Event + source          | One-event F            | 0.34405 ± 0.00646 | 0.71781 ± 0.00650 | 0.28298 ± 0.02815 |
| Event + source          | No project pretraining | 0.35553 ± 0.00104 | 0.70117 ± 0.00110 | 0.36807 ± 0.00732 |
| Event + source          | Previous one-event F   | 0.37998 ± 0.01024 | 0.71111 ± 0.01182 | 0.24301 ± 0.02063 |

## One-event transfer — VUS-ROC

| Permission              | Method                 | PSM               | SWaT              | SMD               |
|:------------------------|:-----------------------|:------------------|:------------------|:------------------|
| Source normal           | Anchored conditional   | 0.57230 ± 0.00432 | 0.85207 ± 0.00628 | 0.88334 ± 0.00838 |
| Mixed + source          | Robust replay          | 0.57280 ± 0.00248 | 0.85349 ± 0.00727 | 0.88234 ± 0.00872 |
| Normal support + source | Normal continuation    | 0.57441 ± 0.00275 | 0.84945 ± 0.00626 | 0.88398 ± 0.00860 |
| Event + source          | One-event F            | 0.56039 ± 0.00977 | 0.82682 ± 0.00660 | 0.88726 ± 0.01375 |
| Event + source          | No project pretraining | 0.56857 ± 0.00127 | 0.80978 ± 0.00123 | 0.89571 ± 0.00119 |
| Event + source          | Previous one-event F   | 0.58973 ± 0.00984 | 0.83352 ± 0.00640 | 0.82822 ± 0.02738 |

## Matched mechanism controls — AP

| Permission    | Method                | PSM               | SWaT              | SMD               |
|:--------------|:----------------------|:------------------|:------------------|:------------------|
| Source normal | Anchored conditional  | 0.33299 ± 0.00352 | 0.71724 ± 0.00111 | 0.15271 ± 0.00340 |
| Source normal | Past-only conditional | 0.33931 ± 0.00438 | 0.71804 ± 0.00481 | 0.16314 ± 0.00280 |
| Source normal | Joint Gaussian NLL    | 0.36184 ± 0.00341 | 0.72392 ± 0.00232 | 0.16765 ± 0.00916 |
| Source normal | Pure time             | 0.33913 ± 0.00941 | 0.71466 ± 0.00763 | 0.15999 ± 0.00982 |

## Matched mechanism controls — ROC-AUC

| Permission    | Method                | PSM               | SWaT              | SMD               |
|:--------------|:----------------------|:------------------|:------------------|:------------------|
| Source normal | Anchored conditional  | 0.58454 ± 0.00565 | 0.82358 ± 0.00295 | 0.76875 ± 0.00165 |
| Source normal | Past-only conditional | 0.58123 ± 0.00498 | 0.82427 ± 0.00173 | 0.77845 ± 0.00524 |
| Source normal | Joint Gaussian NLL    | 0.58873 ± 0.00232 | 0.82298 ± 0.00068 | 0.79113 ± 0.01025 |
| Source normal | Pure time             | 0.58378 ± 0.01658 | 0.82230 ± 0.00212 | 0.77175 ± 0.01157 |

## Matched mechanism controls — VUS-PR

| Permission    | Method                | PSM               | SWaT              | SMD               |
|:--------------|:----------------------|:------------------|:------------------|:------------------|
| Source normal | Anchored conditional  | 0.35263 ± 0.00278 | 0.63262 ± 0.00696 | 0.19189 ± 0.00563 |
| Source normal | Past-only conditional | 0.35450 ± 0.00263 | 0.63553 ± 0.00445 | 0.20425 ± 0.00335 |
| Source normal | Joint Gaussian NLL    | 0.36570 ± 0.00128 | 0.62996 ± 0.00212 | 0.20946 ± 0.00989 |
| Source normal | Pure time             | 0.35540 ± 0.01012 | 0.63375 ± 0.00485 | 0.20121 ± 0.01005 |

## Matched mechanism controls — VUS-ROC

| Permission    | Method                | PSM               | SWaT              | SMD               |
|:--------------|:----------------------|:------------------|:------------------|:------------------|
| Source normal | Anchored conditional  | 0.58448 ± 0.00501 | 0.79220 ± 0.00434 | 0.82544 ± 0.00285 |
| Source normal | Past-only conditional | 0.58058 ± 0.00490 | 0.79356 ± 0.00728 | 0.83417 ± 0.00643 |
| Source normal | Joint Gaussian NLL    | 0.59252 ± 0.00086 | 0.78713 ± 0.00144 | 0.84098 ± 0.00983 |
| Source normal | Pure time             | 0.58049 ± 0.01955 | 0.79697 ± 0.00559 | 0.82829 ± 0.00545 |

## Fixed archived weights, seed 2025 — AP

| Permission        | Method                            |     PSM |    SWaT |     SMD |
|:------------------|:----------------------------------|--------:|--------:|--------:|
| Source normal FIT | Mean / precision: net / net       | 0.37387 | 0.7261  | 0.1309  |
| Source normal FIT | Mean / precision: simple / simple | 0.3917  | 0.73076 | 0.17319 |
| Source normal FIT | Mean / precision: net / simple    | 0.40353 | 0.73027 | 0.18771 |
| Source normal FIT | Mean / precision: simple / net    | 0.36255 | 0.72679 | 0.10788 |

## Fixed archived weights, seed 2025 — ROC-AUC

| Permission        | Method                            |     PSM |    SWaT |     SMD |
|:------------------|:----------------------------------|--------:|--------:|--------:|
| Source normal FIT | Mean / precision: net / net       | 0.59827 | 0.82533 | 0.72833 |
| Source normal FIT | Mean / precision: simple / simple | 0.61317 | 0.82804 | 0.76957 |
| Source normal FIT | Mean / precision: net / simple    | 0.62639 | 0.82616 | 0.79335 |
| Source normal FIT | Mean / precision: simple / net    | 0.57475 | 0.82521 | 0.63836 |

## Fixed archived weights, seed 2025 — VUS-PR

| Permission        | Method                            |     PSM |    SWaT |     SMD |
|:------------------|:----------------------------------|--------:|--------:|--------:|
| Source normal FIT | Mean / precision: net / net       | 0.37738 | 0.62811 | 0.16074 |
| Source normal FIT | Mean / precision: simple / simple | 0.37051 | 0.6062  | 0.21423 |
| Source normal FIT | Mean / precision: net / simple    | 0.37797 | 0.60573 | 0.23635 |
| Source normal FIT | Mean / precision: simple / net    | 0.36703 | 0.6237  | 0.13539 |

## Fixed archived weights, seed 2025 — VUS-ROC

| Permission        | Method                            |     PSM |    SWaT |     SMD |
|:------------------|:----------------------------------|--------:|--------:|--------:|
| Source normal FIT | Mean / precision: net / net       | 0.60382 | 0.77932 | 0.7957  |
| Source normal FIT | Mean / precision: simple / simple | 0.59628 | 0.76387 | 0.8187  |
| Source normal FIT | Mean / precision: net / simple    | 0.60838 | 0.76309 | 0.83612 |
| Source normal FIT | Mean / precision: simple / net    | 0.58284 | 0.77479 | 0.7318  |

## Matched differences — AP

| Panel / cohort   | Contrast                        | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------------------|:-------------------|:-------------------|:-------------------|
| public / all     | Z minus simple/Z                | -0.05870 ± 0.00352 | -0.01352 ± 0.00111 | -0.02048 ± 0.00340 |
| public / all     | Z minus archived/Z              | -0.03184 ± 0.01038 | -0.00608 ± 0.00461 | 0.03411 ± 0.01383  |
| public / all     | Z minus history/Z               | -0.00632 ± 0.00144 | -0.00079 ± 0.00571 | -0.01043 ± 0.00176 |
| public / all     | Z minus joint/Z                 | -0.02885 ± 0.00498 | -0.00667 ± 0.00343 | -0.01494 ± 0.01188 |
| public / all     | Z minus time/Z                  | -0.00613 ± 0.00762 | 0.00258 ± 0.00873  | -0.00727 ± 0.01295 |
| query / all      | U minus endpoint/Z              | 0.00077 ± 0.00066  | 0.00014 ± 0.00010  | -0.00054 ± 0.00186 |
| query / all      | U minus endpoint/replay         | -0.00047 ± 0.00042 | 0.00016 ± 0.00001  | 0.00761 ± 0.00030  |
| query / all      | U minus endpoint/ordinary       | -0.00067 ± 0.00042 | 0.00016 ± 0.00002  | 0.01334 ± 0.00161  |
| query / all      | U minus random/U                | -0.06861 ± 0.00949 | -0.01537 ± 0.00288 | -0.03787 ± 0.00803 |
| query / eligible | F minus endpoint/Z              | 0.01187 ± 0.01403  | -0.00972 ± 0.00529 | 0.02479 ± 0.00526  |
| query / eligible | F minus endpoint/U              | 0.01109 ± 0.01434  | -0.00986 ± 0.00539 | 0.02534 ± 0.00566  |
| query / eligible | F minus endpoint/normal_support | 0.01027 ± 0.01468  | -0.00897 ± 0.00517 | 0.02244 ± 0.00674  |
| query / eligible | F minus random/F                | -0.06875 ± 0.01184 | -0.01784 ± 0.00337 | -0.07344 ± 0.02156 |

## Matched differences — ROC-AUC

| Panel / cohort   | Contrast                        | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------------------|:-------------------|:-------------------|:-------------------|
| public / all     | Z minus simple/Z                | -0.02864 ± 0.00565 | -0.00446 ± 0.00295 | -0.00082 ± 0.00165 |
| public / all     | Z minus archived/Z              | -0.00070 ± 0.01253 | -0.00072 ± 0.00501 | 0.06422 ± 0.02787  |
| public / all     | Z minus history/Z               | 0.00330 ± 0.00396  | -0.00069 ± 0.00150 | -0.00970 ± 0.00542 |
| public / all     | Z minus joint/Z                 | -0.00420 ± 0.00730 | 0.00060 ± 0.00306  | -0.02238 ± 0.01188 |
| public / all     | Z minus time/Z                  | 0.00075 ± 0.01417  | 0.00128 ± 0.00398  | -0.00300 ± 0.01322 |
| query / all      | U minus endpoint/Z              | 0.00062 ± 0.00182  | 0.00019 ± 0.00016  | -0.00151 ± 0.00491 |
| query / all      | U minus endpoint/replay         | -0.00094 ± 0.00028 | 0.00014 ± 0.00004  | 0.04167 ± 0.00513  |
| query / all      | U minus endpoint/ordinary       | -0.00053 ± 0.00053 | 0.00023 ± 0.00011  | 0.05736 ± 0.00222  |
| query / all      | U minus random/U                | -0.03582 ± 0.00553 | -0.00592 ± 0.00491 | -0.01245 ± 0.00626 |
| query / eligible | F minus endpoint/Z              | -0.00586 ± 0.00527 | -0.01531 ± 0.00738 | 0.00270 ± 0.01324  |
| query / eligible | F minus endpoint/U              | -0.00648 ± 0.00520 | -0.01550 ± 0.00754 | 0.00627 ± 0.00679  |
| query / eligible | F minus endpoint/normal_support | -0.00769 ± 0.00557 | -0.01321 ± 0.00669 | 0.00231 ± 0.00762  |
| query / eligible | F minus random/F                | -0.04359 ± 0.01201 | -0.01340 ± 0.00428 | -0.03006 ± 0.01338 |

## Matched differences — VUS-PR

| Panel / cohort   | Contrast                        | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------------------|:-------------------|:-------------------|:-------------------|
| public / all     | Z minus simple/Z                | -0.01788 ± 0.00278 | 0.02642 ± 0.00696  | -0.02233 ± 0.00563 |
| public / all     | Z minus archived/Z              | -0.01564 ± 0.00839 | 0.00088 ± 0.00671  | 0.04357 ± 0.01462  |
| public / all     | Z minus history/Z               | -0.00187 ± 0.00218 | -0.00290 ± 0.00251 | -0.01236 ± 0.00412 |
| public / all     | Z minus joint/Z                 | -0.01307 ± 0.00290 | 0.00266 ± 0.00906  | -0.01757 ± 0.01453 |
| public / all     | Z minus time/Z                  | -0.00277 ± 0.00908 | -0.00113 ± 0.00760 | -0.00932 ± 0.01518 |
| query / all      | U minus endpoint/Z              | 0.00053 ± 0.00051  | 0.00116 ± 0.00155  | -0.00105 ± 0.00169 |
| query / all      | U minus endpoint/replay         | -0.00042 ± 0.00019 | 0.00066 ± 0.00016  | 0.00999 ± 0.00067  |
| query / all      | U minus endpoint/ordinary       | -0.00037 ± 0.00019 | 0.00179 ± 0.00076  | 0.01768 ± 0.00290  |
| query / all      | U minus random/U                | -0.01608 ± 0.00336 | 0.02297 ± 0.00849  | -0.05061 ± 0.01030 |
| query / eligible | F minus endpoint/Z              | 0.00552 ± 0.00714  | -0.01895 ± 0.00713 | 0.03154 ± 0.00992  |
| query / eligible | F minus endpoint/U              | 0.00499 ± 0.00733  | -0.02011 ± 0.00722 | 0.03220 ± 0.01090  |
| query / eligible | F minus endpoint/normal_support | 0.00438 ± 0.00745  | -0.01587 ± 0.00803 | 0.02850 ± 0.01217  |
| query / eligible | F minus random/F                | -0.01148 ± 0.00572 | 0.01665 ± 0.00758  | -0.08509 ± 0.02433 |

## Matched differences — VUS-ROC

| Panel / cohort   | Contrast                        | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------------------|:-------------------|:-------------------|:-------------------|
| public / all     | Z minus simple/Z                | -0.01180 ± 0.00501 | 0.02833 ± 0.00434  | 0.00674 ± 0.00285  |
| public / all     | Z minus archived/Z              | -0.00662 ± 0.01158 | 0.00823 ± 0.00243  | 0.04773 ± 0.02108  |
| public / all     | Z minus history/Z               | 0.00390 ± 0.00606  | -0.00136 ± 0.00347 | -0.00873 ± 0.00564 |
| public / all     | Z minus joint/Z                 | -0.00804 ± 0.00452 | 0.00507 ± 0.00542  | -0.01554 ± 0.01243 |
| public / all     | Z minus time/Z                  | 0.00399 ± 0.01755  | -0.00476 ± 0.00134 | -0.00285 ± 0.00821 |
| query / all      | U minus endpoint/Z              | 0.00050 ± 0.00189  | 0.00142 ± 0.00107  | -0.00116 ± 0.00207 |
| query / all      | U minus endpoint/replay         | -0.00135 ± 0.00028 | 0.00062 ± 0.00007  | 0.03527 ± 0.00607  |
| query / all      | U minus endpoint/ordinary       | -0.00066 ± 0.00076 | 0.00190 ± 0.00033  | 0.04968 ± 0.00310  |
| query / all      | U minus random/U                | -0.00143 ± 0.00304 | 0.02723 ± 0.00717  | -0.00117 ± 0.00523 |
| query / eligible | F minus endpoint/Z              | -0.01191 ± 0.00687 | -0.02525 ± 0.00754 | 0.00392 ± 0.00578  |
| query / eligible | F minus endpoint/U              | -0.01241 ± 0.00771 | -0.02667 ± 0.00779 | 0.00492 ± 0.00513  |
| query / eligible | F minus endpoint/normal_support | -0.01402 ± 0.00796 | -0.02263 ± 0.00739 | 0.00329 ± 0.00568  |
| query / eligible | F minus random/F                | -0.00818 ± 0.01081 | 0.01704 ± 0.00783  | -0.00845 ± 0.01326 |
