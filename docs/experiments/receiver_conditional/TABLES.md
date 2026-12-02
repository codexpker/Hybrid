# Receiver-conditional detection

Entries are mean ± sample SD across three network training seeds after equal machine averaging. Fixed or single archived controls have no repeat SD. Public and QUERY panels are separate. The one-event cohort uses the same ten SMD machines for Z/U/F; public and mixed panels use all 28. Endpoints are available only once the final block observation is present. External methods retain their own training and temporal permissions.

## Public common points — AP

| Training permission    | Detector                | PSM               | SWaT              | SMD               |
|:-----------------------|:------------------------|:------------------|:------------------|:------------------|
| Pretrained             | TimeRadar               | 0.49407           | 0.73418           | 0.44502           |
| Pretrained             | DADA                    | 0.39664           | 0.50777           | 0.41522           |
| Pretrained             | TimeRCD                 | 0.30321           | 0.21739           | 0.47404           |
| Normal statistics      | Level deviation         | 0.43926           | 0.74480           | 0.42206           |
| Target normal          | LEFT                    | 0.57741           | 0.54388           | 0.49928           |
| Target normal          | CATCH                   | 0.43728 ± 0.00844 | NA                | NA                |
| Target normal          | PCA                     | 0.53469           | NA                | NA                |
| Normal source          | Constrained persistence | 0.39170           | 0.73076           | 0.17319           |
| Normal source          | Previous model          | 0.36285 ± 0.01138 | 0.72227 ± 0.00118 | 0.10214 ± 0.00319 |
| Normal source          | Endpoint conditional    | 0.36483 ± 0.01256 | 0.72332 ± 0.00368 | 0.11861 ± 0.01186 |
| Target normal          | Constrained persistence | 0.42976           | 0.71857           | 0.18912           |
| Source + target normal | Previous model          | 0.39699 ± 0.00264 | 0.70350 ± 0.03216 | 0.13696 ± 0.00372 |
| Target normal          | Endpoint from scratch   | 0.41158 ± 0.00417 | 0.72121 ± 0.00144 | 0.12212 ± 0.00366 |
| Source + target normal | Endpoint conditional    | 0.40832 ± 0.01059 | 0.70825 ± 0.00675 | 0.13682 ± 0.02025 |

## Public common points — ROC_AUC

| Training permission    | Detector                | PSM               | SWaT              | SMD               |
|:-----------------------|:------------------------|:------------------|:------------------|:------------------|
| Pretrained             | TimeRadar               | 0.71466           | 0.83964           | 0.81190           |
| Pretrained             | DADA                    | 0.60411           | 0.79934           | 0.85033           |
| Pretrained             | TimeRCD                 | 0.47647           | 0.67652           | 0.85920           |
| Normal statistics      | Level deviation         | 0.65373           | 0.83160           | 0.78987           |
| Target normal          | LEFT                    | 0.77542           | 0.82067           | 0.87759           |
| Target normal          | CATCH                   | 0.64611 ± 0.00608 | NA                | NA                |
| Target normal          | PCA                     | 0.79204           | NA                | NA                |
| Normal source          | Constrained persistence | 0.61317           | 0.82804           | 0.76957           |
| Normal source          | Previous model          | 0.58523 ± 0.00594 | 0.82336 ± 0.00160 | 0.64705 ± 0.00885 |
| Normal source          | Endpoint conditional    | 0.58524 ± 0.01135 | 0.82430 ± 0.00207 | 0.70453 ± 0.02655 |
| Target normal          | Constrained persistence | 0.61552           | 0.81746           | 0.74386           |
| Source + target normal | Previous model          | 0.59800 ± 0.00424 | 0.82314 ± 0.00373 | 0.63551 ± 0.01106 |
| Target normal          | Endpoint from scratch   | 0.61573 ± 0.00104 | 0.82131 ± 0.00118 | 0.63867 ± 0.00506 |
| Source + target normal | Endpoint conditional    | 0.60317 ± 0.00971 | 0.82249 ± 0.00045 | 0.65201 ± 0.02223 |

## Public common points — VUS_PR

| Training permission    | Detector                | PSM               | SWaT              | SMD               |
|:-----------------------|:------------------------|:------------------|:------------------|:------------------|
| Pretrained             | TimeRadar               | 0.46238           | 0.47547           | 0.46744           |
| Pretrained             | DADA                    | 0.44051           | 0.43490           | 0.47564           |
| Pretrained             | TimeRCD                 | 0.34991           | 0.20888           | 0.51689           |
| Normal statistics      | Level deviation         | 0.44819           | 0.46424           | 0.42066           |
| Target normal          | LEFT                    | 0.57461           | 0.53472           | 0.54262           |
| Target normal          | CATCH                   | 0.52762 ± 0.00866 | NA                | NA                |
| Target normal          | PCA                     | 0.52924           | NA                | NA                |
| Normal source          | Constrained persistence | 0.37051           | 0.60620           | 0.21423           |
| Normal source          | Previous model          | 0.36315 ± 0.00527 | 0.62857 ± 0.00398 | 0.13066 ± 0.00490 |
| Normal source          | Endpoint conditional    | 0.36827 ± 0.00930 | 0.63174 ± 0.00314 | 0.14832 ± 0.01180 |
| Target normal          | Constrained persistence | 0.39829           | 0.54345           | 0.21056           |
| Source + target normal | Previous model          | 0.41238 ± 0.00346 | 0.62383 ± 0.00575 | 0.15575 ± 0.00331 |
| Target normal          | Endpoint from scratch   | 0.42499 ± 0.00352 | 0.62491 ± 0.00351 | 0.14588 ± 0.00317 |
| Source + target normal | Endpoint conditional    | 0.42998 ± 0.01078 | 0.63670 ± 0.00083 | 0.16128 ± 0.01909 |

## Public common points — VUS_ROC

| Training permission    | Detector                | PSM               | SWaT              | SMD               |
|:-----------------------|:------------------------|:------------------|:------------------|:------------------|
| Pretrained             | TimeRadar               | 0.65406           | 0.67138           | 0.86879           |
| Pretrained             | DADA                    | 0.65121           | 0.76478           | 0.89866           |
| Pretrained             | TimeRCD                 | 0.53235           | 0.64086           | 0.90940           |
| Normal statistics      | Level deviation         | 0.65555           | 0.64378           | 0.85445           |
| Target normal          | LEFT                    | 0.78491           | 0.80910           | 0.91732           |
| Target normal          | CATCH                   | 0.69557 ± 0.00667 | NA                | NA                |
| Target normal          | PCA                     | 0.76573           | NA                | NA                |
| Normal source          | Constrained persistence | 0.59628           | 0.76387           | 0.81870           |
| Normal source          | Previous model          | 0.58876 ± 0.00420 | 0.78315 ± 0.00532 | 0.73553 ± 0.00757 |
| Normal source          | Endpoint conditional    | 0.59109 ± 0.01128 | 0.78397 ± 0.00405 | 0.77770 ± 0.01920 |
| Target normal          | Constrained persistence | 0.61181           | 0.71729           | 0.80327           |
| Source + target normal | Previous model          | 0.62357 ± 0.00625 | 0.78556 ± 0.00855 | 0.72194 ± 0.00785 |
| Target normal          | Endpoint from scratch   | 0.63699 ± 0.00128 | 0.77814 ± 0.00555 | 0.71242 ± 0.00213 |
| Source + target normal | Endpoint conditional    | 0.63119 ± 0.01027 | 0.79467 ± 0.00173 | 0.72992 ± 0.02145 |

## Mixed learning; all eligible numerical streams — AP

| Training permission   | Detector                         | PSM               | SWaT              | SMD               |
|:----------------------|:---------------------------------|:------------------|:------------------|:------------------|
| Normal source         | Endpoint conditional             | 0.37492 ± 0.01625 | 0.79404 ± 0.00400 | 0.13746 ± 0.01452 |
| Mixed                 | Ordinary, 32 target slots        | 0.37444 ± 0.01568 | 0.79414 ± 0.00395 | 0.13628 ± 0.01475 |
| Mixed                 | Ordinary, 16 shared target slots | 0.37467 ± 0.01597 | 0.79409 ± 0.00398 | 0.13665 ± 0.01483 |
| Mixed + source        | Gaussian replay                  | 0.37504 ± 0.01573 | 0.79418 ± 0.00391 | 0.13880 ± 0.01530 |
| Mixed + source        | Robust replay                    | 0.37513 ± 0.01564 | 0.79419 ± 0.00393 | 0.13922 ± 0.01414 |
| Mixed + source        | No project network pretraining   | 0.40884 ± 0.00160 | 0.80492 ± 0.00410 | 0.12481 ± 0.00066 |
| Mixed + source        | Archived 12-coefficient update   | 0.37181 ± 0.01466 | 0.79237 ± 0.00144 | 0.11747 ± 0.00349 |

## Mixed learning; all eligible numerical streams — ROC_AUC

| Training permission   | Detector                         | PSM               | SWaT              | SMD               |
|:----------------------|:---------------------------------|:------------------|:------------------|:------------------|
| Normal source         | Endpoint conditional             | 0.59583 ± 0.00827 | 0.85994 ± 0.00152 | 0.68861 ± 0.03381 |
| Mixed                 | Ordinary, 32 target slots        | 0.59604 ± 0.00835 | 0.86006 ± 0.00142 | 0.67155 ± 0.03275 |
| Mixed                 | Ordinary, 16 shared target slots | 0.59613 ± 0.00851 | 0.85999 ± 0.00148 | 0.67183 ± 0.03342 |
| Mixed + source        | Gaussian replay                  | 0.59604 ± 0.00781 | 0.86011 ± 0.00137 | 0.68268 ± 0.03469 |
| Mixed + source        | Robust replay                    | 0.59594 ± 0.00784 | 0.86012 ± 0.00139 | 0.68941 ± 0.03214 |
| Mixed + source        | No project network pretraining   | 0.60257 ± 0.00063 | 0.86622 ± 0.00009 | 0.62959 ± 0.00050 |
| Mixed + source        | Archived 12-coefficient update   | 0.59883 ± 0.00435 | 0.85777 ± 0.00186 | 0.62677 ± 0.01104 |

## Mixed learning; all eligible numerical streams — VUS_PR

| Training permission   | Detector                         | PSM               | SWaT              | SMD               |
|:----------------------|:---------------------------------|:------------------|:------------------|:------------------|
| Normal source         | Endpoint conditional             | 0.37429 ± 0.01127 | 0.73222 ± 0.00552 | 0.16600 ± 0.01366 |
| Mixed                 | Ordinary, 32 target slots        | 0.37416 ± 0.01082 | 0.73328 ± 0.00633 | 0.16369 ± 0.01431 |
| Mixed                 | Ordinary, 16 shared target slots | 0.37435 ± 0.01110 | 0.73282 ± 0.00637 | 0.16406 ± 0.01470 |
| Mixed + source        | Gaussian replay                  | 0.37457 ± 0.01090 | 0.73349 ± 0.00582 | 0.16615 ± 0.01516 |
| Mixed + source        | Robust replay                    | 0.37453 ± 0.01083 | 0.73385 ± 0.00588 | 0.16769 ± 0.01321 |
| Mixed + source        | No project network pretraining   | 0.35702 ± 0.00065 | 0.71632 ± 0.00079 | 0.15917 ± 0.00068 |
| Mixed + source        | Archived 12-coefficient update   | 0.36582 ± 0.00819 | 0.72765 ± 0.00990 | 0.14487 ± 0.00512 |

## Mixed learning; all eligible numerical streams — VUS_ROC

| Training permission   | Detector                         | PSM               | SWaT              | SMD               |
|:----------------------|:---------------------------------|:------------------|:------------------|:------------------|
| Normal source         | Endpoint conditional             | 0.59565 ± 0.00759 | 0.84585 ± 0.00698 | 0.76521 ± 0.02452 |
| Mixed                 | Ordinary, 32 target slots        | 0.59624 ± 0.00784 | 0.84613 ± 0.00755 | 0.75107 ± 0.02413 |
| Mixed                 | Ordinary, 16 shared target slots | 0.59628 ± 0.00796 | 0.84597 ± 0.00746 | 0.75122 ± 0.02493 |
| Mixed + source        | Gaussian replay                  | 0.59611 ± 0.00732 | 0.84632 ± 0.00730 | 0.76053 ± 0.02488 |
| Mixed + source        | Robust replay                    | 0.59584 ± 0.00730 | 0.84634 ± 0.00735 | 0.76610 ± 0.02312 |
| Mixed + source        | No project network pretraining   | 0.56606 ± 0.00094 | 0.82659 ± 0.00034 | 0.71250 ± 0.00055 |
| Mixed + source        | Archived 12-coefficient update   | 0.59218 ± 0.00390 | 0.83914 ± 0.00883 | 0.71776 ± 0.00934 |

## Matched one-event cohort — AP

| Training permission     | Detector                       | PSM               | SWaT              | SMD               |
|:------------------------|:-------------------------------|:------------------|:------------------|:------------------|
| Normal source           | Endpoint conditional           | 0.37492 ± 0.01625 | 0.79404 ± 0.00400 | 0.16767 ± 0.01990 |
| Mixed + source          | Robust replay                  | 0.37513 ± 0.01564 | 0.79419 ± 0.00393 | 0.16912 ± 0.01989 |
| One event + source      | Event-ranked decoder           | 0.38634 ± 0.01680 | 0.78176 ± 0.00207 | 0.19490 ± 0.00707 |
| Normal support + source | No event ranking               | 0.37527 ± 0.01579 | 0.79413 ± 0.00391 | 0.16999 ± 0.01961 |
| One event + source      | No project network pretraining | 0.40970 ± 0.00645 | 0.79834 ± 0.00483 | 0.20619 ± 0.00641 |
| One event + source      | Archived 12-coefficient update | 0.37185 ± 0.01461 | 0.79190 ± 0.00153 | 0.14195 ± 0.00625 |

## Matched one-event cohort — ROC_AUC

| Training permission     | Detector                       | PSM               | SWaT              | SMD               |
|:------------------------|:-------------------------------|:------------------|:------------------|:------------------|
| Normal source           | Endpoint conditional           | 0.59583 ± 0.00827 | 0.85994 ± 0.00152 | 0.72303 ± 0.03737 |
| Mixed + source          | Robust replay                  | 0.59594 ± 0.00784 | 0.86012 ± 0.00139 | 0.72120 ± 0.03801 |
| One event + source      | Event-ranked decoder           | 0.59156 ± 0.01133 | 0.84654 ± 0.00140 | 0.74294 ± 0.04052 |
| Normal support + source | No event ranking               | 0.59627 ± 0.00806 | 0.86005 ± 0.00142 | 0.72352 ± 0.03927 |
| One event + source      | No project network pretraining | 0.59944 ± 0.00213 | 0.85896 ± 0.00159 | 0.69661 ± 0.00915 |
| One event + source      | Archived 12-coefficient update | 0.59878 ± 0.00438 | 0.85729 ± 0.00231 | 0.66267 ± 0.01721 |

## Matched one-event cohort — VUS_PR

| Training permission     | Detector                       | PSM               | SWaT              | SMD               |
|:------------------------|:-------------------------------|:------------------|:------------------|:------------------|
| Normal source           | Endpoint conditional           | 0.37429 ± 0.01127 | 0.73222 ± 0.00552 | 0.20371 ± 0.01691 |
| Mixed + source          | Robust replay                  | 0.37453 ± 0.01083 | 0.73385 ± 0.00588 | 0.20510 ± 0.01705 |
| One event + source      | Event-ranked decoder           | 0.37998 ± 0.01024 | 0.71111 ± 0.01182 | 0.24301 ± 0.02063 |
| Normal support + source | No event ranking               | 0.37466 ± 0.01094 | 0.73257 ± 0.00651 | 0.20617 ± 0.01668 |
| One event + source      | No project network pretraining | 0.35714 ± 0.00140 | 0.70407 ± 0.00067 | 0.25399 ± 0.01124 |
| One event + source      | Archived 12-coefficient update | 0.36581 ± 0.00816 | 0.72776 ± 0.00987 | 0.17818 ± 0.00840 |

## Matched one-event cohort — VUS_ROC

| Training permission     | Detector                       | PSM               | SWaT              | SMD               |
|:------------------------|:-------------------------------|:------------------|:------------------|:------------------|
| Normal source           | Endpoint conditional           | 0.59565 ± 0.00759 | 0.84585 ± 0.00698 | 0.81939 ± 0.02405 |
| Mixed + source          | Robust replay                  | 0.59584 ± 0.00730 | 0.84634 ± 0.00735 | 0.81971 ± 0.02423 |
| One event + source      | Event-ranked decoder           | 0.58973 ± 0.00984 | 0.83352 ± 0.00640 | 0.82822 ± 0.02738 |
| Normal support + source | No event ranking               | 0.59620 ± 0.00737 | 0.84606 ± 0.00727 | 0.82034 ± 0.02480 |
| One event + source      | No project network pretraining | 0.56297 ± 0.00180 | 0.81096 ± 0.00084 | 0.79342 ± 0.00562 |
| One event + source      | Archived 12-coefficient update | 0.59209 ± 0.00393 | 0.83870 ± 0.00825 | 0.77431 ± 0.01661 |

## Receiver conditioning and representation — AP

| Training permission    | Detector                        | PSM               | SWaT              | SMD               |
|:-----------------------|:--------------------------------|:------------------|:------------------|:------------------|
| Normal source          | Constrained persistence         | 0.39170           | 0.73076           | 0.17319           |
| Normal source          | Archived analytic history model | 0.36285 ± 0.01138 | 0.72227 ± 0.00118 | 0.10214 ± 0.00319 |
| Normal source          | Matched past-only condition     | 0.37531 ± 0.00830 | 0.72367 ± 0.00135 | 0.11699 ± 0.00551 |
| Normal source          | Endpoint, time coordinates      | 0.38065 ± 0.01601 | 0.72356 ± 0.00224 | 0.13517 ± 0.00432 |
| Normal source          | Endpoint, Fourier coordinates   | 0.34837 ± 0.00798 | 0.72103 ± 0.00546 | 0.11158 ± 0.00171 |
| Normal source          | Endpoint conditional            | 0.36483 ± 0.01256 | 0.72332 ± 0.00368 | 0.11861 ± 0.01186 |
| Source + target normal | Matched past-only condition     | 0.39711 ± 0.00943 | 0.71298 ± 0.00311 | 0.14439 ± 0.01900 |
| Source + target normal | Endpoint conditional            | 0.40832 ± 0.01059 | 0.70825 ± 0.00675 | 0.13682 ± 0.02025 |

## Receiver conditioning and representation — ROC_AUC

| Training permission    | Detector                        | PSM               | SWaT              | SMD               |
|:-----------------------|:--------------------------------|:------------------|:------------------|:------------------|
| Normal source          | Constrained persistence         | 0.61317           | 0.82804           | 0.76957           |
| Normal source          | Archived analytic history model | 0.58523 ± 0.00594 | 0.82336 ± 0.00160 | 0.64705 ± 0.00885 |
| Normal source          | Matched past-only condition     | 0.60035 ± 0.00837 | 0.82453 ± 0.00065 | 0.70239 ± 0.01572 |
| Normal source          | Endpoint, time coordinates      | 0.61382 ± 0.00726 | 0.82351 ± 0.00103 | 0.74179 ± 0.01557 |
| Normal source          | Endpoint, Fourier coordinates   | 0.56646 ± 0.00314 | 0.82319 ± 0.00247 | 0.68999 ± 0.01077 |
| Normal source          | Endpoint conditional            | 0.58524 ± 0.01135 | 0.82430 ± 0.00207 | 0.70453 ± 0.02655 |
| Source + target normal | Matched past-only condition     | 0.60553 ± 0.00424 | 0.82249 ± 0.00082 | 0.66076 ± 0.01971 |
| Source + target normal | Endpoint conditional            | 0.60317 ± 0.00971 | 0.82249 ± 0.00045 | 0.65201 ± 0.02223 |

## Receiver conditioning and representation — VUS_PR

| Training permission    | Detector                        | PSM               | SWaT              | SMD               |
|:-----------------------|:--------------------------------|:------------------|:------------------|:------------------|
| Normal source          | Constrained persistence         | 0.37051           | 0.60620           | 0.21423           |
| Normal source          | Archived analytic history model | 0.36315 ± 0.00527 | 0.62857 ± 0.00398 | 0.13066 ± 0.00490 |
| Normal source          | Matched past-only condition     | 0.37481 ± 0.00775 | 0.62840 ± 0.00122 | 0.14709 ± 0.00621 |
| Normal source          | Endpoint, time coordinates      | 0.38695 ± 0.00765 | 0.63783 ± 0.00333 | 0.16613 ± 0.00707 |
| Normal source          | Endpoint, Fourier coordinates   | 0.35558 ± 0.00539 | 0.63279 ± 0.00197 | 0.14126 ± 0.00280 |
| Normal source          | Endpoint conditional            | 0.36827 ± 0.00930 | 0.63174 ± 0.00314 | 0.14832 ± 0.01180 |
| Source + target normal | Matched past-only condition     | 0.41565 ± 0.00412 | 0.63811 ± 0.00137 | 0.16313 ± 0.01530 |
| Source + target normal | Endpoint conditional            | 0.42998 ± 0.01078 | 0.63670 ± 0.00083 | 0.16128 ± 0.01909 |

## Receiver conditioning and representation — VUS_ROC

| Training permission    | Detector                        | PSM               | SWaT              | SMD               |
|:-----------------------|:--------------------------------|:------------------|:------------------|:------------------|
| Normal source          | Constrained persistence         | 0.59628           | 0.76387           | 0.81870           |
| Normal source          | Archived analytic history model | 0.58876 ± 0.00420 | 0.78315 ± 0.00532 | 0.73553 ± 0.00757 |
| Normal source          | Matched past-only condition     | 0.60437 ± 0.00757 | 0.78320 ± 0.00248 | 0.77394 ± 0.01211 |
| Normal source          | Endpoint, time coordinates      | 0.61608 ± 0.00565 | 0.78968 ± 0.00311 | 0.80289 ± 0.01357 |
| Normal source          | Endpoint, Fourier coordinates   | 0.57517 ± 0.00445 | 0.78699 ± 0.00151 | 0.76558 ± 0.00821 |
| Normal source          | Endpoint conditional            | 0.59109 ± 0.01128 | 0.78397 ± 0.00405 | 0.77770 ± 0.01920 |
| Source + target normal | Matched past-only condition     | 0.63148 ± 0.00228 | 0.79418 ± 0.00029 | 0.73971 ± 0.02013 |
| Source + target normal | Endpoint conditional            | 0.63119 ± 0.01027 | 0.79467 ± 0.00173 | 0.72992 ± 0.02145 |
