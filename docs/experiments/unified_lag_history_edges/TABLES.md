# History-selected cross-variable edges

One fixed source seed. Each difference is calculated within one domain and one endpoint axis. All values are in raw metric units.

## Public Z and fixed-weight decomposition

| Method or component | PSM AP | ROC-AUC | VUS-PR | VUS-ROC | SWaT AP | ROC-AUC | VUS-PR | VUS-ROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original weights and readout · native_V | 0.493002 | 0.714935 | 0.464163 | 0.658265 | 0.732583 | 0.839921 | 0.477281 | 0.678933 |
| Original weights and readout · candidate_V | 0.506372 | 0.717506 | 0.472687 | 0.662510 | 0.730888 | 0.839232 | 0.480566 | 0.689915 |
| Original weights and readout · relation | 0.303820 | 0.525268 | 0.341334 | 0.567887 | 0.078260 | 0.223064 | 0.082385 | 0.238435 |
| Original weights and readout · S | 0.504735 | 0.719037 | 0.473884 | 0.667046 | 0.644924 | 0.836930 | 0.459468 | 0.698496 |
| Original weights, past-selected edges · candidate_V | 0.506372 | 0.717506 | 0.472687 | 0.662510 | 0.730888 | 0.839232 | 0.480566 | 0.689915 |
| Original weights, past-selected edges · relation | 0.298120 | 0.520206 | 0.332825 | 0.563604 | 0.078011 | 0.219210 | 0.081876 | 0.234594 |
| Original weights, past-selected edges · S | 0.503445 | 0.718823 | 0.472666 | 0.666853 | 0.648728 | 0.836336 | 0.461319 | 0.699663 |
| Refitted weights, past-selected edges · candidate_V | 0.506369 | 0.717500 | 0.472680 | 0.662500 | 0.730868 | 0.839221 | 0.480593 | 0.690167 |
| Refitted weights, past-selected edges · relation | 0.297241 | 0.518801 | 0.331804 | 0.562188 | 0.078004 | 0.219226 | 0.081879 | 0.234604 |
| Refitted weights, past-selected edges · S | 0.503397 | 0.718803 | 0.472688 | 0.666922 | 0.648399 | 0.836323 | 0.461338 | 0.699791 |
| Readout replacement − original | -0.001290 | -0.000214 | -0.001218 | -0.000193 | +0.003804 | -0.000594 | +0.001851 | +0.001167 |
| Refit − readout replacement | -0.000048 | -0.000020 | +0.000022 | +0.000069 | -0.000329 | -0.000013 | +0.000019 | +0.000128 |

## Query Z and fixed-weight decomposition

| Method or component | PSM AP | ROC-AUC | VUS-PR | VUS-ROC | SWaT AP | ROC-AUC | VUS-PR | VUS-ROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original weights and readout · native_V | 0.490763 | 0.706723 | 0.450215 | 0.630870 | 0.791947 | 0.857769 | 0.577598 | 0.711058 |
| Original weights and readout · candidate_V | 0.508431 | 0.707953 | 0.459477 | 0.632430 | 0.789763 | 0.855974 | 0.577819 | 0.714404 |
| Original weights and readout · relation | 0.298839 | 0.538880 | 0.335094 | 0.578302 | 0.084459 | 0.170288 | 0.087794 | 0.181624 |
| Original weights and readout · S | 0.505513 | 0.709334 | 0.460172 | 0.636592 | 0.705119 | 0.852700 | 0.559077 | 0.727566 |
| Original weights, past-selected edges · candidate_V | 0.508431 | 0.707953 | 0.459477 | 0.632430 | 0.789763 | 0.855974 | 0.577819 | 0.714404 |
| Original weights, past-selected edges · relation | 0.291228 | 0.529038 | 0.323956 | 0.569364 | 0.084459 | 0.166351 | 0.087560 | 0.177528 |
| Original weights, past-selected edges · S | 0.503597 | 0.708885 | 0.458857 | 0.636569 | 0.708449 | 0.852114 | 0.560023 | 0.728641 |
| Refitted weights, past-selected edges · candidate_V | 0.508415 | 0.707939 | 0.459453 | 0.632414 | 0.789738 | 0.855944 | 0.577796 | 0.714373 |
| Refitted weights, past-selected edges · relation | 0.290410 | 0.527667 | 0.323026 | 0.567931 | 0.084456 | 0.166390 | 0.087557 | 0.177544 |
| Refitted weights, past-selected edges · S | 0.503523 | 0.708844 | 0.458900 | 0.636582 | 0.708117 | 0.852088 | 0.560169 | 0.728974 |
| Readout replacement − original | -0.001917 | -0.000449 | -0.001315 | -0.000023 | +0.003330 | -0.000586 | +0.000946 | +0.001075 |
| Refit − readout replacement | -0.000074 | -0.000041 | +0.000043 | +0.000014 | -0.000332 | -0.000026 | +0.000146 | +0.000333 |

## Isolated QUERY adaptation

| Method or component | PSM AP | ROC-AUC | VUS-PR | VUS-ROC | SWaT AP | ROC-AUC | VUS-PR | VUS-ROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native Z | 0.490763 | 0.706723 | 0.450215 | 0.630870 | 0.791947 | 0.857769 | 0.577598 | 0.711058 |
| Native U | 0.500511 | 0.713619 | 0.492615 | 0.679560 | 0.758100 | 0.841985 | 0.610599 | 0.792589 |
| Native F | 0.490236 | 0.711109 | 0.444227 | 0.653735 | 0.789974 | 0.870722 | 0.573876 | 0.743372 |
| Revised Z | 0.503523 | 0.708844 | 0.458900 | 0.636582 | 0.708117 | 0.852088 | 0.560169 | 0.728974 |
| Revised U | 0.503453 | 0.708843 | 0.458808 | 0.636545 | 0.706346 | 0.851999 | 0.559722 | 0.729431 |
| Revised F | 0.503448 | 0.708840 | 0.458881 | 0.636632 | 0.705845 | 0.851972 | 0.559537 | 0.729448 |
| Revised normal-support continuation | 0.503455 | 0.708840 | 0.458877 | 0.636597 | 0.705782 | 0.851969 | 0.559535 | 0.729497 |
| Revised official-start F | 0.493055 | 0.710890 | 0.452362 | 0.633174 | 0.786132 | 0.858101 | 0.596288 | 0.738839 |
| Revised Z − original model Z | -0.001990 | -0.000490 | -0.001272 | -0.000010 | +0.002998 | -0.000612 | +0.001092 | +0.001408 |
| Revised Z − native Z | +0.012760 | +0.002122 | +0.008685 | +0.005713 | -0.083830 | -0.005680 | -0.017429 | +0.017916 |
| Revised U − original model U | -0.002008 | -0.000492 | -0.001336 | -0.000045 | +0.002400 | -0.000654 | +0.001138 | +0.001835 |
| Revised U − native U | +0.002942 | -0.004776 | -0.033807 | -0.043015 | -0.051753 | +0.010014 | -0.050877 | -0.063158 |
| Revised U − revised Z | -0.000070 | -0.000001 | -0.000093 | -0.000037 | -0.001771 | -0.000089 | -0.000446 | +0.000457 |
| Revised F − original model F | -0.002018 | -0.000495 | -0.001269 | +0.000038 | +0.002198 | -0.000668 | +0.001012 | +0.001717 |
| Revised F − native F | +0.013211 | -0.002269 | +0.014654 | -0.017103 | -0.084129 | -0.018750 | -0.014339 | -0.013924 |
| Revised F − revised Z | -0.000076 | -0.000004 | -0.000019 | +0.000050 | -0.002271 | -0.000116 | -0.000632 | +0.000474 |
| F − normal support | -0.000007 | -0.000000 | +0.000005 | +0.000035 | +0.000063 | +0.000003 | +0.000002 | -0.000049 |
| F − official-start F | +0.010393 | -0.002050 | +0.006519 | +0.003458 | -0.080287 | -0.006129 | -0.036751 | -0.009390 |

## Known generating delay against energy-matched common edit

| Bank | Width | Delay | Records | Old cross AUC | Fixed cross AUC | Refit cross AUC | Old S AUC | Fixed S AUC | Refit S AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| archived | 25 | 4 | 32 | 0.2422 | 0.7549 | 0.7461 | 0.4980 | 0.5205 | 0.5225 |
| archived | 31 | 4 | 32 | 0.2344 | 0.7031 | 0.6934 | 0.4980 | 0.5107 | 0.5098 |
| fresh | 25 | 1 | 16 | 0.2852 | 0.5430 | 0.5352 | 0.4609 | 0.4688 | 0.4688 |
| fresh | 25 | 4 | 16 | 0.3164 | 0.6953 | 0.6953 | 0.4688 | 0.4961 | 0.4961 |
| fresh | 25 | 8 | 16 | 0.8164 | 0.8359 | 0.8281 | 0.4766 | 0.4961 | 0.4922 |
| fresh | 31 | 1 | 16 | 0.2578 | 0.4336 | 0.4414 | 0.4766 | 0.4961 | 0.4922 |
| fresh | 31 | 4 | 16 | 0.2695 | 0.6641 | 0.6719 | 0.4570 | 0.4609 | 0.4648 |
| fresh | 31 | 8 | 16 | 0.8555 | 0.8750 | 0.8789 | 0.4844 | 0.4961 | 0.4961 |

The development draws and fresh draws are distinct. Each positive and matched control share a generated record. The target domains have historical development exposure.
Public and isolated QUERY tables retain their original denominators. The native vs revised comparison concerns complete methods; component rows keep the model fixed.
[Full precision pairs](paired.csv) · [Component results](diagnostics/components_refit.csv) · [Support gradient diagnostics](diagnostics/support_refit.csv) · [Weak, self and cross responses against clean and matched controls](diagnostics/probe_refit.csv)
