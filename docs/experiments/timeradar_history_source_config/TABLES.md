# Fixed TimeRadar source configurations

All rows use frozen source weights and the native endpoint variance. Values are ranking metrics in original units. SMD uses an equal-weight mean over 28 separately scored machines.

## Table 1. Source configuration within PSM and SWaT

### Public common axis

| Dataset | Source configuration | Source budget | Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PSM | TEP + SMD | 240 | Native | 0.492870 | 0.717044 | 0.469319 | 0.661607 |
| PSM | TEP + SMD | 240 | Full History | 0.495524 | 0.719034 | 0.468786 | 0.658618 |
| PSM | TEP + SMD | 240 | History − Native | +0.002653 | +0.001990 | -0.000533 | -0.002989 |
| PSM | TEP + SMD | 1920 | Native | 0.495110 | 0.713840 | 0.480235 | 0.671906 |
| PSM | TEP + SMD | 1920 | Full History | 0.483260 | 0.704852 | 0.472484 | 0.678215 |
| PSM | TEP + SMD | 1920 | History − Native | -0.011850 | -0.008988 | -0.007751 | +0.006308 |
| PSM | TEP + HAI | 240 | Native | 0.493002 | 0.714935 | 0.464163 | 0.658265 |
| PSM | TEP + HAI | 240 | Full History | 0.485697 | 0.716091 | 0.461026 | 0.662128 |
| PSM | TEP + HAI | 240 | History − Native | -0.007305 | +0.001155 | -0.003137 | +0.003863 |
| PSM | TEP + HAI | 1920 | Native | 0.500046 | 0.716224 | 0.481457 | 0.677190 |
| PSM | TEP + HAI | 1920 | Full History | 0.485808 | 0.687391 | 0.466752 | 0.666301 |
| PSM | TEP + HAI | 1920 | History − Native | -0.014238 | -0.028833 | -0.014706 | -0.010890 |
| SWaT | TEP + SMD | 240 | Native | 0.722847 | 0.834580 | 0.461426 | 0.664574 |
| SWaT | TEP + SMD | 240 | Full History | 0.728971 | 0.838661 | 0.469702 | 0.672024 |
| SWaT | TEP + SMD | 240 | History − Native | +0.006124 | +0.004081 | +0.008276 | +0.007449 |
| SWaT | TEP + SMD | 1920 | Native | 0.715870 | 0.827919 | 0.453598 | 0.659816 |
| SWaT | TEP + SMD | 1920 | Full History | 0.714761 | 0.824036 | 0.453228 | 0.657182 |
| SWaT | TEP + SMD | 1920 | History − Native | -0.001109 | -0.003883 | -0.000371 | -0.002635 |
| SWaT | TEP + HAI | 240 | Native | 0.732583 | 0.839921 | 0.477281 | 0.678933 |
| SWaT | TEP + HAI | 240 | Full History | 0.730938 | 0.838969 | 0.482231 | 0.687834 |
| SWaT | TEP + HAI | 240 | History − Native | -0.001646 | -0.000952 | +0.004950 | +0.008901 |
| SWaT | TEP + HAI | 1920 | Native | 0.726213 | 0.840249 | 0.495816 | 0.699187 |
| SWaT | TEP + HAI | 1920 | Full History | 0.619865 | 0.827858 | 0.451148 | 0.675783 |
| SWaT | TEP + HAI | 1920 | History − Native | -0.106348 | -0.012392 | -0.044667 | -0.023405 |

### Isolated QUERY (frozen Z)

| Dataset | Source configuration | Source budget | Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PSM | TEP + SMD | 240 | Native | 0.491406 | 0.709107 | 0.457245 | 0.635653 |
| PSM | TEP + SMD | 240 | Full History | 0.494804 | 0.711088 | 0.456147 | 0.633278 |
| PSM | TEP + SMD | 240 | History − Native | +0.003399 | +0.001981 | -0.001099 | -0.002375 |
| PSM | TEP + SMD | 1920 | Native | 0.491586 | 0.704827 | 0.466868 | 0.644683 |
| PSM | TEP + SMD | 1920 | Full History | 0.485308 | 0.711504 | 0.467590 | 0.664260 |
| PSM | TEP + SMD | 1920 | History − Native | -0.006277 | +0.006677 | +0.000722 | +0.019577 |
| PSM | TEP + HAI | 240 | Native | 0.490763 | 0.706723 | 0.450215 | 0.630870 |
| PSM | TEP + HAI | 240 | Full History | 0.479043 | 0.704584 | 0.443211 | 0.629864 |
| PSM | TEP + HAI | 240 | History − Native | -0.011720 | -0.002139 | -0.007004 | -0.001006 |
| PSM | TEP + HAI | 1920 | Native | 0.498274 | 0.710083 | 0.471018 | 0.652824 |
| PSM | TEP + HAI | 1920 | Full History | 0.507241 | 0.720874 | 0.477550 | 0.678604 |
| PSM | TEP + HAI | 1920 | History − Native | +0.008966 | +0.010791 | +0.006533 | +0.025781 |
| SWaT | TEP + SMD | 240 | Native | 0.784892 | 0.851313 | 0.555679 | 0.696760 |
| SWaT | TEP + SMD | 240 | Full History | 0.787593 | 0.855493 | 0.563266 | 0.702569 |
| SWaT | TEP + SMD | 240 | History − Native | +0.002701 | +0.004180 | +0.007586 | +0.005809 |
| SWaT | TEP + SMD | 1920 | Native | 0.782499 | 0.848307 | 0.546945 | 0.691969 |
| SWaT | TEP + SMD | 1920 | Full History | 0.782295 | 0.848840 | 0.548067 | 0.696341 |
| SWaT | TEP + SMD | 1920 | History − Native | -0.000204 | +0.000533 | +0.001122 | +0.004372 |
| SWaT | TEP + HAI | 240 | Native | 0.791947 | 0.857769 | 0.577598 | 0.711058 |
| SWaT | TEP + HAI | 240 | Full History | 0.789703 | 0.855778 | 0.582274 | 0.713969 |
| SWaT | TEP + HAI | 240 | History − Native | -0.002244 | -0.001991 | +0.004676 | +0.002912 |
| SWaT | TEP + HAI | 1920 | Native | 0.785474 | 0.857775 | 0.604983 | 0.740581 |
| SWaT | TEP + HAI | 1920 | Full History | 0.686694 | 0.850524 | 0.562123 | 0.720934 |
| SWaT | TEP + HAI | 1920 | History − Native | -0.098780 | -0.007251 | -0.042860 | -0.019647 |

## Table 2. Identical TEP + HAI checkpoints across three targets

The long-budget Full History checkpoint is from step 1,880. The long-budget Native checkpoint is from step 1,920. Both short-budget checkpoints are from step 240.

### Public common axis

| Source budget | Method | PSM AP | PSM ROC-AUC | SWaT AP | SWaT ROC-AUC | SMD AP | SMD ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 240 | Native | 0.493002 | 0.714935 | 0.732583 | 0.839921 | 0.447659 | 0.815794 |
| 240 | Full History | 0.485697 | 0.716091 | 0.730938 | 0.838969 | 0.450046 | 0.820403 |
| 240 | History − Native | -0.007305 | +0.001155 | -0.001646 | -0.000952 | +0.002387 | +0.004609 |
| 1920 | Native | 0.500046 | 0.716224 | 0.726213 | 0.840249 | 0.448063 | 0.825715 |
| 1920 | Full History | 0.485808 | 0.687391 | 0.619865 | 0.827858 | 0.463532 | 0.837965 |
| 1920 | History − Native | -0.014238 | -0.028833 | -0.106348 | -0.012392 | +0.015469 | +0.012250 |

| Source budget | Method | PSM VUS-PR | PSM VUS-ROC | SWaT VUS-PR | SWaT VUS-ROC | SMD VUS-PR | SMD VUS-ROC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 240 | Native | 0.464163 | 0.658265 | 0.477281 | 0.678933 | 0.468022 | 0.869933 |
| 240 | Full History | 0.461026 | 0.662128 | 0.482231 | 0.687834 | 0.471322 | 0.873564 |
| 240 | History − Native | -0.003137 | +0.003863 | +0.004950 | +0.008901 | +0.003300 | +0.003631 |
| 1920 | Native | 0.481457 | 0.677190 | 0.495816 | 0.699187 | 0.483734 | 0.879715 |
| 1920 | Full History | 0.466752 | 0.666301 | 0.451148 | 0.675783 | 0.495758 | 0.889859 |
| 1920 | History − Native | -0.014706 | -0.010890 | -0.044667 | -0.023405 | +0.012024 | +0.010144 |

### Isolated QUERY (frozen Z)

| Source budget | Method | PSM AP | PSM ROC-AUC | SWaT AP | SWaT ROC-AUC | SMD AP | SMD ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 240 | Native | 0.490763 | 0.706723 | 0.791947 | 0.857769 | 0.508680 | 0.823137 |
| 240 | Full History | 0.479043 | 0.704584 | 0.789703 | 0.855778 | 0.510073 | 0.824876 |
| 240 | History − Native | -0.011720 | -0.002139 | -0.002244 | -0.001991 | +0.001393 | +0.001738 |
| 1920 | Native | 0.498274 | 0.710083 | 0.785474 | 0.857775 | 0.518676 | 0.841361 |
| 1920 | Full History | 0.507241 | 0.720874 | 0.686694 | 0.850524 | 0.518311 | 0.843082 |
| 1920 | History − Native | +0.008966 | +0.010791 | -0.098780 | -0.007251 | -0.000365 | +0.001721 |

| Source budget | Method | PSM VUS-PR | PSM VUS-ROC | SWaT VUS-PR | SWaT VUS-ROC | SMD VUS-PR | SMD VUS-ROC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 240 | Native | 0.450215 | 0.630870 | 0.577598 | 0.711058 | 0.522723 | 0.876205 |
| 240 | Full History | 0.443211 | 0.629864 | 0.582274 | 0.713969 | 0.524997 | 0.877945 |
| 240 | History − Native | -0.007004 | -0.001006 | +0.004676 | +0.002912 | +0.002274 | +0.001740 |
| 1920 | Native | 0.471018 | 0.652824 | 0.604983 | 0.740581 | 0.550261 | 0.892537 |
| 1920 | Full History | 0.477550 | 0.678604 | 0.562123 | 0.720934 | 0.544866 | 0.893296 |
| 1920 | History − Native | +0.006533 | +0.025781 | -0.042860 | -0.019647 | -0.005395 | +0.000759 |

## SMD range diagnostic. Long-budget TEP + HAI

The complete causal public endpoint range is the parent of both diagnostic subsets. The external common-axis panel above has a separate tail crop. AP for the two subsets cannot be added or subtracted to recover AP on the parent range.

| Range | Points | Positive points | Devices with AP / total | Native AP | History AP | History − Native | Paired median | Wins / ties / losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Complete causal public endpoints | 691312 | 29353 | 28/28 | 0.447603 | 0.462993 | +0.015391 | +0.006589 | 20/0/8 |
| Isolated QUERY | 439946 | 22355 | 28/28 | 0.518676 | 0.518311 | -0.000365 | +0.001435 | 17/0/11 |
| Public endpoints outside QUERY | 251366 | 6998 | 21/28 | 0.334219 | 0.362052 | +0.027832 | +0.010462 | 18/0/3 |

[Range data for all 28 machines](smd_range_entity.csv) · [All four metrics by device and evaluation panel](entity.csv) · [Paired device differences](entity_pairs.csv)
