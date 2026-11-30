# Frozen three-group evaluation

Public comparisons share the historical external grid per entity; QUERY is isolated within each role. One development seed. SMD uses equal per-machine weights, and F is restricted to 10 eligible machines. Metric-specific denominators and missing cells are in macro.csv. Public external rows retain the training, scaling and timing permissions in entity.csv. CATCH on PSM averages its archived seeds.

## 1. Public detection

| Method | PSM AP | PSM ROC-AUC | SWaT AP | SWaT ROC-AUC | SMD AP | SMD ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Complete history model · Z | 0.454884 | 0.717942 | 0.738883 | 0.843418 | 0.448377 | 0.815656 |
| Constant history, capacity matched · Z | 0.465988 | 0.715904 | 0.721198 | 0.833369 | 0.449473 | 0.818270 |
| Copy-only source, same score · Z | 0.461209 | 0.718325 | 0.738428 | 0.843314 | 0.450046 | 0.815657 |
| Official TimeRadar V | 0.494071 | 0.714661 | 0.734178 | 0.839639 | 0.445019 | 0.811898 |
| Archived native continuation V | 0.492870 | 0.717044 | 0.722847 | 0.834580 | 0.447659 | 0.815794 |
| Archived history V | 0.495524 | 0.719034 | 0.728971 | 0.838661 | 0.450046 | 0.820403 |
| LEFT | 0.577412 | 0.775419 | 0.543882 | 0.820670 | 0.499277 | 0.877592 |
| CATCH | 0.437276 | 0.646114 | NA | NA | NA | NA |
| PCA | 0.534686 | 0.792039 | NA | NA | NA | NA |
| DADA | 0.396643 | 0.604112 | 0.507774 | 0.799337 | 0.415220 | 0.850334 |
| TimeRCD | 0.303209 | 0.476468 | 0.217393 | 0.676516 | 0.474035 | 0.859204 |
| Level deviation | 0.439256 | 0.653728 | 0.744804 | 0.831599 | 0.422062 | 0.789872 |

| Method | PSM VUS-PR | PSM VUS-ROC | SWaT VUS-PR | SWaT VUS-ROC | SMD VUS-PR | SMD VUS-ROC |
| --- | --- | --- | --- | --- | --- | --- |
| Complete history model · Z | 0.452028 | 0.661059 | 0.484196 | 0.688350 | 0.464112 | 0.867981 |
| Constant history, capacity matched · Z | 0.457956 | 0.664754 | 0.461070 | 0.664755 | 0.470014 | 0.872330 |
| Copy-only source, same score · Z | 0.455337 | 0.661593 | 0.481668 | 0.687345 | 0.466988 | 0.868006 |
| Official TimeRadar V | 0.462378 | 0.654056 | 0.475467 | 0.671378 | 0.467439 | 0.868794 |
| Archived native continuation V | 0.469319 | 0.661607 | 0.461426 | 0.664574 | 0.468022 | 0.869933 |
| Archived history V | 0.468786 | 0.658618 | 0.469702 | 0.672024 | 0.471322 | 0.873564 |
| LEFT | 0.574606 | 0.784912 | 0.534722 | 0.809097 | 0.542618 | 0.917325 |
| CATCH | 0.527617 | 0.695567 | NA | NA | NA | NA |
| PCA | 0.529244 | 0.765728 | NA | NA | NA | NA |
| DADA | 0.440513 | 0.651205 | 0.434901 | 0.764781 | 0.475637 | 0.898659 |
| TimeRCD | 0.349912 | 0.532348 | 0.208880 | 0.640861 | 0.516894 | 0.909403 |
| Level deviation | 0.448187 | 0.655545 | 0.464239 | 0.643780 | 0.420655 | 0.854446 |

## 2a. Frozen and mixed target use

| Method | PSM AP | PSM ROC-AUC | SWaT AP | SWaT ROC-AUC | SMD AP | SMD ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Complete history model · Z | 0.429132 | 0.708229 | 0.795679 | 0.860100 | 0.520578 | 0.836061 |
| Complete history model · U | 0.431287 | 0.708288 | 0.795578 | 0.860032 | 0.520129 | 0.836005 |
| Constant history, capacity matched · Z | 0.450093 | 0.703217 | 0.784657 | 0.850724 | 0.513202 | 0.831713 |
| Constant history, capacity matched · U | 0.454409 | 0.704526 | 0.784468 | 0.850880 | 0.511556 | 0.828990 |

| Method | PSM VUS-PR | PSM VUS-ROC | SWaT VUS-PR | SWaT VUS-ROC | SMD VUS-PR | SMD VUS-ROC |
| --- | --- | --- | --- | --- | --- | --- |
| Complete history model · Z | 0.429092 | 0.633462 | 0.577987 | 0.715078 | 0.538037 | 0.879354 |
| Complete history model · U | 0.429945 | 0.633320 | 0.577253 | 0.714856 | 0.538943 | 0.880254 |
| Constant history, capacity matched · Z | 0.436570 | 0.635180 | 0.556484 | 0.697209 | 0.530162 | 0.882035 |
| Constant history, capacity matched · U | 0.438982 | 0.635831 | 0.556311 | 0.697359 | 0.527767 | 0.880892 |

## 2b. Qualified few-shot comparison

| Method | PSM AP | PSM ROC-AUC | SWaT AP | SWaT ROC-AUC | SMD AP | SMD ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Complete history model · Z | 0.429132 | 0.708229 | 0.795679 | 0.860100 | 0.553983 | 0.831043 |
| Complete history model · U | 0.431287 | 0.708288 | 0.795578 | 0.860032 | 0.557926 | 0.832907 |
| Complete history model · F | 0.481993 | 0.717593 | 0.789627 | 0.851662 | 0.491325 | 0.806202 |
| Constant history, capacity matched · Z | 0.450093 | 0.703217 | 0.784657 | 0.850724 | 0.544613 | 0.822225 |
| Constant history, capacity matched · U | 0.454409 | 0.704526 | 0.784468 | 0.850880 | 0.539433 | 0.814210 |
| Constant history, capacity matched · F | 0.493405 | 0.709734 | 0.784899 | 0.849335 | 0.554320 | 0.832603 |
| Complete history model · Normal support only | 0.441577 | 0.710152 | 0.795795 | 0.860244 | 0.552730 | 0.831439 |
| Official-start history, no project source fit · F | 0.443327 | 0.697501 | 0.798107 | 0.850913 | 0.500636 | 0.814565 |

| Method | PSM VUS-PR | PSM VUS-ROC | SWaT VUS-PR | SWaT VUS-ROC | SMD VUS-PR | SMD VUS-ROC |
| --- | --- | --- | --- | --- | --- | --- |
| Complete history model · Z | 0.429092 | 0.633462 | 0.577987 | 0.715078 | 0.521280 | 0.850664 |
| Complete history model · U | 0.429945 | 0.633320 | 0.577253 | 0.714856 | 0.528909 | 0.854072 |
| Complete history model · F | 0.451409 | 0.642085 | 0.566477 | 0.704144 | 0.456882 | 0.830287 |
| Constant history, capacity matched · Z | 0.436570 | 0.635180 | 0.556484 | 0.697209 | 0.505150 | 0.854372 |
| Constant history, capacity matched · U | 0.438982 | 0.635831 | 0.556311 | 0.697359 | 0.498250 | 0.851458 |
| Constant history, capacity matched · F | 0.456560 | 0.635434 | 0.547622 | 0.691032 | 0.521638 | 0.857056 |
| Complete history model · Normal support only | 0.435280 | 0.634257 | 0.578165 | 0.715937 | 0.521376 | 0.852046 |
| Official-start history, no project source fit · F | 0.434849 | 0.619963 | 0.605722 | 0.738753 | 0.453568 | 0.817767 |

## 3a. Structure and source objective

| Method | PSM AP | PSM ROC-AUC | SWaT AP | SWaT ROC-AUC | SMD AP | SMD ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Complete history model · Z | 0.454884 | 0.717942 | 0.738883 | 0.843418 | 0.448377 | 0.815656 |
| Constant history, capacity matched · Z | 0.465988 | 0.715904 | 0.721198 | 0.833369 | 0.449473 | 0.818270 |
| Copy-only source, same score · Z | 0.461209 | 0.718325 | 0.738428 | 0.843314 | 0.450046 | 0.815657 |
| Own-variable historical encoding and read · Z | 0.437762 | 0.718289 | 0.728809 | 0.839527 | NA | NA |
| Fine scale history · Z | 0.463535 | 0.716106 | 0.739384 | 0.843472 | NA | NA |

| Method | PSM VUS-PR | PSM VUS-ROC | SWaT VUS-PR | SWaT VUS-ROC | SMD VUS-PR | SMD VUS-ROC |
| --- | --- | --- | --- | --- | --- | --- |
| Complete history model · Z | 0.452028 | 0.661059 | 0.484196 | 0.688350 | 0.464112 | 0.867981 |
| Constant history, capacity matched · Z | 0.457956 | 0.664754 | 0.461070 | 0.664755 | 0.470014 | 0.872330 |
| Copy-only source, same score · Z | 0.455337 | 0.661593 | 0.481668 | 0.687345 | 0.466988 | 0.868006 |
| Own-variable historical encoding and read · Z | 0.445991 | 0.661808 | 0.476613 | 0.677338 | NA | NA |
| Fine scale history · Z | 0.454964 | 0.658869 | 0.486192 | 0.691149 | NA | NA |

## 3b. Same-weight score components, public

| Method | PSM AP | PSM ROC-AUC | SWaT AP | SWaT ROC-AUC | SMD AP | SMD ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Complete history model · Z | 0.454884 | 0.717942 | 0.738883 | 0.843418 | 0.448377 | 0.815656 |
| Complete history model · V_only | 0.495243 | 0.719190 | 0.729117 | 0.838755 | 0.449862 | 0.820215 |
| Complete history model · relation_only | 0.231138 | 0.426300 | 0.126687 | 0.568485 | 0.099944 | 0.571998 |

| Method | PSM VUS-PR | PSM VUS-ROC | SWaT VUS-PR | SWaT VUS-ROC | SMD VUS-PR | SMD VUS-ROC |
| --- | --- | --- | --- | --- | --- | --- |
| Complete history model · Z | 0.452028 | 0.661059 | 0.484196 | 0.688350 | 0.464112 | 0.867981 |
| Complete history model · V_only | 0.468443 | 0.658453 | 0.470244 | 0.672592 | 0.471157 | 0.873442 |
| Complete history model · relation_only | 0.269370 | 0.391837 | 0.151814 | 0.524218 | 0.116342 | 0.587526 |

## 3b. Same-weight score components, query

| Method | PSM AP | PSM ROC-AUC | SWaT AP | SWaT ROC-AUC | SMD AP | SMD ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Complete history model · Z | 0.429132 | 0.708229 | 0.795679 | 0.860100 | 0.520578 | 0.836061 |
| Complete history model · V_only | 0.494477 | 0.711431 | 0.787607 | 0.855588 | 0.509768 | 0.824800 |
| Complete history model · relation_only | 0.215357 | 0.410516 | 0.235211 | 0.737127 | 0.151249 | 0.623530 |

| Method | PSM VUS-PR | PSM VUS-ROC | SWaT VUS-PR | SWaT VUS-ROC | SMD VUS-PR | SMD VUS-ROC |
| --- | --- | --- | --- | --- | --- | --- |
| Complete history model · Z | 0.429092 | 0.633462 | 0.577987 | 0.715078 | 0.538037 | 0.879354 |
| Complete history model · V_only | 0.456045 | 0.633083 | 0.564277 | 0.703161 | 0.524767 | 0.877787 |
| Complete history model · relation_only | 0.251763 | 0.379301 | 0.261475 | 0.653910 | 0.168744 | 0.634245 |
