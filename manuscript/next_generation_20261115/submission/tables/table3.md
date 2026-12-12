**Table 3. Structural ablations on public test intervals and controlled tests of system-level discrimination.**


*Reference and matched controls*

| Reconstruction model | PSM AP | PSM ROC-AUC | PSM VUS-PR | PSM VUS-ROC | SWaT AP | SWaT ROC-AUC | SWaT VUS-PR | SWaT VUS-ROC | SMD AP | SMD ROC-AUC | SMD VUS-PR | SMD VUS-ROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MMA backbone | 0.4424 | 0.6156 | 0.4789 | 0.6565 | 0.7193 | 0.8176 | **0.5211** | **0.7101** | 0.4542 | 0.8403 | 0.4867 | 0.8962 |
| Direct addition | 0.4761 | 0.6488 | 0.5221 | 0.6931 | 0.7096 | 0.8202 | 0.4400 | 0.6613 | 0.4531 | 0.8609 | 0.5168 | 0.9064 |
| Fixed Fourier basis | 0.4810 | 0.6467 | 0.5219 | 0.6899 | 0.7198 | 0.8169 | 0.5012 | 0.6816 | 0.4734 | 0.8575 | 0.5101 | 0.9081 |
| Same channel only | 0.4461 | 0.6181 | 0.4817 | 0.6584 | 0.7184 | 0.8156 | 0.5078 | 0.6953 | 0.4547 | 0.8396 | 0.4857 | 0.8958 |
| Group mean | 0.4742 | 0.6374 | 0.5158 | 0.6818 | 0.7203 | 0.8132 | 0.4994 | 0.6777 | 0.4639 | 0.8504 | 0.4960 | 0.9031 |
| Unit L₂ norm | **0.4851** | 0.6527 | **0.5271** | 0.6957 | 0.7173 | 0.8176 | 0.4937 | 0.6769 | 0.4773 | **0.8617** | 0.5176 | **0.9120** |
| LayerNorm | 0.4554 | 0.6386 | 0.4985 | 0.6812 | 0.7152 | 0.8143 | 0.4924 | 0.6803 | 0.4759 | 0.8601 | **0.5228** | 0.9092 |

*Cross-channel read with matched coordinate and lag controls*

| Reconstruction model | PSM AP | PSM ROC-AUC | PSM VUS-PR | PSM VUS-ROC | SWaT AP | SWaT ROC-AUC | SWaT VUS-PR | SWaT VUS-ROC | SMD AP | SMD ROC-AUC | SMD VUS-PR | SMD VUS-ROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Time, synchronous | 0.4815 | 0.6528 | 0.5236 | **0.6960** | 0.7220 | **0.8217** | 0.5123 | 0.6995 | 0.4672 | 0.8493 | 0.4997 | 0.9013 |
| Time, multiple lags | 0.4799 | 0.6496 | 0.5204 | 0.6925 | **0.7250** | 0.8202 | 0.4976 | 0.6833 | 0.4680 | 0.8549 | 0.5007 | 0.9053 |
| Adaptive, synchronous | 0.4832 | **0.6533** | 0.5204 | 0.6942 | 0.7164 | 0.8149 | 0.4929 | 0.6745 | 0.4692 | 0.8506 | 0.4997 | 0.9024 |
| Adaptive, multiple lags (full) | **0.4851** | 0.6527 | 0.5270 | 0.6957 | 0.7173 | 0.8176 | 0.4939 | 0.6770 | **0.4774** | **0.8617** | 0.5177 | **0.9120** |

Each read starts from the same selected MMA weights within a run. Bold marks the best displayed three-run mean in each column. SMD includes all 28 machines. Multiple lags allow offsets of 0, 1, 2, 4, 8, 16 and 32 samples. Synchronous reading allows only offset 0.


*Controlled tests of system-level discrimination*

| Contrast | MMA | Group mean | Full model |
|---|---|---|---|
| Normal plateau vs. unmodified trajectory | 0.8784 ± 0.0311 | 0.8986 ± 0.1231 | 0.8847 ± 0.1071 |
| Inconsistent vs. normal plateau | 0.4854 ± 0.0028 | 0.4843 ± 0.0198 | 0.5379 ± 0.0060 |
| Normal propagation vs. unmodified trajectory | 0.5557 ± 0.0034 | 0.5561 ± 0.0030 | 0.5570 ± 0.0040 |
| Extra delay vs. normal propagation | 0.6184 ± 0.0007 | 0.6171 ± 0.0017 | 0.6174 ± 0.0024 |
| Eight-point shift of 0.35σ vs. unmodified trajectory | 0.5017 ± 0.0003 | 0.5017 ± 0.0001 | 0.5013 ± 0.0005 |
| Balanced relative timing, first sample | 0.4999 | 0.4997 | 0.4994 |
| Balanced relative timing, same-process redraw | 0.5005 | 0.5005 | 0.5002 |

The first five rows report system AUC as mean ± sample standard deviation over three training runs. High AUC for a normal change versus an unmodified trajectory indicates sensitivity to a legitimate change. The final two rows give mean AUC for two samples from the same generator, each with 96 base records per condition across three lags and two noise levels.
