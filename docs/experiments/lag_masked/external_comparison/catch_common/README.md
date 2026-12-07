# 含CATCH的共同端点补表

原公共/QUERY主轴及已有成绩不覆盖。这个补表只处理作者CATCH原生非重叠整窗推理的覆盖差异：预先将既有合法评价轴与`origin + floor(TEST长度/W) * W`截止范围相交。W为SWaT2048、SMD192，PSM沿用其已封存192银行。交集不读取事件标签、不根据AP或其他结果选择。

[预登记30任务的公共/QUERY交集](planned_catch_axes.csv)。SWaT公共轴从[495611,944856)缩至[495611,943512)，QUERY从[608634,944856)缩至[608634,943512)，均仅因完整2048窗尾部少1344点；SMD逐机按各自记录长度核对，不能套一个统一设备尾部。

公共和QUERY共30个任务的共同轴复算均已完成：[collection.json](collection.json)。PSM交集与原轴一致，69行从原始标量银行重新计算；完整MMA/候选48行四指标与旧指标最大差0，12条公共汇总最大差2.22e−16，[见证](PSM_original_axis_check.json)保留。SWaT和SMD28均使用新封存银行，所有纳入结果重算四指标；没有新模型前向或训练。

CPU收集修复了一个历史helper接口差异：旧helper要求自己的原public跨度，不能把当前已裁剪跨度传给它。现在用它自己的历史跨度完成其断言，只取银行，之后才按本补表预登记交集评分。另核对发现旧DADA部分SMD银行少于QUERY所需尾部，因此这些QUERY行明确排除、其公共行保留；逐任务JSON的coverage_exclusions记录所需/实际跨度，不延伸银行、不复制AP、不用部分设备凑SMD宏平均。原指标、权重、预测与评分公式均未修改。

[全部逐机与逐种子结果](common_entity.csv)含原轴和交集跨度、正例分母、银行SHA。新CATCH SMD28完整、seed2025；PSM CATCH仍为原0/1/2三个训练种子，不能视为与候选2025/2026/2027逐种子配对。PCA确定性一次，外部上游预训练未记录种子则不补造SD。已知正常训练、冻结预训练、混合目标学习及离线发布时间分别标明。

数值工作区入口：

队列最终收集前补充了一项身份保护：SWaT/SMD从历史helper读取参照后，先明确删除其中所有旧CATCH/PCA键，再只装入本次登记的CATCH seed2025及确定性PCA银行，并核验这两个唯一键；旧单机/旧seed不能参与新交集或新宏平均。PSM刻意保留原已封存的三个CATCH种子和原PCA。该保护没有新增训练、评分前向或指标矩阵。

```sh
PYTHONPATH=tmp/native_fraction/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m hybrid_tsad.lag_masked.external_common_axis --output results/lag_masked_external_comparison_v1/catch_common
```

只登记交集而不访问QUERY标签/指标：在同一命令后加`--plan-only`。只核验一个任务可加`--task PSM`。入口按任务和entity输出SHA幂等复用已经完成的CPU复算，不训练，不修改银行，不使用GPU。

每个新任务重新从完整MMA/候选的三种子Z/N/随机N银行、官方TimeRadar/TimeRCD/DADA、原LEFT、真实PCA与CATCH原生银行取同一交集，重新计算AP/ROC-AUC/VUS-PR/VUS-ROC；QUERY还按相同规则重算既有Z/U/S和已核验的原生TimeRadar/LEFT适配参照。各方法上下文、训练权限、可用时刻仍分列，端点相同不等于推理时刻相同。CATCH每个位置的评分只能在其所属完整原生窗末发布。

CPU产物入口：[公共正常训练](common_public_normal.md) · [公共冻结](common_public_frozen.md) · [QUERY](common_query.md) · [全精度逐行](common_entity.csv) · [覆盖缺项](coverage_exclusions.csv)。原始银行哈希和原轴/交集起止保留在CSV及逐任务JSON；汇总由真实完整设备分母决定。

最终1856行覆盖30任务。14台DADA旧QUERY银行缺尾部，因此不形成DADA的部分SMD QUERY宏平均；全部28台DADA公共结果仍在。CATCH和PCA的SMD公共/共同QUERY均完整28台。[最终复核](../final_verification.json)记录干净目录17张CSV表的重建数值误差0，独立AP/ROC最大误差4.44e−16。Windows与Linux的文件排序差别在逐行核对前按完整身份键规范化，不改变任何指标。
