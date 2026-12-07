# 含CATCH的共同端点补表

原公共/QUERY主轴及已有成绩不覆盖。这个补表只处理作者CATCH原生非重叠整窗推理的覆盖差异：预先将既有合法评价轴与`origin + floor(TEST长度/W) * W`截止范围相交。W为SWaT2048、SMD192，PSM沿用其已封存192银行。交集不读取事件标签、不根据AP或其他结果选择。

[预登记30任务的公共/QUERY交集](planned_catch_axes.csv)。SWaT公共轴从[495611,944856)缩至[495611,943512)，QUERY从[608634,944856)缩至[608634,943512)，均仅因完整2048窗尾部少1344点；SMD逐机按各自记录长度核对，不能套一个统一设备尾部。

当前只有PSM已完成本补表复算。它的交集与原轴一致，69行全部从原始标量银行重新计算；当前完整MMA/候选的48行四指标与旧同轴指标最大差0，12条公共外部/正常训练汇总最大差2.22e−16。[核验](PSM_original_axis_check.json)。这个见证核验的是新CPU切片/汇总入口，不新增PSM模型、评分前向或训练，也不把既有目标重新称为盲测。

其余任务须等CATCH作者训练和正式评分封存后再进入。只存在完整rawbank、SHA核验和真实索引覆盖均通过的任务才输出表；不完整的SMD28绝不形成部分设备宏平均。当前表只含PSM不表示外部补齐已完成。缺项是已登记训练/评分正在执行，而不是填NA后略过。

数值工作区入口：

队列最终收集前补充了一项身份保护：SWaT/SMD从历史helper读取参照后，先明确删除其中所有旧CATCH/PCA键，再只装入本次登记的CATCH seed2025及确定性PCA银行，并核验这两个唯一键；旧单机/旧seed不能参与新交集或新宏平均。PSM刻意保留原已封存的三个CATCH种子和原PCA。该保护没有新增训练、评分前向或指标矩阵。

```sh
PYTHONPATH=tmp/native_fraction/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m hybrid_tsad.lag_masked.external_common_axis --output results/lag_masked_external_comparison_v1/catch_common
```

只登记交集而不访问QUERY标签/指标：在同一命令后加`--plan-only`。只核验一个任务可加`--task PSM`。入口按任务和entity输出SHA幂等复用已经完成的CPU复算，不训练，不修改银行，不使用GPU。

每个新任务重新从完整MMA/候选的三种子Z/N/随机N银行、官方TimeRadar/TimeRCD/DADA、原LEFT、真实PCA与CATCH原生银行取同一交集，重新计算AP/ROC-AUC/VUS-PR/VUS-ROC；QUERY还按相同规则重算既有Z/U/S和已核验的原生TimeRadar/LEFT适配参照。各方法上下文、训练权限、可用时刻仍分列，端点相同不等于推理时刻相同。CATCH每个位置的评分只能在其所属完整原生窗末发布。

CPU产物入口：[公共正常训练](common_public_normal.md) · [公共冻结](common_public_frozen.md) · [QUERY](common_query.md) · [全精度逐行](common_entity.csv)。原始银行哈希和原轴/交集起止保留在CSV及逐任务JSON；汇总由真实完整设备分母决定。
