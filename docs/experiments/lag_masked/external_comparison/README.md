# 完整方法外部比较：权限分面与资产复用

本轮从b17f78d接续。外部完整方法比较是主要交付；内部冻结read训练对照另列，不代替主表。本轮已完成所登记的外部补齐和五个内部权限端点，交付完整四指标与已核验银行，不用诊断旁路0.813参与正式排名，不修改既有部署评分或按域选模型。

## 绝对结果与整组判断

[主要结论](RESULTS.md)先报告外部竞争力、混合/事件学习、权限干预和剩余缺口；工程回执另列。

- **目标正常训练**：[主表](public_normal.md) · [CSV](public_normal.csv) · [LaTeX](public_normal.tex) · [权限/种子/上下文/可用时间](public_normal_permissions.md)。包括LEFT、PSM已有CATCH、SWaT及完整SMD28新增CATCH、三域真实PCA；SWaT CATCH因尾部覆盖差异另在共同轴补表比较、完整MMA与候选的源初始化N/随机初始化N。N含正常源重放，不能与仅目标正常训练称为严格同曝光比较。
- **预训练/共享源冻结**：[主表](public_frozen.md) · [CSV](public_frozen.csv) · [LaTeX](public_frozen.tex) · [权限说明](public_frozen_permissions.md)。官方TimeRadar、TimeRCD、DADA与TEP+HAI共享源MMA/候选Z分别注明权限；官方预训练种子未随银行记录时不补造。
- **混合目标学习**：[同轴QUERY表](mixed_query.md) · [CSV](mixed_query.csv) · [LaTeX](mixed_query.tex) · [权限说明](mixed_query_permissions.md)。当前完整候选和完整MMA的Z/U/S是三种子；原生TimeRadar及LEFT项目适配银行经CPU重算后加入，不复制其他轴上的旧AP。
- [PCA已知正常训练的QUERY参照](normal_query_reference.md)和[原生TimeRadar已封存事件F参照](archived_event_reference.md)单列，不混称无标签U。

原公共轴和隔离QUERY逐任务起止、点数与正例数保留在[axis_registry.csv](axis_registry.csv)。SMD先逐机计算，再等权宏平均全部28台。所有四指标为[0,1]绝对值；有重复时报告样本SD，单次/确定性拟合无跨种子SD。主表中的runs是结果份数，training_seeds是已登记随机种子数；PCA为0个随机种子/1次确定性拟合，官方预训练为1个检查点/上游种子未记录。LEFT混合表的三个种子是适配随机种子，来自同一个目标正常训练父检查点，不是三份独立源模型。

## 已能作出的竞争力判断

候选没有建立整体外部领先。PSM源Z的AP为0.457521±0.012306，虽高于匹配完整MMA Z的0.442232±0.002581，仍低于官方TimeRadar的0.494071；在已知正常训练权限下，LEFT为0.577412、PCA为0.534686，候选源初始化N仅0.447639±0.001437。不同权限不能作严格源建模增量归因。

SWaT候选Z的AP为0.717008±0.015547，官方TimeRadar为0.734178、MMA Z为0.717543±0.000920。候选源初始化N为0.470866±0.152214，明显弱于完整MMA N的0.714388±0.000633；候选随机初始化N为0.725676±0.003868。这个正常学习退化保留原身份，不能用同权旁路成绩替代。

SMD候选Z在ROC/VUS上相对MMA有增量，AP为0.450201±0.004476，MMA Z为0.449525±0.001417；TimeRCD AP为0.474035，目标正常LEFT为0.499277。独立源检测与正常目标训练的差异同时涉及训练权限，不能单独解释为架构优劣。新增PCA结果和后续CATCH结果均按预登记规则加入，不据这些目标指标改参数。

QUERY上的混合适配也没有整体净收益：候选PSM/SWaT U的三种子AP分别为0.407874/0.660894，低于各自Z和S；SMD U为0.492690，比自身Z0.490032略高，但低于完整MMA U的0.501403和单种子项目原生TimeRadar U的0.529291。完整四指标取舍见表，不能只按AP把所有域结论合并。旧事件F另保留：PSM有事件监督局部正项，SWaT和SMD负项仍存在；本轮没有新F，不能把新权限U与旧F拼成已验证的新统一版本。

## 资产复用与明确缺项

[缺项登记](gap_ledger.csv)区分缺训练、缺评分和轴不兼容。不是把缺项笼统写NA：

1. 原公共外部TimeRadar/TimeRCD/DADA/LEFT/PSM CATCH/PCA，复用上一轮已核对检查点银行、端点范围与正例分母的正式CSV，输入见table_inputs.json。
2. `unified_lag_dev_v1`中PSM/SWaT原生TimeRadar Z/U/F，以及`timeradar_history_smd28_v1`中SMD28原生Z/U，共62份银行已核对原SHA、完整QUERY索引并独立复算四指标。名称明确为**TimeRadar骨干＋项目native continuation**：官方初始化、正常TEP+HAI源240步、decoder-only混合U2000；不是原论文官方U成绩。F保持原训练权限与历史身份。
3. 已归档LEFT PSM/SWaT普通重放U，共六份银行同样核对SHA并切到原QUERY重新计算。其源是**各目标正常前缀**而非TEP+HAI，作者网络宽度不同、训练预算不同；W192非重叠窗口逐位置离线评分，实际可用时间为所属窗口末点，延迟0..191。它们是带权限说明的外部参照，不是同源、同容量或同期可用的严格消融。
4. SWaT与SMD28的PCA已由作者工程中的真实PCA规则补齐：FIT-only scaler、正常FIT等距上限50000点、full-SVD累计方差95%、至多C−1维、原变量平均平方正交残差。没有用预测脚本冒名。注册与58行公共/QUERY结果见[baseline_completion](baseline_completion/registration.json)。
5. CATCH的SWaT/SMD28已完成29次作者完整训练和评分，无失败；原生尾部覆盖差异单列[共同端点补表](catch_common/README.md)，原轴结果不挪用。PSM保留旧三种子CATCH，新增各任务固定seed2025，SMD不挑设备。旧单机seed0不冒充新全28台；[真实入口、身份与成本](baseline_completion/COMPLETION.md)。
6. 未发现可直接覆盖完整SMD28的已归档LEFT混合U，当前仅纳入已核验的双域LEFT；本轮不据此自动开启新的LEFT全量适配矩阵。

## 复建

从已公开全精度CSV重建本目录三类表：

```powershell
$env:PYTHONPATH='src'
python -m hybrid_tsad.lag_masked.external_comparison build --published docs/experiments/lag_masked --output docs/experiments/lag_masked/external_comparison --supplement docs/experiments/lag_masked/external_comparison/supplemental_entity.csv --baseline docs/experiments/lag_masked/external_comparison/baseline_completion/entity.csv
```

在拥有私有权重/银行及原数据绑定的数值工作区，CPU重算原生TimeRadar与LEFT已封存银行：

```sh
PYTHONPATH=tmp/native_fraction/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m hybrid_tsad.lag_masked.external_comparison reuse --output results/lag_masked_external_comparison_v1
```

此步骤不前向、不训练；原68银行CPU复算13.92秒，AP/ROC独立计算最大差4.44e−16，原SHA与实际发布延迟记录在[supplemental_entity.csv](supplemental_entity.csv)及[reuse_witnesses.json](reuse_witnesses.json)。原本不同的上下文/预处理权限不会因为端点相同而消失。三域及旧机制银行均已有开发暴露，本轮不是盲测。CATCH/PCA新增成本另在baseline_completion记录，不能和本CPU复用混算。

最终在干净目录从公开全精度CSV重建17张表，数值最大差0；共同轴1856行无重复、逐任务分母和全部SMD28通过核对。[复核凭据](final_verification.json)。这属于结果复建，不声称从公开CSV可重新训练；权重重新评分和训练仍需要合法数据、原采样计划、作者固定环境与私有权重。补齐CATCH的29次完整作业共12.944855 A40进程小时，含启动/IO及共享卡负载；profile另有至少15.31秒。内部五权限作业2.865608进程小时另列，不能重复计入旧正式资产。

## CATCH共同轴补表入口（保留第一次主表）

已实现[原始银行重算入口及PSM实际核验](catch_common/README.md)。[预登记覆盖交集](catch_common/planned_catch_axes.csv)只由作者完整窗覆盖和既有评价轴决定：SWaT原public/QUERY右界944856均缩至943512，少1344点；SMD逐机核对192窗尾部，不以目标指标挑切分。原轴主表保持，CATCH银行全部封存后，补表已从所有纳入方法原标量银行切到该交集重新计算四指标，不能挪用原轴AP。

PSM交集恰与原轴一致，已实际重算69行；其中完整MMA/候选48个同轴行四指标误差0，公共方法12个汇总行最大误差2.22e−16。现在30任务已全部完成共同轴复算，SMD按28台完整分母宏平均。旧DADA个别QUERY尾部不覆盖，明确列逐任务exclusion，不补造分数或部分设备宏平均。以下CPU入口幂等复用已完成的任务：

```sh
PYTHONPATH=tmp/native_fraction/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m hybrid_tsad.lag_masked.external_common_axis --output results/lag_masked_external_comparison_v1/catch_common
```
