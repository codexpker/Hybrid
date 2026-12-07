# 同一冻结版本的表图入口

所有主表从全精度CSV经同一脚本生成。四指标为原始[0,1]单位；样本标准差跨训练种子，不能当作设备标准差或置信区间。无逐域选择版本。

1. 公开检测：[Markdown](table1_public.md) · [CSV](table1_public.csv) · [LaTeX](table1_public.tex)；[训练权限、可用时间与有效种子/设备数](table1_permissions_and_statistics.md)。
2. 同模型Z/U/S/N/F：[Markdown](table2_target.md) · [CSV](table2_target.csv) · [LaTeX](table2_target.tex)；[同种子配对差](paired_seed_summary.md)。SMD全体28台与F合格10台分列，F的Z/U参照使用同10台。
3. 结构与机制：[结构](table3_structure.md) · [CSV](table3_structure.csv) · [LaTeX](table3_structure.tex)；[机制分层](table3_mechanism.md) · [机制概览](table3_mechanism_summary.md) · [同权配对](mechanism_paired_effects.md)。结构/读出控制仅2025种子；完整基础/候选源机制3种子；双域适配机制2025种子。

设备与正常学习附件：[逐设备绝对值](smd_device_absolute.md) · [逐设备/种子差](smd_device_pairs.md) · [设备三种子平均差与SD](smd_device_seed_mean.md) · [设备收益集中度](smd_gain_distribution.md) · [正常FIT/SELECT面板](normal_diagnostic_summary.md)。集中度表的AP_device_sd是设备差的离散程度，不是训练种子SD。正常面板MSE为预处理量纲、固定诊断遮挡，不是部署误报率。

图：[完整架构](architecture.svg) · [源学习曲线](source_learning.png) · [三种子SMD公共/QUERY差](smd_public_query.png) · [适配配对](adaptation_pairs.png) · [原银行机制](mechanism_archived_exposed.png) · [旧重抽样](mechanism_resampled_same_assumptions_exposed.png) · [预热丢弃的新抽样](mechanism_fixed_same_process_warmup_discarded.png)。

复建（仅CSV，无GPU、权重、原始序列）：

~~~sh
python scripts/build_lag_masked.py --root docs/experiments/lag_masked
~~~

完整科学判断见[RESULTS](RESULTS.md)。银行与权重身份在identities.csv、source_models.csv和adapted_models.csv，原始资产按既有权限保留，不随Git发布。本轮没有生成新的PDF。
