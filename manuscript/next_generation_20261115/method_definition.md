# 当前研发主体：范围恢复的滞后对齐分数阶时频掩码模型 C

多变量检测既需要保留真实滞后与耦合，也需要避免新增读取通过表示幅度改变重构头的工作范围。C 对同视图、原时间轴对齐的分数阶读取实施范围恢复，沿用完整 MMA 的正常源学习、普通目标重放及固定五组遮挡窗末评分。正文以[完整数学定义](../../docs/experiments/lag_masked/range_restoration/METHOD.md)与[三种子公开证据](../../docs/experiments/lag_masked/range_restoration/confirmation/RESULTS.md)为入口，组织外部比较、同版目标学习、结构和机制三组实验。[当前三种子 U 与组内 value 对照合同](../../docs/experiments/lag_masked/range_restoration/u_repeats/METHOD.md)用于区分源端增量、源续训和额外目标数据，并检验组内变量特异绑定。C 的研发身份与上线和投稿判断独立。原 R0、A、B 及下列历史实验保留原身份。

12 月 5 日进入用户指定的单一新候选。[完整数学定义](../../docs/experiments/lag_masked/METHOD.md)与[固定训练/评价合同](../../docs/experiments/lag_masked/PROTOCOL.md)为当前入口。MMA 实际完整编码器、互补遮挡、共享重构头及原生 patch 对比项已接入；共同分数阶坐标仅作用于同视图可见、原时间轴对齐的候选。部署固定五组互补遮挡下末点绝对残差加共享嵌入余弦偏离的变量平均。三组固定实验及三种子重复已于12月7日完成，[完整证据与判断](../../docs/experiments/lag_masked/RESULTS.md)和[表图](../../docs/experiments/lag_masked/TABLES.md)为当前入口。PSM源检测/事件监督有局部支持，但弱变化、独立时频/关系/lag和跨域U/F优势尚未建立；不据矩阵完成宣称方法成立，也不自动替换4c工作参照或追加训练。

## 目标学习的源读取函数保持检验

当前完整模型的目标学习可能改变实际读取重构增量，即使read参数固定。固定源encoder/read/head后，以学生基础重构加停止梯度的源重构差值进行适配，原MMA损失和学生embedding评分不变。[完整定义与匹配结果](../../docs/experiments/lag_masked/retained_increment/RESULTS.md)显示：这种操作能挽回PSM/SWaT的部分AP退化，但尚未形成两域AP净适配；SMD28有小幅宏平均目标收益，同时设备中位AP差略负，并低于原U四项。固定增量仍不保证系统延迟能力保持，弱变化仍缺支持。因此该规则保留为功能对照，不作为默认适配或独立贡献；源公共Z及既有F保持原身份。混合目标数据是否有用须同时比较自身Z、同权限S、原U和完整MMA U，不能仅用正常重构下降判断。

## 正常重构范围约束的固定开发比较

[设计合同](../../docs/experiments/lag_masked/reconstruction_constraint_design/CONTRACT.md)借鉴 IGAD 当前副本的幂等与收紧梯度结构，使用真实正常源约束完整遮挡模型的重构，混合 U 的目标项为函数输出范围约束。正式结果沿用原五组 mask 的异常分数。12 月 8 日完成正常源端匹配训练及三域 U/S。正常 SELECT 在 M1 与 R1 均选中共同 warm 初态，第 4,000 步的正常风险较高。R1 约束 U 的 AP 在三域均低于自身 Z 和同 Z 普通自重构 U。它在 SWaT 对共享 S 有局部收益，原八点弱变化表现仍接近随机。证据支持将该规则作为开发对照保留。[整组结果](../../docs/experiments/lag_masked/reconstruction_constraint_design/core_results/RESULTS.md)

以下保留此前方法和资产的历史身份。4c907711 为工作参照，新候选不复用它的分数冒充新结果。

---

# Working reference and archived innovation-correlation development

The complete working parent remains4c907711 ([parent definition](../../docs/experiments/protected_peer_state/METHOD.md)). The current bounded [rank-two marginal-preserving innovation correlation](../../docs/experiments/innovation_correlation/METHOD.md) and [fixed results](../../docs/experiments/innovation_correlation/RESULTS.md) are complete development evidence, not an automatic replacement of that parent. R/G and readability are closed as archived work; no F or additional formal matrix is launched.

## Archived cross-background definition and closure

The archived cross-background definition is [cross-background representation and single logit](../../docs/experiments/source_discrimination/cross_background/METHOD.md), with [fixed development protocol](../../docs/experiments/source_discrimination/cross_background/PROTOCOL.md).

The working parent remains4c907711. C880 and its complete public/U/S package are finished as a separately identified experiment: source proxy discrimination and delay retention did not establish general real AP gains; source-only S exposed domain-dependent target-data effects. [C880 closure](../../docs/experiments/source_discrimination/C880_RESULTS.md)

That archived round trained a shared native detector initialized only from compatible4c encoding weights. It reads raw history/current tokens and physical-lag relationships, not an old NLL. True normal source windows and proxy disruptions define the source task; preserving views are not certified normal. R/G share architecture and matched qualified exposure. Target U adds actual H/Y time correspondence, not normal labels.

That archived authorized package comprised two source fits, public Z on PSM/SWaT/SMD28, four PSM/SWaT U and two shared S. It completed on 4 December 2026, ahead of the 5 December development milestone. The [results](../../docs/experiments/source_discrimination/cross_background/RESULTS.md) do not support replacing the working parent: new public Z is substantially worse, while PSM R-U has only a limited same-version positive and SWaT R-U does not exceed S. No new SMD U/F, extra seed, coordinate ablation or claim of complete-method maturity is made. [Earlier native definition](method_definition_native_archived.md) and all historical models remain archived under their own identities.

The bounded [frozen-representation readability diagnostic](../../docs/experiments/source_discrimination/cross_background/readability/CONCLUSION.md) completed on 4 December. Known-location probes show limited signal, while unknown-location probes remain weak. This does not promote R/G to the main method or change any model definition. The working parent remains4c; this diagnostic ends without starting a new model or adaptation package.

## 读取后的表示范围与重构证据

共享 MMA 编码器将每个可见视图映射至归一化表示。基于原时间轴对齐的分数阶读取提供变量关系信息，但直接相加允许重构头依赖新的幅度范围。已有 SWaT 正常学习中，重构误差下降和事件证据衰减同时发生。将同视图的读取后表示缩放至编码器范围，检验幅度变化是否参与这一退化。该操作保留分子梯度、合并表示的方向、原滞后候选与重构头。残差和 patch 偏离仍使用同一原观测和五组固定遮挡评分。源和目标阶段沿用重构与原生 patch 训练，少事件阶段保留统一分数的事件排序。

完整基础、原加法读取和范围恢复匹配正常源初始化及优化权限。固定坐标、自身与零滞后四臂检验新增读取的信息来源。正常拟合、固定权重干预和表示范数各承担解释证据，联合判别与迁移的判断以公开四指标、同轴 Z/S/U/N/F 与原机制为依据。

幅度界在匹配训练和目标更新后成立，重构头与读后方向仍有学习自由度。公共 PSM、SMD 相对完整 MMA 的四指标均升，PSM 对原加法的 AP 变化很小。SMD 相对原加法的 AP 增加 0.018834，另外三项下降。SWaT 正常 N 的 AP 损失部分收回，仍低于自身 Z 和匹配基础 N。混合 U 在两域均未同时改善自身 Z 和共享 S，F 的事件与源初始化增量限于 PSM。弱变化与系统延迟未建立独立增量。合法 value 置换、固定坐标以及跨变量对照的结论依其各自证据范围解释。该实验支持归档范围控制的实际影响，统一方法贡献仍需检测和目标学习的进一步证据。[数学定义](../../docs/experiments/lag_masked/range_restoration/METHOD.md) · [整组结果](../../docs/experiments/lag_masked/range_restoration/RESULTS.md)

固定 C 的匹配重复确认了 PSM 与 SMD28 相对 MMA 的四指标公共增量，SWaT 仍有指标代价。C 相对加法读取在三个目标均有重复 AP 增量，其他指标须按目标和种子解释。SMD28 的同版混合 U 四指标均高于自身 Z、同曝光 S 和匹配 MMA U。SMD10 的少事件适配有宏平均增量，设备配对显示事件作用集中，源初始化效应覆盖更多设备。完整 QUERY 的合法 value 置换未支持正确 K/V 对应的稳定 AP 优势。原弱变化、额外时滞与合法平台保留各自的机制证据和边界。适配比较的训练种子为 2025。[固定方法的三种子和同版 SMD 证据](../../docs/experiments/lag_masked/range_restoration/confirmation/RESULTS.md)
