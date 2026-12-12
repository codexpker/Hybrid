# 当前研发主体：范围恢复的滞后对齐分数阶时频掩码模型 C

多变量检测既需要保留真实滞后与耦合，也需要避免新增读取通过表示幅度改变重构头的工作范围。C 对同视图、原时间轴对齐的分数阶读取实施范围恢复，沿用完整 MMA 的正常源学习、普通目标重放及固定五组遮挡窗末评分。正文以[完整数学定义](../../docs/experiments/lag_masked/range_restoration/METHOD.md)与[三种子公开证据](../../docs/experiments/lag_masked/range_restoration/confirmation/RESULTS.md)为入口，组织外部比较、同版目标学习、结构和机制三组实验。[当前三种子 U 与组内 value 对照合同](../../docs/experiments/lag_masked/range_restoration/u_repeats/METHOD.md)用于区分源端增量、源续训和额外目标数据，并检验组内变量特异绑定。C 的研发身份与上线和投稿判断独立。原 R0、A、B 及下列历史实验保留原身份。

**坐标与滞后的匹配证据。** 补齐保留跨变量读取的同步时域对照后，完整方法相对该对照的 AP 变化在 PSM、SWaT、SMD 为 +0.0036、−0.0048、+0.0101。仅 SMD 四指标均在三次重复中提高，AP 交互在一次重复中略负。独立于前期选型的 SKAB 试验台上，完整方法 AP 为 0.6721，同步时域为 0.6782。保留幅度控制作为实现选择。结构增量、时滞选择性与跨域泛化分别判断。[完整比较和逐机结果](../../docs/experiments/lag_masked/range_restoration/factorial/README.md)

当前配平的两套冻结诊断中，C 的系统时序 AUC 为 0.4994 和 0.5002。以已知生成关系计算的全变量条件残差分别为 0.6728 和 0.6605。共同可见历史可定位真实边时，训练读取很少将真实边排在首位。该证据把生成关系可辨识性与现有阅读和评分的能力区分开。[配平四格及逐变量证据](../../docs/experiments/lag_masked/range_restoration/propagation_timing/RESULTS.md)

模型对每个外层遮挡视图先在原时间轴取合法 lag 切片，再在同一 patch 的共同分数阶坐标下读取变量响应。若 MMA 编码为 \(e\)、读取为 \(r\)，重构头输入为 \((e+r)\sqrt{(\|e\|^2+10^{-4})/(\|e+r\|^2+10^{-4})}\)。每个隐藏位置只使用它在相应视图中的预测。源端等权学习 TEP、HAI 的重构与原生 patch 对比目标。U 加入固定目标曝光，S 保留相同源曝光作为对照。事件 F 从各自 Z 独立适配，使用同一部署分数排序。公开表分列训练权限，目标表分列训练种子与设备，机制表区分系统分数和已知接收变量诊断。

三种子公开检测支持 C 在 PSM、SMD 相对完整 MMA 的四项增量，SWaT 保留代价。三种子同版目标比较显示，SMD28 的普通 U 相对 C-Z、同曝光 C-S 与 A-U 均有重复的四指标提升，额外目标数据的 AP 交互为 +0.003439。PSM 的 C-U 优于 A-U，AP 三种子均低于 C-S。SWaT 混合学习随指标取舍。少事件实验在原固定支持事件上重复训练，同时比较正常支持与随机初始化；SMD 的分母限于原合格十台。组内均值匹配对照保留多变量信息和组间选择，C 在 SMD 公共检测和固定平台违例上具有增量。原弱变化与额外延迟尚无系统增量。以上结论限于已有开发暴露的目标和机制银行。[三组结果与逐机依据](../../docs/experiments/lag_masked/range_restoration/paper_completion/RESULTS.md)

固定 C embedding 的四格进一步区分了可用 peer 与冻结预测器能否利用它。两份同过程银行上，开放 peer 将已知正常生成过程参照的系统延迟 AUC 提高约 0.035，冻结 C 的同权结果近零。原八点弱变化的系统证据仍不足。接收变量条件遮挡的独立开发采用新输出身份，C 的同版目标适配结果保留原身份。[四格诊断](../../docs/experiments/lag_masked/range_restoration/receiver_visibility/DIAGNOSIS.md)

[普通归一化对照](../../docs/experiments/lag_masked/range_restoration/normalization/README.md)已在三个源种子和全部目标公共轴完成。C 仍为研发主体，范围恢复与 L2 的检测均值非常接近，不能主张独立公式创新。

## 历史版本和研究对照

原 R0 的[完整数学定义](../../docs/experiments/lag_masked/METHOD.md)、[固定训练与评价](../../docs/experiments/lag_masked/PROTOCOL.md)、[结果](../../docs/experiments/lag_masked/RESULTS.md)与[表图](../../docs/experiments/lag_masked/TABLES.md)保留。R0 的 PSM 源检测与事件监督有局部支持，弱变化、独立时频与滞后以及跨域 U/F 优势尚缺证据。4c 保留为历史工作参照。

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
