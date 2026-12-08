# 当前执行定义：滞后对齐的分数阶时频掩码模型

12 月 5 日进入用户指定的单一新候选。[完整数学定义](../../docs/experiments/lag_masked/METHOD.md)与[固定训练/评价合同](../../docs/experiments/lag_masked/PROTOCOL.md)为当前入口。MMA 实际完整编码器、互补遮挡、共享重构头及原生 patch 对比项已接入；共同分数阶坐标仅作用于同视图可见、原时间轴对齐的候选。部署固定五组互补遮挡下末点绝对残差加共享嵌入余弦偏离的变量平均。三组固定实验及三种子重复已于12月7日完成，[完整证据与判断](../../docs/experiments/lag_masked/RESULTS.md)和[表图](../../docs/experiments/lag_masked/TABLES.md)为当前入口。PSM源检测/事件监督有局部支持，但弱变化、独立时频/关系/lag和跨域U/F优势尚未建立；不据矩阵完成宣称方法成立，也不自动替换4c工作参照或追加训练。

## 目标学习的源读取函数保持检验

当前完整模型的目标学习可能改变实际读取重构增量，即使read参数固定。固定源encoder/read/head后，以学生基础重构加停止梯度的源重构差值进行适配，原MMA损失和学生embedding评分不变。[完整定义与匹配结果](../../docs/experiments/lag_masked/retained_increment/RESULTS.md)显示：这种操作能挽回PSM/SWaT的部分AP退化，但尚未形成两域AP净适配；SMD28有小幅宏平均目标收益，同时设备中位AP差略负，并低于原U四项。固定增量仍不保证系统延迟能力保持，弱变化仍缺支持。因此该规则保留为功能对照，不作为默认适配或独立贡献；源公共Z及既有F保持原身份。混合目标数据是否有用须同时比较自身Z、同权限S、原U和完整MMA U，不能仅用正常重构下降判断。

## 已定义、尚未执行的正常重构范围约束候选

执行状态更新（12月8日）：该定义现已进入[固定核心开发](../../docs/experiments/lag_masked/reconstruction_constraint_design/EXECUTION.md)，真实标尺和两条源训练已启动；以下“未执行”保留为12月7日定义冻结时的状态。本文尚不将运行中候选写成已验证方法。

本轮仅完成[设计合同](../../docs/experiments/lag_masked/reconstruction_constraint_design/CONTRACT.md)，不将它写成已验证主方法。借鉴IGAD当前副本的幂等/收紧梯度结构，在完整遮挡算子上保持真实正常源的重构锚定；混合U只施加输出范围约束，不把目标原观测直接当正常自重构标签。复制的是每步当前模型，不是旧源教师；固定源FIT收紧标尺、确定mask复合和混合目标语义是明确的项目适配，非官方逐式复现或原创公式主张。部署仍沿原五mask评分。恒等/常数及异常稳定点反例均保留；范围约束有效性、时频/关系独立贡献和U净收益尚待最小四臂及同Z普通U/S证据。本轮不执行源/U/F/种子/目标评分，旧结果与外部主表保持不变。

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
