# V11 实验完整性复核

结论 **WARN**。Codex 原生独立上下文只读审阅，review_independence = same-family，acceptance_status = provisional。审阅覆盖生成的底表、执行代码和当时成稿的真实结果部分。其后完成报告及以下补验，保留原判定。无新论文主张。

|项|审阅判定|证据与范围|
|---|---|---|
|A 真值|WARN|tf_adaptive/real.py 第 145–169、454–466 行在封存后读标签。SKAB 使用 anomaly，SMD、PSM、SWaT 沿用归档访问器。公开包不能证明私有标签的内容与访问历史。原 gate 检查封印、训练和错排，未在开标签瞬间重复散列每个原分片。|
|B 分数|PASS|lag_masked/external_common_axis.py 第 37–52 行，tf_pool/paired.cpp 第 12–37 行和 score.py 第 79–98 行。原始 logit 直接排名，经验工作点不拆并列，源阈值来自 511 个 SELECT 正常末点。|
|C 结果|PASS|初版 39 个底表摘要与 51 条训练、60 个状态、240 行公开和 120 行 QUERY 相符。审阅者从分片复算 13 项单位指标、13,029 条受控逐种子汇总中的 9 项指标，最大差为 0。另重算 1,104 条 SMD、SKAB、M 的 AP 差与区间，最大误差 5×10⁻¹⁶。|
|D 接线|WARN|train.py 第 83–115 行，panel.py 第 89–160 行的分配、屏蔽、限幅和回放均实际接通。最初单测只翻转了已提取特征，密集 VUS 单测也未纳入主回执，后续补验见下。|
|E 范围|PASS|三种子、四域、两主种子与 QUERY 重叠均明确列出。reproduce.py 第 42–100 行独立路径为抽样重载。|
|F 类型|PASS|真实公开和 QUERY 属于 real_gt。banks.py 第 13–73 行、controlled.py 第 160–210 行的生成背景和干预属 simulation_only。|

## 补验及限制

- [verification.json](verification.json) 保存 60 个终点在 12 个 8 通道合成输入上联合置换的结果。直接更换输入和观测掩码的位置、保持 DN-Read 历史遮挡固定于槽时，最大差 .030999。原因是 [tf_multiscale/model.py](../../../src/hybrid_tsad/tf_multiscale/model.py) 第 124–141 行为每个槽分配固定的五组历史视图。数据、有效位和视图掩码一起搬移后最大差 7.16×10⁻⁷ 以内，显式掩码与对应 NaN 完全等价。不能宣称任意调换输入列天然不影响原预测函数。正式轴没有更改列顺序。首次仅换输入及有效位的检查提前失败，三个进程共约 12 秒。
- 同一补验调用 reproduce.test_ranges，含首尾、密集邻接、跨块短事件和并列值的 4,097 点序列，以及 7 个连续块重采样副本，VUS-PR/ROC 与历史实现逐项误差在 10⁻¹⁰ 内。重跑与置换的合计成本见 cost.csv。补充 verification 后共 40 个底表。另见 [postcheck.json](postcheck.json)，在导出后重读所有 978 个评分文件与回执、6 份轴、6 个缓存、201 个错排文件、51 个权重和轨迹及 60 个 SELECT 阈值，全部一致。该复核不等同于读取标签时的外部审计。源阈值沿用 V9 对 FP32 分数矩阵直接计算线性 Q95，预先将分数转为 float64 后复算最大差 5.96×10⁻⁸。FIT 分位标尺按协议用 float64。
- [独立回执](independent.json) 中 controlled.py 为 c74a6d637d3b37c936309d9a040f0b0fd75e5c82e455b6d534382f6a7c757faf。首次受控汇总因受控诊断行缺少排序用的 model 名失败。[最终脚本](../../../src/hybrid_tsad/tf_adaptive/controlled.py) 为 81e30250f03afce8fbe35d1a71f8ab7aadd4a9ee0f135be72c0ff39ac86504fa，补入 model=model 后从同一封存银行重算。独立重载不依赖此汇总脚本。首次与成功进程耗时分别约 230、180 秒，见 [processes](processes.csv)。没有新增模型更新。
- 独立图审阅建议补充分母、方向与样本数，避开重叠标记，并提供阶段数值。成图已在图例和图注更新，另附 phase_means.csv 和 contributions.csv。图示不替代配对区间。
