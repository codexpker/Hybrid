# 范围恢复模型 C 的统一论文实验证据

[完整论文正文](../../../../../manuscript/next_generation_20261115/lag_aligned_frft_unified_review.pdf) · [当前整组判断](JUDGMENT.md) · [固定矩阵与同轴配对](STATUS.md)

## 一、主流方法比较

[表一，公共四指标与权限](tables/table1.md) · [三张主表合并预览](tables/main_tables.pdf) · [各行完整精度与可用时间](tables/table1_long.csv)

相对完整 MMA，C 在 PSM 和 SMD 的公共四指标提升均在三个种子重复。完整 MMA 与 C 的公共 AP 在 PSM 分别为 0.4424、0.4851，在 SWaT 为 0.7193、0.7173，在 SMD 为 0.4542、0.4774。官方冻结 TimeRadar 的 AP 为 0.4941、0.7342、0.4450。相同公共评价点下，C 相对官方 TimeRadar 的 VUS-PR 差为 +0.064659、+0.018476、+0.050275，VUS-ROC 差为 +0.041664、+0.005587、+0.043254。PSM、SWaT 的点级 AP 与 ROC-AUC 仍低于 TimeRadar。CATCH 单列其覆盖交集。所有目标已有开发暴露。Z/U 使用既有目标正常缩放权限。

真实事件按事前定义的持续时间和相邻正常段比较。下表的数值为 C 减官方 TimeRadar 的事件内分数高于相邻正常分数的概率差，按事件等权。两个中等长度 SWaT 事件的效应不能推广到其余 33 个长事件。

| 数据集 | 少于32点 | 32至191点 | 至少192点 | 全事件 | 先按设备平均 |
|---|---:|---:|---:|---:|---:|
| PSM | +0.0156 (47) | +0.2711 (9) | +0.0550 (15) | +0.0563 | +0.0563 |
| SWaT | — (0) | +0.2593 (2) | −0.0627 (33) | −0.0443 | −0.0443 |
| SMD | −0.0312 (209) | +0.0188 (70) | +0.0412 (43) | −0.0107 | −0.00003 |

SMD 按全部 28 台等权，起始三分之一、持续三分之一、末段的差依次为 +0.0257、−0.0026、−0.0267。事件后正常分数高于事件前正常分数的概率差，在 PSM、SWaT、SMD 分别为 +0.0026、+0.1103、+0.0103。该量反映恢复区间残留排序。三域变量数分别固定为 25、31、38，无法分离变量数与数据域的效应。没有独立阈值，无法据此给出真实报警延迟、召回率或误报率。

[事件与分段统计](events/events.csv) · [每设备配对](events/event_device_pairs.csv) · [持续时间分组](events/duration.csv) · [每事件差值](events/event_pairs.csv) · [排序相关](events/spearman.csv) · [案例选择及六幅图](events/cases.csv) · [全部银行身份](events/banks.csv)

三种新增外部作者架构均已完成三域 30 项，含完整 SMD28。按 PSM、SWaT、SMD 顺序，TranAD 的目标正常训练 AP 为 0.4592 / 0.1191 / 0.3962，Anomaly Transformer 为 0.2808 / 0.1225 / 0.0515，GDN 为 0.4156 / 0.1270 / 0.4202。Anomaly Transformer 在每个 100 点块到齐后回填分数；GDN 按正常验证误差校准。三者使用本文预设训练预算，未导入论文数值。[代码版本与权限](PROTOCOL.md)

## 二、目标适配与两阶段学习

[本轮封存进度与完整分母配对差](STATUS.md) · [表二，隔离 QUERY 的绝对指标](tables/table2.md) · [三种子 U 配对](../u_repeats/tables/table2_original_effects.md) · [新增及归档 F 的同设备、同种子配对](fewshot_pairs.csv)

完整 C 在 SMD28 上 U−Z、U−S、C-U−MMA-U 的平均 AP 差依次为 +0.0123、+0.0139、+0.0176。PSM 上 C-U 比 MMA-U 高 0.0356，但比自身 S 低 0.0136。SWaT 的 U−S AP 为 +0.0003，ROC-AUC 为 −0.0044。普通无标签更新的净收益具有数据域边界。

归档 seed2025 F 的 PSM、SWaT、SMD10 AP 经同轴复算，MMA 为 0.572026 / 0.781505 / 0.535337，C 为 0.519802 / 0.774182 / 0.584506。PSM 的 C-F 比自身正常支持高 0.0322，比同权限 MMA-F 低 0.0522。SMD10 的 C-F 比正常支持高 0.0262，但仅 3 台提高、6 台下降、1 台持平，最大正项设备贡献正差总和的 55.5%。新 F 重复固定同一支持事件，只检验训练种子稳定性。PSM 已有三个匹配种子，C 的 F、正常支持和随机初始化 F 平均 AP 分别为 0.5342、0.4892、0.4471，完整 MMA F 为 0.5532。SWaT 的三种子 C-F 相对正常支持下降 0.0091，相对随机初始化 F 下降 0.0302。

已经齐备的双域正常训练比较显示，C 从头训练与多源初始化后训练的公共 AP 在 PSM 为 0.4997 / 0.4670，在 SWaT 为 0.7378 / 0.7147。完整 MMA 的对应数值为 0.4879 / 0.4504 和 0.7371 / 0.7156。后续正常训练的配置完全匹配，PSM/SWaT 未显示多源初始化的 AP 收益。SMD28 使用整组设备与重复齐备后的配对结果，见[分域裁定](JUDGMENT.md)。

常规 N 的两个初始化均只读取目标正常 FIT，按独立正常 SELECT 选择检查点。旧 SWaT N 含源重放，见正文附录 B。仅在同域所需设备和三个种子的指标均已封存时纳入三种子表。单设备结果和模型、评分摘要在 [端点快照](entity.csv)。历史审查遗漏的完整 SMD28 多源 LEFT 银行已找到并从原分数复算。以固定 seed2025 的共同 QUERY 点，LEFT 源重放 U 与 C-U 的 AP 在 PSM 为 0.5980 / 0.4947，SWaT 为 0.7861 / 0.7873，SMD28 为 0.5766 / 0.5295。LEFT 使用维度专用源网络和原生离线 W192 读出，分数最多晚 191 点到达。PSM/SWaT 源为 TEP+SMD，SMD 源为 TEP+HAI；训练曝光与 C 不同。SMD 按每台共同覆盖区间重算，原完整 QUERY 成绩保留。[完整三域适配参照、逐机差和权限](left/RESULTS.md)。TimeRadar 骨干加项目续训保留项目适配权限。见[历史外部适配审查](../../external_comparison/RESULTS.md)。

## 三、结构消融和机制

[表三，八种结构的绝对四指标](tables/table3.md) · [原配平时序结果](../propagation_timing/RESULTS.md) · [相同候选集合排名](localization.csv) · [逐记录定位](localization_records.csv.gz)

复核保持同一记录、权重、视图、合法物理滞后和可估计条件。对双方使用相同的非自身候选，要求末 patch 候选合法，至少 16 个历史共同可见样本，双方方差为正。在真实候选也满足条件的视图中，历史相关在 lag 4/8/16 均排第一；注意力第一率按原银行、种子及噪声层等权为 0%、3.57%、0%。固定真实发送端后，在可比较滞后中注意力第一率为 0%、31.00%、0%。CSV 另存全部合法候选及各层分母；生成器身份只用于诊断。两套配平银行的未知位置系统 AUC 为 0.4994、0.5002。八点 0.35σ 弱变化和合法平台保留原难度。真实公共检测的重复增量尚不能归因于对微弱时滞违规的选择性检测。

## 复建与补充矩阵

[已登记资产与逐端点初始化核验](asset_inventory.csv) 包含全部 516 个计划条目。已完成条目核对精确源初始化或对应种子随机初始化、新鲜优化器、正常窗口计划、固定事件支持计划、权重和银行摘要。未完成条目保留状态。旧正常 N 的源重放权限与新目标单独 N 分列。SOURCE SELECT 选中权重及 seed2025 正式 F 直接复用原身份。


[固定协议](PROTOCOL.md) · [稿件与构建入口](../../../../../manuscript/next_generation_20261115/README.md)

从仓库根目录执行。原模型、计划与大文件评分银行沿用项目服务器归档。四个 worker 取不同的序号 0–3。训练只读合法训练数据。指标收集器只接收带有完成回执且摘要相符的银行。

~~~sh
python -m hybrid_tsad.lag_masked.range_paper_train --worker 0
python -m hybrid_tsad.lag_masked.range_paper_external TranAD
python -m hybrid_tsad.lag_masked.range_paper_external AnomalyTransformer
python -m hybrid_tsad.lag_masked.range_paper_external GDN
python -m hybrid_tsad.lag_masked.range_paper_collect --watch
python -m hybrid_tsad.lag_masked.range_paper_inventory
python -m hybrid_tsad.lag_masked.range_paper_left
python -m hybrid_tsad.lag_masked.range_paper_events results/lag_masked_range_paper_v1/events
python scripts/range_c_left_tables.py
python scripts/range_c_paper_status.py
python scripts/range_c_main_tables.py docs/experiments/lag_masked/range_restoration/paper_completion/tables --pdf
python scripts/build_range_c_review.py --refresh-source --pdf --output tmp/range_c_unified
~~~

构表输入 entity.csv 为服务器 results/lag_masked_range_paper_v1/entity.csv 的已封存快照。训练矩阵为 360 个目标单独正常训练、156 个少事件和正常支持补项。新增代表性外部目标正常训练共 90 个端点。每个结果的指标均针对实际时间轴计算。既有 C 的三种子 Z/S/U 和原归档外部模型保持原身份。
