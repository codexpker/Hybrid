# 研究范围与原方案对应

## 唯一活跃逐日计划（截至 12 月 19 日）

| 节点 | 当前研究任务 | 实际进度 |
|---|---|---|
| 12 月 2–3 日 | 端点接收变量条件检测、正常源学习及开发验证 | 12 月 2 日完成。固定正常水平约束与杠杆保护，验证接收变量真值隔离、正常条件均值和不确定性。[定义](experiments/receiver_conditional/METHOD.md) |
| 12 月 4 日 | 历史关系支持的源判别学习与混合适配 | 已完成完整可微学习及全部目标的固定核心比较。普通 U 在 PSM 改善自身 Z，额外关系监督与保留项未形成有意义的增量。[整组结果](experiments/source_discrimination/RESULTS.md) |
| 12 月 5 日 | 跨背景检测对象与目标时间配对学习 | 12 月 4 日提前完成：单一 logit、R/G 源训练、三域公共 Z、双域 U/S 与机制检查。真实 Z 明显弱于工作父；PSM 的 R-U 有局部目标贡献，SWaT 未超过 S。固定开发包已结束，不自动加搜索。[整组结果](experiments/source_discrimination/cross_background/RESULTS.md) |
| 12 月 5 日前 | 冻结表示的关系可读性研发定位 | 12 月 4 日完成：R 的已知位置头有有限信号，未知位置读出仍弱；小样本拟合成功不代表泛化。结束 R 的后置读出抢救，下一版仅优先处理关系读取到逐变量融合接口。本项不启动下一轮训练。[一页结论](experiments/source_discrimination/cross_background/readability/CONCLUSION.md) |
| 12 月 4–6 日 | 固定 C880 的真实 Z/U 与共享源续训 S | 12 月 4 日完整完成。C 的公共 AP 未建立源增量；PSM 有目标学习收益但普通 U 的 AP 更高；SWaT 保留 U 的 AP 增量可由 S 解释；SMD 保留 U 低于自身 Z 和普通 U。延迟保持有局部证据，弱变化与稳定综合检测优势仍未成立。本轮按固定范围结束。[整组判断](experiments/source_discrimination/C880_RESULTS.md) |
| 12 月 5–6 日 | 父创新边际保持的跨变量相关开发比较 | 12 月 5 日完成：固定 rank2 源训练、三域 Z、双域 U/S 与原机制。边际保持及正常源拟合通过；真实排序收益不一致，正确对应未胜过打乱控制。保留4c，不自动进入新正式矩阵。[整组结果](experiments/innovation_correlation/RESULTS.md) |
| 12 月 5 日 | 滞后对齐的分数阶时频掩码模型：实现与启动 | 按时完成固定MMA实现、必要隔离/数值核验和源训练启动；三个种子的匹配源与首种子结构源臂均已完成。[固定定义](experiments/lag_masked/METHOD.md) |
| 12 月 6–8 日 | 同版本首套公开、Z/U/F/N/S及必要结构矩阵 | 12月7日00:32完整完成：2109/2109项、三个匹配种子、全部SMD28及原F合格10台；无失败、无剩余任务。PSM源/F有可重复局部收益，SMD有指标取舍；稳定弱异常、独立结构贡献与跨域U/F优势尚未建立。固定包结束，不自动追加矩阵。[整组判断](experiments/lag_masked/RESULTS.md) |
| 12 月 7 日 | lag_masked冻结权重排序归因 | 已完成SWaT固定2025种子Z/N/U原QUERY分项、同权旁路、评分表示控制及源/机制K/V检查。主要损失位于读取重构增量，未将旁路改为部署；仅提出下一轮最小匹配因果对照，本轮不训练。占用既定证据解释的提前量，不顺延审阅节点。[简明归因](experiments/lag_masked/attribution/REPORT.md) |
| 12 月 7–8 日 | 外部完整方法主比较与冻结read权限验证 | 12月7日完成固定包：CATCH/PCA的SWaT及完整SMD28已补齐，三权限外部面板与全方法共同轴重新计算；原生TimeRadar/LEFT混合银行复核复用。五个冻结read端点及机制/事件评价全部完成；SWaT N部分恢复，U未形成一致净收益，PSM近原状；冻结read不固定Delta函数。当前方法尚无整体外部领先，旧F保持原身份，无新源预训练/F/SMD适配。所有负项及覆盖缺项保留，本轮结束不自动加训练。[整组判断](experiments/lag_masked/external_comparison/RESULTS.md) · [权限结果](experiments/lag_masked/read_permissions/REPORT.md) |
| 12 月 7–8 日 | 保留源读取重构增量的混合适配 | 12月7日完成：31个U/S均2000步，60份QUERY、31份函数交换和31份原机制封存。PSM/SWaT主要恢复部分退化，AP仍未胜自身Z/S；SMD28相对Z/S四项宏均值略正，AP中位差略负且原U四项更好。仅保留功能对照，不设默认U；原弱变化、machine-3-4延迟负项及全部事件保留。无新源/N/F/种子，不启动下一矩阵。[一页判断](experiments/lag_masked/retained_increment/CONCLUSION.md) · [完整结果](experiments/lag_masked/retained_increment/RESULTS.md) |
| 12 月 7 日 | 正常重构范围约束的一次方法设计收敛 | 已完成：解决本轮“训练约束怎样对应混合输入与原部署分数”的定义问题；新增检测证据为0，仅CPU图/隔离和退化反例核验；IGAD式范围约束能否改善真实排序、时频/关系必要性和混合净收益仍未获支持；下一项若经后续授权执行，将用完整MMA/读取×原目标/同约束四格、同Z普通U及S区分已有约束、读取和目标数据的作用。本轮不启动正式作业，不扩展候选，不顺延11—12日节点。[合同与边界](experiments/lag_masked/reconstruction_constraint_design/README.md) |
| 12 月 9–10 日 | 冻结证据与研究正文 | 原矩阵三组表图、证据和判断已于12月7日整理；当前授权的外部补齐与权限对照另列上行，后续将实际结果纳入研究正文，不用排版完成代替方法成熟度。[证据入口](experiments/lag_masked/TABLES.md) |
| 12 月 8 日 | 固定正常范围约束单种子核心开发 | 已完成：94 个正式训练端点、210 份评分银行、94 个机制端点。两条源正常 SELECT 均选第 0 步。R1 约束 U 的三域 AP 均低于自身 Z 与同 Z 普通 U，SWaT 对共享 S 有局部收益。该约束不纳入当前完整方法。N/F、额外种子和坐标消融在本轮范围之外。11—12 日节点照旧。[整组判断与表格](experiments/lag_masked/reconstruction_constraint_design/core_results/RESULTS.md) |
| 12 月 8 日 | 遮挡算子与正常 train/eval 风险的训练定义核验 | 已完成：高斯反例否定最优遮挡预测必应满足全位置复合幂等。五份封存权重的 eval 重构逐值一致，M1/R1 的 HAI 终点显示可重复的同窗风险分离。Dropout 开关解释封存状态上的模式差异，历史振荡成因未定。本项只计训练定义核验，不计新方法或投稿成熟度进展。[报告、原始表和复现](experiments/lag_masked/reconstruction_constraint_design/definition_audit/REPORT.md) |
| 12 月 8–9 日 | 逐视图上下文修正与局部稳健学习固定开发 | 12 月 9 日完成。15 个训练端点、134 份评分银行、16 个机制端点全数封存。修正在 SWaT 有局部作用，Huber 在四个同上下文单元均无增量。预指定完整候选的两域 AP 低于自身 Z 与 S，弱变化与时滞机制未见明确增量。保留原工作版本，11 日审阅和 12 日总结照旧。[唯一执行记录与整组判断](experiments/lag_masked/context_repair/EXECUTION.md) · [三组表](experiments/lag_masked/context_repair/TABLES.md) |
| 12 月 9–10 日 | 目标损失分项训练裁决 | 12 月 9 日完成六个固定端点及原轴评价。裁决 B：SWaT 正常 N 仅重构时，正常 SELECT MSE 从 0.072315 降至 0.039590，QUERY AP 从 0.773748 降至 0.590568。仅 patch 在 PSM 和 SWaT 混合 U 略高于共享 S，保留为单种子分项证据。原弱变化和系统延迟近似不变。11 日审阅、12 日总结按原定节点。[报告与三组表](experiments/lag_masked/context_repair/target_components/REPORT.md) |
| 12 月 9–10 日 | 读取后表示范围恢复 | 12 月 9 日完成固定单种子包。接口幅度约束成立，SWaT 正常 N 回收部分加法读取 AP 损失。PSM、SMD 公共比较保留相对完整 MMA 的收益，独立时频/lag 机制和混合学习的完整证据仍不足。双域 F 的事件与初始化效应方向相反。11 日审阅、12 日阶段总结保持。[实测与三组表](experiments/lag_masked/range_restoration/RESULTS.md) |
| 12 月 9 日晚–10 日 | 固定 C 的源端匹配重复与 SMD 同版目标验证 | 12 月 10 日完成。PSM、SMD28 相对完整 MMA 的四指标增量在新增种子重复。SMD28 混合 U 四项超过自身 Z、S 与 A-U。SMD10 的 F 事件效应集中，源初始化覆盖更多设备。SWaT、弱变化、系统延迟和正确 value 对应的边界仍保留。[整组实测与三组表](experiments/lag_masked/range_restoration/confirmation/RESULTS.md) |
| 12 月 10 日 | 固定 C 的混合 U 三种子重复及组内 value 训练对照 | 当日完成。SMD28 的 C-U 相对 Z、S 和 A-U 四指标三种子均正，PSM 的 C-U AP 三种子均低于 C-S，SWaT 按指标保留取舍。组内特定绑定支持 SMD 公共和固定平台违例的增量。原弱变化、额外延迟尚无系统增量。既有 N/F 维持 seed2025。[三组表与审阅判断](experiments/lag_masked/range_restoration/u_repeats/RESULTS.md) |
| 12 月 10 日 | 条件预测与信息可见性四格辨识、单一修订及 C 正文 | 当日完成。解析参照的系统延迟 AUC 增量在两个同过程银行重复。条件遮挡独立版本保留 SMD 公开检测，并未改善原系统延迟断点，继续保留 C。完整 MMA 经等价核验复用。审阅稿已据封存 C 三种子结果重建。[四格诊断](experiments/lag_masked/range_restoration/receiver_visibility/DIAGNOSIS.md) · [独立修订结果](experiments/lag_masked/range_restoration/receiver_visibility/RESULTS.md) · [审阅入口](../manuscript/next_generation_20261115/README.md) |
| 12 月 10 日 | 冻结 C 的配平传播时序辨识和完整方法正文 | 四格结果已收口。原延迟差可由末点幅度分离，C 在两个配平银行的系统 AUC 均约为 0.50。正常关系条件残差仍可区分，合法历史相关定位与训练读取存在差距。正文已将动机、完整方法、证据与边界连贯组织。[机制结果](experiments/lag_masked/range_restoration/propagation_timing/RESULTS.md) · [论文入口](../manuscript/next_generation_20261115/README.md) |
| 12 月 11 日 | 导师阶段审阅与统一实验补齐 | [当前审阅稿](../manuscript/next_generation_20261115/lag_aligned_frft_unified_review.pdf) 已补 MMA 少事件对照、完整绝对消融、真实事件和相同候选定位。已恢复完整 SMD28 多源 LEFT 适配银行并按共同 QUERY 复算。三域目标正常训练与固定事件训练重复已齐，SMD 分别按 28 台与原合格 10 台统计；三种新增外部模型在 30 个任务上已完成；审阅正文的总体检测、同版目标学习、绝对值结构消融三张主表已按论文栏宽编排，原单次明细归入附录。目标单独正常训练、少事件重复与外部比较全部取得同轴评分。固定支持事件下的配对差与设备集中度见当期结果。[实数表、身份和剩余范围](experiments/lag_masked/range_restoration/paper_completion/RESULTS.md) |
| 12 月 12 日 | 阶段总结 | 完成固定重复结果整编、两个标准归一化对照的三次配对训练及全部公共评分，核对同权梯度、效率、相关工作与独立数据资格。普通 L2 与 C 表现近似，收窄单项创新主张。保留弱变化和配平延迟限制。[正文](../manuscript/next_generation_20261115/submission/main.pdf) · [证据](experiments/lag_masked/range_restoration/normalization/README.md) 补齐[坐标与滞后四格、SKAB 迁移及配对附录](experiments/lag_masked/range_restoration/factorial/README.md)。联合结构增量在 SMD 重复，PSM 不稳，SWaT 与 SKAB 有代价。完成英文稿、三组表格、协议附录及逐个留出复核。[投稿前审查](../manuscript/next_generation_20261115/PRE_SUBMISSION_REVIEW.pdf)保留弱变化与配平时滞的负证据。尚待作者确认投稿信息，未对外投稿。 |
| 12 月 13 日 | 投稿前独立审读及精修 | 完成[模拟审稿与作者确认清单](../manuscript/next_generation_20261115/peer_review/DECISION.md)、近邻及期刊核验和[英文稿修订](../manuscript/next_generation_20261115/submission/main.pdf)。实验、模型与协议冻结。保留迁移及机制限制，等待作者和导师反馈，未投稿。 |
| 12 月 13 日 | 投稿前定向证据补强 | [全局可学习阶次](experiments/lag_masked/range_restoration/global_order/README.md)三次匹配训练与三域公共比较完成，动态阶次未显示稳定 AP 优势。[单事件回放](experiments/lag_masked/range_restoration/global_order/EVENT.md)复现有效更新为零。完成近邻核验与[稿件复审](../manuscript/next_generation_20261115/peer_review/REVISION_98036.md)。保留原完整模型与三组结果，停止实验，等待作者和导师反馈。 |
| 12 月 14 日 | 自身历史之外的跨变量信息 | [关系引导](experiments/lag_masked/range_restoration/guided_relation/README.md)、[评分融合](experiments/lag_masked/range_restoration/evidence_fusion/README.md)与[联合重构四格](experiments/lag_masked/range_restoration/innovation_read/README.md)均已完成。自身条件化在 PSM 和 SKAB 有局部支持，PSM 混合数据对 AP 的独立作用仍为负。[同权读取检验](experiments/lag_masked/range_restoration/innovation_read/read_gain/README.md)显示正常增益可跨段保持，但混合适配后读取的排序增量缩小。论文与其历史结果保持独立。 |
| 12 月 14 日 | [完整轨迹对应判别](experiments/lag_masked/range_restoration/innovation_read/correspondence/README.md) | 同初态、同计划的 S/U 已完成。PSM 上交换监督的 U 超过普通 U，未超过等能量一般编辑 U。读取降秩事件仍有 18/50，配平时序增量小，弱变化未改善。该监督保留为机制对照。 |
| 12 月 14–15 日 | [三种子训练目标复验](experiments/lag_masked/range_restoration/innovation_read/correspondence/repeat/README.md) | 已完成。D 续训研发默认选 Generic，Base 是必要基线，Relation 保留为机制对照。两种辅助任务的 PSM 最终 U 均三次超过 Base-U，但平均 U 低于对应 S 和 Z。SMD 的 Generic-S 宏平均 AP 三次提高，设备收益集中。 |
| 12 月 15 日 | [固定 Generic 的结构与能力比较](experiments/lag_masked/range_restoration/innovation_read/generic_structure/README.md) | 已完成。后续研发采用 Time-G，保留独立 Own-G 与 FrFT-G 对照。跨变量读取在 PSM、SMD、SKAB 重复提高 AP，分数阶坐标在 SMD 部分指标有增量。配平时滞有局部支持，微弱变化仍接近随机。混合无标签适配留作下一问题。 |
| 12 月 15 日 | [Time-G 混合目标适配](experiments/lag_masked/range_restoration/innovation_read/time_adapt/README.md) | 已完成双域三种子六个 U。PSM、SMD 共享适配相对 S 的 AP 分别变化 −0.01367、−0.00560，SMD 两项 VUS 与低误报区检出三次均提高。沿用 Generic 源续训 S，普通 U 留作对照。下一问题是目标损失的实际更新权重。 |
| 12 月 15 日 | [目标更新均衡与源侧保持](experiments/lag_masked/range_restoration/innovation_read/time_balance/README.md) | 已完成 18 个端点。U3 相对 U0 的平均 AP 在 PSM 增加 0.00337、SMD 增加 0.00277，两个域均低于 S，源阈值下误报上升。默认用 Generic-S 排序，U3 保留作减损对照。下一问题为目标窗口的正常性判断。 |
| 12 月 15 日 | [正常性引导的选择性适配](experiments/lag_masked/range_restoration/innovation_read/time_selective/README.md) | 六份 U4 已完成。相对 U0 的 AP 在 PSM、SMD 分别提高 0.00148、0.00051，仍低于 U3 和 S。相近误差下难以稳定识别混入异常的窗口。默认使用 Generic-S 排序，保留普通 U0 对照，收束本项。 |
| 12 月 15 日 | [跨变量关系证据归因](experiments/lag_masked/range_restoration/innovation_read/relation_evidence/README.md) | 三次匹配训练与双域读出适配完成。配平时滞系统 AUC 从 0.551 提高到 0.698，低于同信息等权的 0.800。四域公开 AP 均下降，混合更新无实际增量。保留 Time-G + Generic-S 作为研发基线。 |
| 12 月 16 日 | [边际动态匹配与原关系证据归因](experiments/lag_masked/range_restoration/innovation_read/relation_evidence/conditional_validity/README.md) | 三种子冻结分析完成。末点分量有条件区分力，原附加组合不用于一般检测。据此登记相对共同可见均值的额外偏离。 |
| 12 月 16 日 | [同边均值参考与额外偏离](experiments/lag_masked/range_restoration/innovation_read/relation_evidence/reference_excess/README.md) | 冻结核验完成。新确认批配平错位 AUC 为 0.6589，高于 Time-G 的 0.5485，低于 Uniform 的 0.7976。四域公共和两域 QUERY 的 AP 三次均下降。一般检测继续使用 Time-G + Generic-S。 |
| 12 月 16 日 | [Time 与 FrFT 的源续训目标比较](experiments/lag_masked/range_restoration/innovation_read/time_generic_attribution/README.md) | 补齐三个真实 Time-Base-S 和一个 Time-SynBase。Generic 对 Time 公共 AP 的三次均值差为 PSM +0.00518、SWaT −0.00194、SMD +0.01168、SKAB −0.00812。单种子配平时滞局部与系统均有代价。一般排序保留 Time-Generic，动态关联学习以 Time-Base 为起点。 |
| 12 月 16 日 | [近时配平交互监督](experiments/lag_masked/range_restoration/innovation_read/balanced_interaction/README.md) | 同初态 Normal、Pair、Interaction 共 12 个端点完成。Interaction 拉大源内交互差，未改善双向动态判别。SWaT 有小幅增益，SMD 未稳定超过 Normal。保留 Time-Generic，结束本轮辅助训练。 |
| 12 月 16 日 | [当前 Time 接收变量条件遮挡复验](experiments/lag_masked/range_restoration/innovation_read/time_visibility/README.md) | 复用审阅端源四格和旧 C 训练记录。冻结检验通过，三真一合成匹配续训及四域评价完成。动态时滞研究保留开放路径，一般检测沿用 Time-Generic。 |
| 12 月 16 日 | [开放同伴与 Generic 匹配四格](experiments/lag_masked/range_restoration/innovation_read/visibility_generic/README.md) | 新增八条，复用八条正常训练。SMD 宏 AP 和动态错位收益有限共存。一般检测仍用历史 Time-Generic，动态研究保留开放正常续训。 |
| 12 月 16 日 | [正常目标条件去噪](experiments/lag_masked/range_restoration/innovation_read/conditional_denoising/README.md) | 三个真实源种子和一条独立合成训练均已完成。SKAB 部分恢复，双向时滞判别保留，通用检测沿用历史 Time-Generic。 |
| 12 月 16 日 | [保持自身与定向训练读取](experiments/lag_masked/range_restoration/innovation_read/preserved_own_read/README.md) | 完成三次同父训练比较。DN-Read 作为下一阶段统一研发起点，历史 Time-Generic 作为一般检测基准。保留 SKAB 和阈值代价。 |
| 12 月 16 日 | [DN-Read 混合无标签目标学习](experiments/lag_masked/range_restoration/innovation_read/dn_read_adapt/README.md) | 九份续训完成。固定 QUERY 的 U−S AP 均值两域均负，保留适配前 DN-Read。 |
| 12 月 16 日 | [DN-Read 已标注正常目标参照](experiments/lag_masked/range_restoration/innovation_read/dn_read_normal_reference/README.md) | 完成六个独立 NREF 端点。PSM、SMD 均属 B，只缓解混合 U 的损失。保留 DN-Read-Z，不追加无标签筛选。 |
| 12 月 17 日 | [Clean-Read 源侧配方收口](experiments/lag_masked/range_restoration/innovation_read/clean_read_ablation/README.md) | 三个种子各 2,000 步。保留 DN-Read，限定去噪增量。外部比较及英文草案完成。 |
| 12 月 17 日 | [IEEE 论文 V3](../paper/ieee_v3/README.md) | 完成 DN-Read 全文、补充、来源核对、独立编译和逐页检查。 |
| 12 月 17 日 | [V3.1 定向修订](../paper/ieee_v3_1/README.md) | 纠正重复次数，梳理主张与目标续训。转入导师审阅。 |
| 12 月 18 日 | [完整模型的局部响应比较](experiments/conditional_response_1218/README.md) | 完成 P/T/TF 的 2025 同起点评价，T 和 TF 各 2,000 步。保留父版作为默认模型，新增模块保留作机制证据。 |
| 12 月 18 日 | [TF 协调变化与响应破坏配平](experiments/tf_balance_1218/README.md) | 从同一 2025 TF 续训 R/B/C 各 1,200 步。双向时滞保持，配对项有局部收益。PSM 回升，SMD 和 SKAB 退化。P 为默认参照，TF 为研发母版。 |
| 12 月 18 日 | [发送端到期响应比较](experiments/tf_sender_1218/README.md) | 从原 TF 分别训练 H/F 各 1,200 步。F 在 SMD 3 胜、SKAB 10 胜，未达重点域真实检测条件。保留 TF 母版与 P 默认参照。 |
| 12 月 18 日 | [TF 四尺度联合优化 V3](experiments/tf_multiscale_1218/README.md) | 六状态、四项训练共 8,000 步、14 组拟合与 67 条公开记录完成。主候选 SMD 23 胜，SKAB 15 胜，SWaT 长事件与 hEL 未过保留线。原 TF 和 P 分工不变。 |
| 12 月 18 日 | [TF 统一判别与微弱异常 V6](experiments/tf_pool_1218/README.md) | 两新种子共 16,000 步，17 组拟合与 6 次弱项定权。B3 通过完整条件，后续研发固定该版。SMD 24 胜，SKAB 19 胜，后者跨种子不稳定。 |
| 12 月 18 日 | [B3 混合无标签目标学习 V7](experiments/tf_mixed_1218/README.md) | 三种子、12 次两乘数拟合。两域 U 均低于同预算源对照和 Z，SMD 仅 1 台改善。保留 B3-Z。 |
| 12 月 19 日 | [B3 无标签分量校准与定型 V8](experiments/tf_calibration_1219/README.md) | 同槽源统计已能复现大部分提升，目标逐机统计未证明独立价值，双向与弱变化下降。最终固定 B3-Z，当前调整结束。 |
| 12 月 19 日 | [五父模型联合执行与完整归因 V9、V10](experiments/tf_five_1219/README.md) | 57 项正式优化、109,200 步、90 行 QUERY。C 保留为源侧研究候选。D 微弱和协调响应改善，真实检测损失显著。U 无稳定独立收益。默认仍为 B3-Z。 |
| 12 月 20 日 | [持续与局部响应 V13](experiments/tf_local_v13/README.md) | 五条件三种子，18,000 步。局部对应改善双向机制，匹配样本略有增量。主候选 M 比 F 低 .02325，后段缺口追回 29.93%。维持 B3-Z。 |
| 12 月 20 日 | [残差与响应选择 V12](experiments/tf_choice_v12/README.md) | 12 条轻量训练，14,400 步。相对 C 的 SMD、SKAB 平均 AP 增加 .04135，低于全局 Pair 和半权。保留 B3-Z，停止本类门控尝试。 |
| 12 月 20 日 | [自适应证据与局部判别 V11](experiments/tf_adaptive_v11/README.md) | 51 条新增训练、61,200 步、60 个状态。Adaptive.11 的 SMD 与 SKAB 平均 AP 比 C 低 .18151。动态门控不采用。保留固定融合的真实排序证据及双向机制，默认 B3-Z。 |

12 月 2 日已完成正常参考与关系可信度修订、三种子公开 Z/N、完整 SMD28 混合更新及合格十台 F。正常预测的外推错误得到修复；SWaT 的检测增量主要来自正常水平参考。弱异常、额外延迟和有效混合迁移仍缺少支持。12 月 11 日与 12 月 12 日节点保持。[本轮证据](experiments/native_normal_reference/RESULTS.md)

12 月 2 日接续原生模型，已完成精度、均值对齐和正常参照读出的匹配三域开发及三种子重复。当前证据支持低噪声关系的可拟合性，完整读出仍有跨域定标与汇总问题。原定 12 月 11 日审阅、12 月 12 日总结节点保留。[当前三组结果](experiments/native_fraction_revision/RESULTS.md)

### 历史记录：共享 TimeRadar 条件正常性

| 计划节点 | 本版交付 | 实际进度 |
|---|---|---|
| 12 月 1 日 | 共享源模型与严格历史选边 | 两版双域开发已完成。原报告和分数分别归档于[原版](experiments/unified_lag/RESULTS.md)和[历史选边版](experiments/unified_lag_history_edges/RESULTS.md)。 |
| 12 月 2–3 日 | 将局部条件正常性接入共享 TimeRadar，验证 PSM 和 SWaT | 12 月 2 日已完成共享观测控制、B1 核对及双域公共和隔离 Z/U/F。SWaT 单事件监督改善 QUERY 排序，PSM 出现下降。[条件模型合同](experiments/normal_agreement_target/CONTRACT.md) |
| 12 月 4–8 日 | 同一条件模型的公开检测、隔离 Z/U/F 与必要消融 | 12 月 2 日提前完成。SMD 全部 28 台公共和隔离 Z/U、合格 10 台 F 与两个支持对照均已归约；三域公共 AP 均低于同权重 V。[四指标与配对结果](experiments/normal_agreement_target/TABLES.md) |
| 12 月 9–10 日 | 根据真实证据整理方法正文与表图 | 保持原节点。 |
| 12 月 11 日 | 导师审阅 | 保留原节点。 |
| 12 月 12 日 | 阶段收口 | 根据公开排序、适配与机制证据说明成熟度。 |

前一版 369 参数局部检测头的三组实验于 12 月 2 日完成，其训练、评分和论文快照独立留档。局部条件正常性原型于同日完成正常源和模拟记录检查。额外延迟上单用历史参考已达满分；弱变化对共享观测的依赖在本轮加入直接对照。[归档三域结果](experiments/local_evidence/TABLES.md) · [原型机制结果](experiments/normal_agreement/TABLES.md)

### 历史记录：整窗几何统计版本的排期与审阅稿

以下完成日期、训练端点和 PDF 均属于此前封存的模型。

| 日期 | 对应里程碑及主要交付 | 实际进度／剩余工作 |
|---|---|---|
| 12 月 1 日 | 完整修订实现、真实批次核验、双臂源训练 | 11 月 30 日完成；两臂均选中 240 步。 |
| 12 月 2 日 | 双域同版本公开 Z 和隔离 Z/U/F、正常支持与初始化对照 | 11 月 30 日完成；4 个 U、8 个 F／正常支持、24 份银行和两域四指标已封存。[整组回执](experiments/timeradar_history_deviation/RESULTS.md)。 |
| 12 月 3 日 | 冻结方法版本与正式三组矩阵 | 11 月 30 日已完成。冻结 a8f1572 算法合同及[正式矩阵](experiments/timeradar_history_formal/CONTRACT.md)。提前执行原定三组验证，贡献强度留待完整结果判断。 |
| 12 月 4 日 | 第一组公共比较 | 12 月 1 日已完成。同版本 SMD 28 台公共主表与外部参照已归约。 |
| 12 月 5 日 | 完成公共主表和同轴 Z | 12 月 1 日已完成。公共共同轴与隔离 QUERY 分列，保留逐设备差值。 |
| 12 月 6 日 | 第二组 U 与项目源训练比较 | 12 月 1 日已完成。56 个 U 端点完成全部 2,000 步。 |
| 12 月 7 日 | 第二组 F | 12 月 1 日已完成。合格 10 台的 40 个端点封存，18 台保留 NA。 |
| 12 月 8 日 | 第三组必要消融与机制检查 | 12 月 1 日已完成。两项结构、同权分量和固定弱变化已评价；时移证据沿用。[正式结果](experiments/timeradar_history_formal/RESULTS.md)。 |
| 12 月 9 日 | 固定表图与复现入口 | 12 月 1 日已完成。用冻结 CSV 在干净目录重建三组表、逐机配对和四张图，核对轴、分母及复现入口。 |
| 12 月 10 日 | 完整正文 | 12 月 1 日已完成。三域正文和附录均链接正式证据。 |
| 12 月 11 日 | 导师可审阅稿 | 12 月 1 日已交付 11 页审阅稿及一页导师说明。导师审阅最迟节点仍为 12 月 11 日。 |
| 12 月 12 日 | 阶段收口 | 明确投稿准备程度、可成立主张和缺项。 |

本轮回执依次记录模型对应的问题、实际运行、机制证据、正式矩阵缺项及成本。已完成正式包的结果和[历史合同](experiments/timeradar_history_deviation/PROTOCOL.md)继续按原协议引用。

## 当前研究定位

### 研究交接（2026-12-18）

由 [conditional_local](experiments/conditional_local_1217/README.md) 接续至 [conditional_local_events](experiments/conditional_local_events/README.md) 和[同边局部响应比较](experiments/conditional_response_1218/README.md)。当前完整模型的默认版本为 8e8dd6a 的 P，固定尺度、own、时频主干、多尺度和统一出口均保留。Time-Generic、DN-Read、论文 V3.1 各自独立保留。T/TF 可显式启用，不按域切换。

配平时滞系统 AUC 在 P、T、TF 上依次为 0.50236、0.94542、0.95797。固定接收和发送替换支持同伴对应信息有效，新增谱比较主要改善延后方向。TF 的 SMD AP 增加 0.00807，但优势集中，其他三域 AP 下降；弱偏移仍接近随机。保留局部机制成果，未替换默认版本。该轮计划已执行完毕，不扩展训练，研究方向继续保留。[匹配结果](experiments/conditional_response_1218/EVIDENCE.md) · [运行与资产](experiments/conditional_response_1218/RUN.md)。

### 12 月 18 日续训交接

[三臂结论](experiments/tf_balance_1218/README.md) · [逐事件与通道归因](experiments/tf_balance_1218/EVIDENCE.md) · [运行记录](experiments/tf_balance_1218/RUN.md)

从 f03fe30 的 TF 末步续训，三臂共 3,600 步，冻结时频主干、条件预测、原型和系统偏置。C 的配平时滞系统 AUC 0.99057，整窗系统 AUC 比 B 提高 0.03026，但比原采样续训 R 低 0.05938。合法协调变化仍常使发送端压过接收端。PSM 和 SWaT 最长事件起始有局部恢复，C 对 TF 在 SMD 仅 5 胜，SKAB 仅 10 胜。保留 TF 双向动态关联、固定尺度、固定 own、多尺度及统一出口。延续 P 默认检测参照和 TF 研发母版，配平采样与配对监督不纳入默认配置。未变更论文、历史权重或启动目标学习。

### 12 月 18 日发送端判别交接

[真实设备与事件](experiments/tf_sender_1218/PUBLIC.md) · [同权机制](experiments/tf_sender_1218/MECHANISMS.md) · [复现和成本](experiments/tf_sender_1218/RUN.md)

基于 09df78d，以原 TF 2025 为唯一初始化，重放 B/C 的 FIT 流，仅训练发送端 5,888 个参数。F 相对 TF 的 SMD、SKAB AP 分别 −.01324、−.00590。PSM 和 SWaT 分别 +.00616、+.00360，但历史对照 H 已能解释，且 SWaT 最长事件开头下降。固定发送端的斜坡缺失响应 AUC 从 .50728 到 .66646，同权替换为 .49902。整窗反转 207 到 204，合法变化与故障一起降分的问题仍在。双向时滞 .95928。保留受控证据与可选模块，默认关闭，不进入多种子确认。P 继续作默认检测参照，原 TF 保持完整研发母版。源侧确认后再单独检验目标学习 U−S 与 U−Z，本轮没有目标适配和论文改动。

### 12 月 18 日 TF 四尺度联合优化 V3 交接

[真实设备与事件](experiments/tf_multiscale_1218/PUBLIC.md) · [同系数与回退](experiments/tf_multiscale_1218/ABLATION.md) · [机制](experiments/tf_multiscale_1218/MECHANISMS.md) · [成本、权重及复现](experiments/tf_multiscale_1218/RUN.md)

从 0506b86 接续。AR-MS + ResMS 对原 TF 的 AP 差为 SMD +.06598、SKAB −.02088、PSM +.05687、SWaT −.12974。SMD 追回 DN-Read 差距 30.81%，长事件受益，短事件仍弱。SKAB 差距扩大，SWaT 去最长 AP 提高但最长持续期退化。双向 .94239，hEL .87741，弱变化 .51339。整窗系统反转从 207 增至 320。重点两域等权相对 AR16 + ResMS −.00044，相对 T0 + Res4 +.00061，三组条件均未通过。

保留 P 默认检测参照、原 TF 完整研发母版和同伴响应比较。16 点精确恢复、定向读取、统一读出中两类残差均已完成独立核验。四尺度一起替换不并入默认版本。R16 + ResMS 以及 AR16 + Res16 是有效的简化对照，未事后改换主候选。单种子开发结果不支持启动多种子确认。本轮未训练目标域、未改论文、未追加搜索。

### 12 月 18 日 TF 统一判别与微弱异常 V6 交接

从 f5850ae 接续。按[选择条件](experiments/tf_pool_1218/criteria.csv)固定 B3 为完整研发版本。4、8、16 点沿用 AR-MS，32 点用原 TF，统一 Pool 加一项原 TF 双侧连续响应证据。保留 P 默认参照、原 TF、V3 及 B2 无弱项直接对照。B0、B1、B2 均未独立通过时滞线。Pool 对 B1 在 SMD +.02148，SKAB −.00445，不能宣称两域均获支持。关闭弱项精确恢复 B2。

相同公开记录上的 2026、2027 新种子平均，B3 相对 T0 的 AP 差为 SMD +.07857、SKAB +.00631、PSM +.03210、SWaT +.02188。前两域追回 DN-Read 差距 36.86%、6.21%。SKAB 在 2027 退化且源误报仍达两种子平均 94.26%。SWaT 最长事件开头 −1.12 个百分点，恢复 192 点全报。双向 .93054，2027 单独 .90305。独立微弱确认 .52116，相对 B2 +.00843，经验检出只提高 .224 个百分点，源阈值仍零检出。保留连续统计的微弱增量，真实重点域平均 AP 低于末点对照 .00314。尚无部署或跨新数据集泛化依据。没有启动目标训练、额外搜索或论文编辑。

[全轴与事件](experiments/tf_pool_1218/PUBLIC.md) · [消融](experiments/tf_pool_1218/ABLATION.md) · [弱变化与动态关联](experiments/tf_pool_1218/MECHANISMS.md) · [权重及核验](experiments/tf_pool_1218/RUN.md) · [独立入口](../src/hybrid_tsad/tf_pool/README.md)

### 12 月 18 日 B3 混合无标签目标学习 V7 交接

从 edfef56 接续，完整 B3 预测器与 γW 固定，仅在原 Pool 两个 β 上学习 [0,4] 乘数。三种子各完成 S、S-extra、PSM-U、SMD-U。2026/27 平均 QUERY，PSM 和 SMD 的 U−S-extra 分别 −.000305、−.011531，U−Z 分别 −.001282、−.020857。SMD 1 胜 27 负。SMD 的 2,652 个旧公开轴未覆盖的 QUERY 尾点已用冻结 B3 补齐，勿将本轮 QUERY 与 V6 全轴直接相减。

共同源和目标辅助梯度都压低残差贡献，所有解未触边。原错序中，允许每对单独选角点仍只有 7.25% 和 23.65% 可能翻正，U 实际纠正 .26% 和 .84%，新增反转更多。两份 U 的双向时滞及独立弱变化 AUC 略增，弱变化源阈值仍零检出。适配未达真实检测保留条件。统一保留 B3-Z 原参数、固定尺度分工、Pool 和 W，不按域切换，不外推其他无标签任务。论文和历史资产保持原样。

[QUERY 与事件](experiments/tf_mixed_1218/QUERY.md) · [冻结归因与数学空间](experiments/tf_mixed_1218/ATTRIBUTION.md) · [机制和迁移](experiments/tf_mixed_1218/MECHANISMS.md) · [身份及成本](experiments/tf_mixed_1218/RUN.md) · [单模型入口](../src/hybrid_tsad/tf_mixed/README.md)

### 12 月 20 日 V14 连续条件残差交接

接续 aa05afd，冻结原 TF 全部权重，0 步训练或拟合。Z0 和 Fixed.off 各回放 Old、Tail、D00、D01、D10、D11、四种单点及关闭对照。全部 2025、2026、2027 评分及源阈封存后再评价。2025 仅工程。唯一主候选 Z0.D01 不升级。保持 B3-Z 默认和 Fixed.off 强残差参照。

主种子等权公开 AP 增量按 PSM、SWaT、SMD、SKAB 为 −.000393、−.000692、+.003432、−.000426。SMD 22/28 台提高，去最佳设备后 +.002859，收益集中在故障开始后的首 192 点。后期四域均回落。旧、新双向 .930539、.926429。真实正常背景八点去同 ID 单项三域 AUC 增 .002076，完整 Z0 增 .000042，区间跨零，等误报每千例 −.089。限幅缓解极值支配，未知通道下其他工况仍淹没局部信号，系统新增错序抵消多数纠正。停止 W 公式搜索。若未来另有授权，先核验真实工况下局部条件响应的故障可分性。隔离 QUERY 仅回放，未启动目标训练或论文修改。

[一页判断](experiments/tf_w14/README.md) · [完整分析](experiments/tf_w14/REPORT.md) · [权限与方法](experiments/tf_w14/METHOD.md) · [底表及复现](experiments/tf_w14/FILES.md) · [实现](../src/hybrid_tsad/tf_w14/)

### 12 月 20 日 V13 后冻结验证交接

从 738f646 接续，保留 B3-Z 默认和既有 TF 全部资产。[一页结论](experiments/tf_frozen_1220/README.md) · [研究报告](experiments/tf_frozen_1220/REPORT.md) · [底表和复算](experiments/tf_frozen_1220/FILES.md)。0 步训练。V13 理想背景 12,288 个，W、W1、B3-Z 经验检出 8.49%、5.62%、5.87%。真实背景 6,626 窗，整窗正常 5,575 窗。四域均未建立 W 对 W1 的累积增量，SMD 28 台全低。SMD 正常原窗 804/3,201 个 W 已达 1，局部已知接收端 AUC .56019，未知通道系统 .50076。下一项待决问题定位于真实工况下历史条件误差尺度及未编辑通道残差尾部，暂不增加融合、门控或出口。

冻结分数用 511 个目标历史末点定常数阈值，B3-Z 在 PSM / SMD 的 QUERY 误报从 11.16% / 32.31% 降至 1.01% / 18.93%，开头命中事件比例从 67.00% / 88.37% 降至 30.00% / 77.01%。AP 和 ROC 均无变化。仅作告警校准证据，不默认替换源阈值，不计作 U−S 增益。停止在本次冻结验证，未启动后续训练、企业数据或论文修改。

### 12 月 20 日 持续故障与局部响应判别 V13 交接

[报告](experiments/tf_local_v13/REPORT.md) · [判定](experiments/tf_local_v13/criteria.csv) · [复算](experiments/tf_local_v13/FILES.md) · [实现](../src/hybrid_tsad/tf_local_v13/README.md)

从 3d6d9d7 的 C-Z 和 Fixed.off 接续，冻结 TF 与原有证据，仅训练 897 参数局部头。Aligned.Keep 两主种子 PSM、SWaT、SMD、SKAB AP 为 .41612、.74400、.42362、.57162。M 比 F 低 .02325，比 V12 高 .00748，后者区间跨零。SMD、SKAB 各保留 F 对 C 增量的 86% 和 50%。后段 M 贡献 .18672，未达到 .19151。故障侧与正常侧分摊在若干域会随居中而反向。恢复误报较 F 低 4.40 个百分点，SKAB 仍接近全报。

对应相对 Flat.Keep 的新时滞 AUC 提高 .03864，相对同权错排提高 .04853。移除接收端修正使时滞下降 .01908，弱偏移仅下降 .00004。新双向 .91230，新弱 .51047，源阈值弱检出为零。Keep 未提高真实 M，双向训练约半数 L 间隔在 2b 限幅外。匹配持续与恢复样本相对 Replay 的 M 增量 .00189，恢复误报同时升高。保留上述机制证据及现有完整模型、F、L 和全部资产。默认仍为 B3-Z，无目标学习结论。已停止，不自动扩展变体。

### 12 月 20 日 预测残差与响应证据选择 V12 交接

[报告](experiments/tf_choice_v12/REPORT.md) · [审计](experiments/tf_choice_v12/EXPERIMENT_AUDIT.md) · [归档](experiments/tf_choice_v12/FILES.md) · [入口](../src/hybrid_tsad/tf_choice/README.md)

从 a7122cf 的 C-Z 复用 Fixed.off 和 Original.11 原权重，固定两路与全部主干，仅学一个中心化插值比例。三种子四格均完成，2025 开发，2026、2027 主均值。Context.Pair 在 PSM、SWaT、SMD、SKAB 的 AP 为 .45534、.75482、.43180、.54849。相对 C 改善 25/28 台 SMD 和 21/33 个 SKAB 文件，M 提高 .04135。相对 B3-Z 的 PSM 降 .01645，未通过保护条件。SKAB 的源阈值误报超过 99%。

配对偏好相对 Context.Direct 提高 M .00441，动态选择相对 Global.Pair 降 .00828，相对半权降 .01054，常量化后反而提高 .00981。新弱八点 AUC .53203，约 5% 误报下较 C 每千次多检出 5.68 次，源阈值仍几乎零检出。新双向 AUC .94082，响应缺失 .75794，合法台阶误报 .80273。保留原完整 TF、两路与局部实验资产。B3-Z 仍为默认版本，停止同条件的两路标量门控搜索。本轮 QUERY 只做冻结回放，无目标学习结论。未动论文、企业数据或历史资产。

### 12 月 20 日 自适应证据与局部判别 V11 交接

从 5bf24b11 的 C-Z 冻结主干和 R1，完成四行五列及三种子。主候选 Adaptive.11 在 SMD、SKAB 仅 .07303、.46155。关闭 H1 后动态相对全局的两域平均 AP 低 .17179，常量化与错排反而改善。Fixed.off 比 C 高 .07208，但新双向 AUC 仅 .85198。主候选的新双向 AUC .93605，合法台阶误报 .03320，微弱八点每千少检出 1.28 个，源阈值仍为零。保留默认 B3-Z、C、固定融合对照和机制资产，不按单项指标升级。无目标适配、论文修改或后续自动任务。见[完整报告](experiments/tf_adaptive_v11/REPORT.md)、[复现](experiments/tf_adaptive_v11/FILES.md)、[复核限制](experiments/tf_adaptive_v11/EXPERIMENT_AUDIT.md)。

### 12 月 19 日 五父模型 V9 与 V10 交接

从 f0e7bfc7 接续，三种子覆盖 Z0/A/B/C/D 以及各自独立 S、PSM-U 和 SMD-U。保留 B3-Z 默认、C 的短尺度判别读取和五父全部检查点。2026–27 平均 C 的公开 SMD AP 比 Z0 多 .00352，19/28 台改善，区间跨零。D 的 SMD、SKAB 平均 AP 少 .12479，SWaT 长事件持续期明显失分。新增弱背景的经验检出提高 .81 个百分点，固定源阈值未检出，双向 AUC 下降 .01546。保留 H1 的机制证据，暂不作为通用检测出口。两域十组 U−S AP 区间均跨零，不采用 U。见[完整报告](experiments/tf_five_1219/REPORT.md)、[复算清单](experiments/tf_five_1219/FILES.md)。模型、历史论文和私有档案保留，未接入企业设备，未启动后续轮次。

### 12 月 19 日 B3 无标签分量校准与定型 V8 交接

从 00acb3c 接续，三种子复用 V7 的完整隔离 QUERY 和未编辑槽、V6 受控银行，零训练。2026/27 等权 U-local 对 Z 在 PSM +.037814、SMD +.084124（25 胜 3 负），相对 S-local 为 −.005145、+.000004。PSM 去最长后低于 Z，SMD 恢复期误报增加。两种映射时滞 AUC .86635、.86323，确认弱 8 约 .505，未通过保留线。分量变换有真实排序价值，逐机目标统计无稳定独立增量。旧 V7 去编辑异窗梯度仍推动残差权重下降。

**本阶段最终版本为 V6 B3-Z。** 保留完整预测、固定尺度、跨变量响应、复谱、back32、Pool 与 γW。V7 乘数和 V8 映射仅存档，不按设备选分数，不自动续开模型或适配变体。仍存在真实检测差距、合法变化误报、微弱变化检出不足，未达部署条件。见[定型对比及外部基准](experiments/tf_calibration_1219/COMPARISON.md)、[证据边界](experiments/tf_calibration_1219/CLAIMS.md)与[复建入口](../src/hybrid_tsad/tf_calibration/README.md)。

### 长期研究交接（2026-12-16）

**研究总纲。** 第二篇仍研究缺少可靠故障标注的多变量异常检测。联合利用自身时间演化、跨变量动态响应与时频结构，分别验证微弱变化、动态关联异常、时频与时序协同，以及混合无标签学习能否保持异常判别。正常源为 TEP、HAI。PSM、SWaT、SMD 全部 28 台为主要目标，SKAB 为补充域。企业现场 529 台设备不进入本文。论文 V2/V2.1 及其审阅材料保留原版本，不能据此覆盖研发身份。

**接续版本。** [2ea0758 冻结研究](https://github.com/codexpker/Hybrid/commit/2ea0758e2d7a84ae7b93d412bf5d7d488be97934) → [3957263 事先固定协议](https://github.com/codexpker/Hybrid/commit/39572634be6067e58b2411de97b142a81969b306) → [37ce5e1 分析、索引与数值表](https://github.com/codexpker/Hybrid/commit/37ce5e1941ec3a3a720fd65e051aef65c8cef6a3) → [ead39f0 条件归因](https://github.com/codexpker/Hybrid/commit/ead39f0f419e2466fbcd9a3d45e3f4c992fe4d9b) → [dff2052 事前登记](https://github.com/codexpker/Hybrid/commit/dff20522d695ed6d58e740be9f813c43e74cc444) → [1cf0a50 冻结实现与评分](https://github.com/codexpker/Hybrid/commit/1cf0a507aeb3c8d9a4552b32ecf21777f5c20d72) → [8dcaa00 零值归因与交互报告](https://github.com/codexpker/Hybrid/commit/8dcaa00e1d5b841041ae384dc6e4dd3a76bc8556) → [99b884a 结束 Excess](https://github.com/codexpker/Hybrid/commit/99b884a1e331fce3d3748590fad46d5e03fe9531) → [fef335c 登记目标归因](https://github.com/codexpker/Hybrid/commit/fef335c5d5bf94438fd69c8655cf63a6174abe76) → [8f73757 训练入口](https://github.com/codexpker/Hybrid/commit/8f73757d392da20dd9eb997401c36ecebf366ab0) → [70ec3fd 训练、评分与配对结果](https://github.com/codexpker/Hybrid/commit/70ec3fda0fb309a0cfcd449205d827358cf91cde)。

**模型与训练。** 当前研发与一般检测基线为 [Time-G + Generic-S](experiments/lag_masked/range_restoration/innovation_read/generic_structure/METHOD.md)。Own-G 独立训练，同权 own 只作函数旁路，FrFT-G 是匹配表示对照。第一阶段正常源选权得到 Z。第二阶段 S 为源续训，U 在与 S 匹配的源曝光上另加混合目标项。Base 只用普通正常目标，Generic 在同阶段增加源侧等能量高斯编辑排序。既有 Time 适配采用 Generic。目标归因比较过两种 S。此次从同一 Time-Base 另做三臂源续训，保持原五组末点评分。历史 C、F 及四 logit 证据头分别保留原身份。

### 文献认识与实测边界

|认识及权限|本项目的判断依据|保留的决定|
|---|---|---|
|CLOSURE 区分关系证据与重构，CARMA 区分关系输入、监督和读出|同一冻结网络加入统计关系项能分辨部分合成错位，直接相加会损害真实排序。旧四个 logit 和 Excess 等权读出都没有更新网络表示。|保留 Time-G 联合重构。额外统计项只作机制诊断。|
|NegCo 提示度量与排名要分别核对，PLDA 提醒困难正常可能有高损失|同边正部使每个原始分量不增，但源标尺改变了有效系数。SWaT 完整正常窗有 79.19% 的附加分上升。|分开报告局部证据、系统排名和实际阈值。不能凭高分判污染。|
|DACAD 使用源异常标签，RiAD 揭示编辑覆盖问题|本项目只用正常源定标。协调和错位的配平结果不能推出八点弱变化、真实故障或无标签适配收益。|保留权限差异和原强度检验。|
|MMA 的单通道编码基础，TimeRadar、CATCH、LEFT 的表示与事件分析|独立训练的 Own-G 是结构比较对象。现有纯时域联合重构有重复收益，FrFT 价值随任务而变。|用独立结构对照、同权旁路和事件排名分别回答问题。|

[文献矩阵](experiments/lag_masked/range_restoration/innovation_read/relation_evidence/MATRIX.md)中 NegCo、RiAD 限所获摘要和节录，PLDA 的算法细节依预印本。同边差分正部是本项目检验过的假设。

**已尝试。** 联合重构、FrFT 表示对照、Base、等能高斯编辑 Generic、完整轨迹对应交换、A2、固定与可靠性融合、经验尾部、整网 U0–U4、四 logit 逆序读出、同边均值参照差分正部（Excess）均保留。[精读矩阵](experiments/lag_masked/range_restoration/innovation_read/relation_evidence/MATRIX.md)供定点核对。现有弱变化仍近随机。整网 PSM、SMD 的 U−S 平均 AP 均为负，SMD 有范围指标收益。头部 E-U 与 E-S 几乎相同，不能据其外推全部混合学习。没有重新开放历史搜索。

**已结束的独立统计分支。** [原假设](experiments/lag_masked/range_restoration/innovation_read/relation_evidence/conditional_validity/NEXT_MODEL_CHANGE.md)已完成冻结验证。[主报告](experiments/lag_masked/range_restoration/innovation_read/relation_evidence/reference_excess/README.md) · [离线图表](experiments/lag_masked/range_restoration/innovation_read/relation_evidence/reference_excess/report.html) · [复现、配置与数据索引](experiments/lag_masked/range_restoration/innovation_read/relation_evidence/reference_excess/REPRODUCTION.md)。Excess 固定同一选中边、同一支持与局部分母，在每个视图和通道只保留实际发送值相对共同可见前缀均值使偏离增大的部分。两个错位方向相对 Time-G 都改善，弱变化系统 AUC 仍为 0.5038。完整轴上相对 Time-G 和 Uniform 的 AP 全部下降，超出事前 0.010 的代价上限。SMD QUERY 中三种子的逐机平均 AP 有 3 台高于 Time-G，25 台低于它。PSM QUERY 最长事件的平均正常百分秩由 94.11% 降至 50.49%。

**为什么不采用。** SMD QUERY 原 0.50 匹配的末点分差中，发送偏移对应 +0.05308。沿原 RMS 分配，取正部舍去 +0.04857，其中 +0.04721 来自一侧为负、另一侧为零，零值主要与截断和发送端不可见有关。两侧均严格为负的净差仅 −0.00007。不能把历史差值全归因于学到了正常关系，也不能由此推断保留有符号项就能改善系统检测。各源标尺均未触底，重估后仍能放大目标正常尾部。按事前规则归为 D，保留错位诊断，结束该候选。Excess 仅做了冻结验证。以后若要主张混合学习增益，仍需独立 QUERY 上的同曝光 S/U 证据。

### 已完成的 Time 与 FrFT 目标归因

[同预算训练目标比较](experiments/lag_masked/range_restoration/innovation_read/time_generic_attribution/README.md) · [交互报告](experiments/lag_masked/range_restoration/innovation_read/time_generic_attribution/report.html) · [来源与复建](experiments/lag_masked/range_restoration/innovation_read/time_generic_attribution/REPRODUCTION.md) · [四格绝对值](experiments/lag_masked/range_restoration/innovation_read/time_generic_attribution/main.csv) · [差中之差](experiments/lag_masked/range_restoration/innovation_read/time_generic_attribution/interaction.csv)。

**一般异常排序沿用 Time-Generic。** 加入 Generic 在 PSM、SMD 的公共 AP 上三次均有增量，SWaT、SKAB 三次均降低。SMD 全部 28 台有 17 台平均改善，前三台占正增量的 65.4%。PSM 和 SMD 冻结 S 的 QUERY 平均差为 +0.00415 和 +0.01383，SMD 的同权读取增量却缩小 0.00141。源正常阈值在目标域不能维持名义误报率。没有新增 U，也没有证据据此改写既有负迁移结论。

**动态关联研究以 Time-Base 为对照起点。** 同一合成训练种子下，Time 加入 Generic 后，配平时滞局部 AUC 下降 0.00876，正式系统下降 0.00404，两个错位方向均有代价。八点 ±0.35σ 系统 AUC 仍约 0.502。FrFT 的时滞代价为 0.01785。真实 SMD 在 Base 下有较小 FrFT 增量，在 Generic 下重复方向不稳。公共与 QUERY 的 AP 交互均跨种子变号。FrFT 继续作表示对照。

**由此提出、下节已检验的问题。** 在重构出口让神经网络直接学习同背景、边际波形配平的两向响应错位间隔，能否保留真实异常排名？与完整轨迹跨背景交换、等能高斯编辑及冻结网络的末片逆序四权重读出区分。

### 已完成的近时配平交互监督

[0c2cdbd 研究起点](https://github.com/codexpker/Hybrid/commit/0c2cdbdd721e37cb8fea260449b589c416c803f1) · [近时四格协议](experiments/lag_masked/range_restoration/innovation_read/balanced_interaction/PROTOCOL.md) · [方法与精读对应](experiments/lag_masked/range_restoration/innovation_read/balanced_interaction/METHOD.md) · [完整报告](experiments/lag_masked/range_restoration/innovation_read/balanced_interaction/report.html) · [结果与模型索引](experiments/lag_masked/range_restoration/innovation_read/balanced_interaction/REPRODUCTION.md)。

**检验对象。** 旧 Relation 已配平完整轨迹，跨两个四格算 16 对。DOSE 已直接更新神经网络，并出现配对进步、跨背景不足的分离。旧逆序四 logit 只改冻结网络外的统计读出。这次从各自 Time-Base 出发，Normal 仅续训正常目标，Pair 在同一近时四格内对四个分差分别取 softplus 再平均，Interaction 先取 D = (EL + LE − EE − LL) / 2，再施加一次排序监督。四格和遮挡相同，整网更新，等规则定权。逐通道可加分数的 D 与梯度都消去，即便参数共享也成立。由凸性，Interaction 同分数损失天然更小。两条性质均不预示跨背景辨别或物理关系识别。

**实际结果。** [留出四格](experiments/lag_masked/range_restoration/innovation_read/balanced_interaction/source_summary.csv)中，两源、两组偏移、三次训练的平均 D 均超过 Pair，训练偏移上的跨背景 AUC 仅为 0.50922 和 0.50625。[配平时滞](experiments/lag_masked/range_restoration/innovation_read/balanced_interaction/mechanism_summary.csv)单次合成训练的系统 AUC 依次为 0.58029、0.57833、0.57795。三次真实源训练迁移至相同受控任务后，Interaction 相对 Pair 在延后方向均改善，提前方向均退步。98.71% 的四格 D 为正，同时两向为正仅 27.60%。原八点 ±0.35σ 仍接近随机。

**选择。** [公共 AP](experiments/lag_masked/range_restoration/innovation_read/balanced_interaction/paired.csv) 相对 Normal 在 PSM、SWaT、SMD、SKAB 分别变化 −0.000777、+0.000905、+0.000265、−0.001107。SWaT 三次均升，改善主要见于自身项。SMD 三次都高于 Pair，只有一次高于 Normal，较冻结 Time-Generic 低 0.01139。新增三臂只保留 Normal 作同预算对照。一般检测维持 Time-Generic，动态关联研究保留 Time-Base。冻结 QUERY 不提供新的 U 证据。既有 FrFT 对照、V2.1 论文与历史结果保持原身份。

**唯一后续问题。** 在正常前缀保持不变时，如何让末段响应提前和延后分别保留可辨别的异常证据，并保持真实事件排序？全窗交换改变了估计关系的前缀，一个方向还能补偿另一个方向。关于重新选边或滞后的解释仍待证实。此次收口，不增加剂量、损失、读出或目标更新。

### 已完成的 Time 同伴可见性复验

[冻结起点 f1e415b](https://github.com/codexpker/Hybrid/commit/f1e415b6a9bbc66c73a4a8b933175751b381a24f) · [同伴信息协议](experiments/lag_masked/range_restoration/innovation_read/time_visibility/PROTOCOL.md) · [继续依据](experiments/lag_masked/range_restoration/innovation_read/time_visibility/GATE.md) · [结果](experiments/lag_masked/range_restoration/innovation_read/time_visibility/report.html) · [权重与复现](experiments/lag_masked/range_restoration/innovation_read/time_visibility/REPRODUCTION.md)

**研究衔接。** [接收条件遮挡](experiments/lag_masked/range_restoration/receiver_visibility/RESULTS.md) 已在原 C 上正常训练 4,000 步，未稳定改善当时两批额外延迟。当前 Time 具有过去预测、前缀统计引导和可见创新读取。本次复验仍用零阶表示、正常目标与原窗末评分。保留 CLOSURE 的信息隔离视角，按 CARMA 将关系输入和监督区分，按困难正常和度量可靠性分别审视合法平台、实际告警与排名。详细文献边界见[方法](experiments/lag_masked/range_restoration/innovation_read/time_visibility/METHOD.md)。

**本轮实测。** 三次真实源训练在受控配平时滞上的系统 AUC 为原 Normal 0.55436、冻结开放 0.61557、匹配训练后反向遮挡 0.55961、完整开放 0.63259。匹配训练主要修复 LE，EL 相对直接开放有代价。另一个合成端点未重复额外训练收益。原八点弱变化约 0.502。SMD 公共和隔离 QUERY 的 AP 相对 Normal 均三次提高，较一般检测器仍低。SKAB 的损失主要出现在读取后。

**方法选择。** 一般检测继续用 Time-Generic。动态关联研究保留 Time-Base 起点和本轮开放同伴的正常续训路径，Normal 为同预算对照。不把同伴信息扩大当作等信息的表示优势。尚待解释的是同伴信息为何能恢复配平错位判别，却也能在真实故障中削弱事件排序。这里只保留研究问题，未开启下一项实验。混合无标签适配和时频协同沿用原证据，论文 V2.1 保持现状。

### 已完成的同伴信息与 Generic 整合

[整合报告](experiments/lag_masked/range_restoration/innovation_read/visibility_generic/report.html) · [四格与接线](experiments/lag_masked/range_restoration/innovation_read/visibility_generic/METHOD.md) · [匹配结果](experiments/lag_masked/range_restoration/innovation_read/visibility_generic/paired.csv) · [复现](experiments/lag_masked/range_restoration/innovation_read/visibility_generic/REPRODUCTION.md) · [继承的文献矩阵](experiments/lag_masked/range_restoration/innovation_read/visibility_generic/../relation_evidence/MATRIX.md)

从 30e1006 接续。一般检测仍用历史 Time-Generic。研究问题保持为在可靠标签稀缺时利用自身历史、动态关系及时频结构区分弱变化和响应异常，并在混合目标学习中保持异常判别。Generic 是源侧辅助目标。此次只在同一 Time-Base-S 父状态上比较原遮挡与开放同伴、正常续训与加入 Generic。历史 Time-Generic 从更早的 Z 续训，不能充当本轮原遮挡 Generic。

**可以保留的结论。** 真实源三种子配平时滞系统 AUC 在 Generic 下由 0.55137 升到 0.62137，在正常目标下由 0.55436 升到 0.63259。开放同伴的观测价值可重复，Generic 使开放条件下的时滞 AUC 下降 0.01121。开放条件下 Generic 的 SMD 公开 AP 增加 0.00665，三次同向但仅 10/28 台均值上升。自身路径改善，读取增量缩小。SKAB 的负读取仍在。组合相对历史一般模型仅在 SMD 公开 AP 略高，归因与性能定位分开。

**方法选择。** 开放正常续训 O-N 继续用于动态错位研究。O-G 留作有限共存证据，M-N、M-G 为匹配对照。沿用目标排除、监督对象与人工代理覆盖范围的区分。噪声判别不能当作关系监督。弱变化 O-G 系统 AUC 约 0.502，时频独立增量与有效混合目标学习仍未由本轮建立。保留 FrFT 对照、原两阶段记录与论文 V2.1。本轮结束，不派生新训练。

### 已完成的正常目标条件去噪

[完整报告](experiments/lag_masked/range_restoration/innovation_read/conditional_denoising/report.html) · [方法与证据](experiments/lag_masked/range_restoration/innovation_read/conditional_denoising/METHOD.md) · [配对结果](experiments/lag_masked/range_restoration/innovation_read/conditional_denoising/paired.csv) · [权重与复现入口](experiments/lag_masked/range_restoration/innovation_read/conditional_denoising/REPRODUCTION.md) · [文献矩阵](experiments/lag_masked/range_restoration/innovation_read/conditional_denoising/../relation_evidence/MATRIX.md)

从 6c24503 接续。在相同 Time-Base-S 初态上，开放同伴 O-DN 改用原高斯扰动输入预测正常末片，替换 O-G 的排序项。全部接收变量参与，干净目标仅在预测之后提供监督。O-N 和 O-G 是直接对照。区分同伴可用信息、训练监督和最终检测分数，分别检验留出去噪、正常响应、双向配平时滞及真实故障排序。

SKAB 公开 AP 相对 O-N 和 O-G 提高 0.00538 和 0.00694，三次同向，读取的负贡献仍在，源阈值在此域全报。真实源配平时滞系统 AUC 为 0.63936，主要提高 EL。PSM 未恢复，SMD 相对 O-G 的宏 AP 下降 0.00620，17/28 台提高仍不足以抵消主要损失。O-DN 只保留为局部有用的研究结果，一般检测仍用历史 Time-Generic。微弱异常、时频协同和混合目标学习的研究定位保留，冻结 QUERY 不涉及新适配。论文 V2.1 保持原状。本轮到此收束。

### 源侧 DN-Read 的决定与研究交接

[研究报告](experiments/lag_masked/range_restoration/innovation_read/preserved_own_read/report.html) · [方法](experiments/lag_masked/range_restoration/innovation_read/preserved_own_read/METHOD.md) · [配对结果](experiments/lag_masked/range_restoration/innovation_read/preserved_own_read/paired.csv) · [权重与推理](experiments/lag_masked/range_restoration/innovation_read/preserved_own_read/REPRODUCTION.md) · [既有精读](experiments/lag_masked/range_restoration/innovation_read/preserved_own_read/../relation_evidence/MATRIX.md)

自 4bbd220 接续。以 Time-Generic 作为同种子父状态。G-M0 为原一般检测器，G-O0 只开放已到达同伴。DN-All 与 DN-Read 共用 N＋DN、每种子初态定权和输入计划。后者固定 encoder、head、read.ar，只更新 8,345 个读取参数。历史 read_permissions 固定读取，更新方向和用途不同。原模型、旧 O-DN、Own-G、FrFT-G、混合目标研究与 V2.1 稿件保留原身份。

DN-Read 相对 DN-All 在 PSM、SWaT、SMD 上三次 AP 都提高。相对 G-M0，三个域的均值分别增加 0.00642、0.00149、0.00353，均为两次提高。PSM 的额外训练有益，SMD 的额外训练收益很小。SKAB 比原检测器低 0.03154，负读取仍存在。配平时滞系统 AUC 从 0.55058 经同权开放到 0.60660，读取训练后达 0.62311，低于全网的 0.63884。原八点弱变化系统 AUC 0.50200。

选择 DN-Read 作为下一阶段统一研发起点，G-M0 保持一般检测基准。决策基于主要域联合检测与动态响应两方面，不能推断通用部署、稳定的弱异常改善或目标适配收益。沿用 CLOSURE、CARMA 等对输入条件、监督和检测证据的区分。保持自身是工程性质，本轮没有分离每一组参数的独立作用。六条训练、冻结评价和方法选择已结束。研究总目标仍包括缺少可靠目标标签时的自身动态、跨变量响应、时频协同和混合无标签目标学习。

### 混合适配 U 的决定与研究交接

[完整报告](experiments/lag_masked/range_restoration/innovation_read/dn_read_adapt/report.html) · [协议](experiments/lag_masked/range_restoration/innovation_read/dn_read_adapt/PROTOCOL.md) · [复现](experiments/lag_masked/range_restoration/innovation_read/dn_read_adapt/REPRODUCTION.md) · [归档文献认识](experiments/lag_masked/range_restoration/innovation_read/dn_read_adapt/../relation_evidence/MATRIX.md)

从 336bb1b 的源侧 DN-Read 接续。研究总目标仍包括缺少可靠目标标签时的自身演化、跨变量动态响应、时频协同、微弱异常和混合适配。CLOSURE、CARMA 提醒区分同伴信息、学习目标与独立分数，PLDA 提醒困难正常与异常可混淆。此次只改变训练数据项，采用原纯时域联合分数。既有 Time-Generic、Own-G、FrFT-G、先前适配和 V2.1 均保留各自身份。

三个种子各自从同一个 Z 独立启动 S、PSM-U 和 SMD-U，源 N＋DN 完全匹配。保持自身且仅更新 8,345 个读取参数时，PSM 的 U−S AP 为 −0.00666，SMD 为 −0.00296，分别 0/3 与 1/3 正向，两域配对区间跨零。U−Z 分别 −0.00629 和 −0.00426。正常预测风险降低同时伴随异常重构误差降低，未转化为域级排名增益。SMD 13/28 台改善，配平时滞系统 AUC 从 S 的 0.62451 降至 0.60824。原八点弱变化仍接近随机，SKAB 的旧边界不变。

保留源侧 DN-Read 作为研发起点，不采用普通混合 U。结果不证明目标数据普遍无用，也没有分离某个污染窗口的因果影响。本轮完成并收束，不启动新方案。

### 已标注正常目标参照决定

[已标注正常参照报告](experiments/lag_masked/range_restoration/innovation_read/dn_read_normal_reference/report.html) · [配对表](experiments/lag_masked/range_restoration/innovation_read/dn_read_normal_reference/paired.csv) · [复现及权重](experiments/lag_masked/range_restoration/innovation_read/dn_read_normal_reference/REPRODUCTION.md) · [已有文献矩阵](experiments/lag_masked/range_restoration/innovation_read/dn_read_normal_reference/../relation_evidence/MATRIX.md)

从 b2f3bb9 的 DN-Read-Z 及其同曝光 S、混合 U 接续。研究总目标保留自身时间演化、跨变量响应、时频协同、微弱异常及缺标签条件下的目标学习。沿用 CLOSURE 与 CARMA 的启发，分别看条件预测、学习目标与最终判别。PLDA 提醒高损失也可能来自困难正常。本轮只在 ADAPT 使用额外标注确定完整正常窗口，冻结自身路径，仅训练 8,345 个读取参数。NREF 属于本项目的机会检验，权限独立于无标签 U。

两个域均归 B。PSM、SMD 三种子平均 AP 的 NREF−U 为 +0.00241、+0.00081，配对区间均跨零。相对 S 为 −0.00425、−0.00215，相对 Z 为 −0.00389、−0.00345。替换同时改变工况、重复度与输入能量。相对 S，SMD 的 26 台正常风险下降，全部 28 台事件预测误差也下降，读取的纯残差 AP 增量变小。正常窗口更新仍会降低部分事件的异常证据。配平时滞系统 AUC 在 PSM、SMD 参照分别为 0.62684、0.61343，原弱变化约 0.502。

保留源侧 DN-Read-Z 与一般检测参照 Time-Generic，论文 V2.1 保持原状。当前普通目标重构下没有继续开发无标签窗口筛选的净收益证据。后续若重启目标学习，首先需要独立依据说明如何保持事件与正常响应的可分性。此处不预设新变体。

### 当前决定与研究交接

12 月 17 日完成 [IEEE V3.1 导师审阅稿](../paper/ieee_v3_1/README.md)。基于 V3（7b35b62）修正 CATCH 的 PSM/SWaT/SMD 训练次数为 3/1/1，按设备核对。冻结指标与 DN-Read 配方不变。明确条件读取、固定自身与辅助去噪的证据层级，补充 Side-Tuning 定位，S/U/NREF 作为延伸检验。见[修订清单](../paper/ieee_v3_1/Revision-V3.1-zh.pdf)。

12 月 17 日完成 [IEEE 论文 V3](../paper/ieee_v3/README.md)，数据与研究记录冻结于 cd23ca268f1bb430b8540cef08d6b6c2652ced30。V2.1 原件保留。统一版本为源侧 DN-Read，Time-G 是共同遮挡父模型。开放同伴主要改善配平响应辨别，固定自身相对全网更新的 AP 增量在 PSM、SWaT、SMD 三次重复同向，SKAB 反向。辅助扰动贡献限于部分任务。普通目标重构、无标签筛选已收口，NREF 只作额外标签参照。原强度弱变化仍接近随机，时频优势与可靠目标学习仍待解决。文献继承与来源见[主张映射](../paper/ieee_v3/CLAIM_EVIDENCE_MAP.md)。

12 月 17 日从 5b52f2a 接续，保留 **DN-Read**。三次 Clean-Read 严格匹配父状态、各自原 λ、普通窗口、辅助窗口与遮挡，只把辅助预测及缓存改为干净输入。受扰输入相对干净输入的 AP 配对差在 PSM、SWaT 为 +0.00343、+0.00116，均三次同向；SMD 为 −0.00286，SKAB 为 −0.00371。配平时滞系统 AUC 增加 0.00384，原弱变化仍接近随机。

后续稿件以跨变量联合重构、自身保持与定向更新为主。区分条件信息、监督与评分，去噪优势限于受扰通道恢复及部分任务。目标学习边界遵循上方 U 与 NREF 结论。结束源侧配方选择，无新增实验待跑。V2.1 原稿保持。

[方法决定](experiments/lag_masked/range_restoration/innovation_read/clean_read_ablation/METHOD_DECISION.md) · [完整报告](experiments/lag_masked/range_restoration/innovation_read/clean_read_ablation/report.html) · [外部比较](experiments/lag_masked/range_restoration/innovation_read/clean_read_ablation/BENCHMARK.md) · [英文整合稿](experiments/lag_masked/range_restoration/innovation_read/clean_read_ablation/PAPER_UPDATE.md) · [复现](experiments/lag_masked/range_restoration/innovation_read/clean_read_ablation/REPRODUCTION.md)

## 历史研究定位（保留原记录）

**基线与实验基础较充分；原定主方法尚未确立。**

按[2026-11-18 的任务定义](#2026-11-18-混合无标签外部参照进度)和[2026-11-22 的方法论文归位](#2026-11-22-公开-tsad-方法论文归位)执行。第二篇研究训练异常标签不可用、正常与异常混合的公开多变量序列上的时频—时序表征、检测判据和目标学习。多源预训练与目标 Z／U／F 是同一方法的两阶段组织，各使用方式按实测范围报告。第一篇数据和企业数据排除。LEFT、TimeRadar、TimesFM、普通源重放及窗口加权保持原有归属与对照身份。固定候选的结论只约束其经验证的训练、评分和数据合同。研究类型的调整由用户决定。

用户撤销将 LEFT 跨域、重放与窗口加权实证结果作为第二篇最终贡献的裁定。原正文、14 页 PDF、24 个适配重复、历史指标、复现工具与权重身份在 [c65c81d 完整快照](https://github.com/codexpker/Hybrid/tree/c65c81d0d0a4df3db204225714e9a39984158dc3) 保持原状，作为基线与探索实验报告。停止该稿的投稿准备。[归档基线正文](../manuscript/next_generation_20261115/draft_left_empirical_before_history_development.md) · [固定源端点与曝光计划下的重复](experiments/left_fixed_exposure_repeats_20261128/README.md) · [主表及协议身份](experiments/left_evidence_freeze_20261128/README.md)

本版以共享的跨变量历史偏离表示连接源学习与目标 Z/U/F。实际骨干、历史模块、部署分数和学习权限见[活跃方法](../manuscript/next_generation_20261115/method_definition.md)。

## 历史开发记录

首版以完整 TimeRadar 为主体，联合训练因果历史、多变量、多尺度上下文，在当前复数时频表示与原生重构之间交互，首版保持原生副本方差评分。多源学习及目标 Z/U/F 属于同一模型。重放和加权作为工具与匹配对照。首个完整原型与三组矩阵见[当前方法定义](../manuscript/next_generation_20261115/method_definition.md)，实际模型见[timeradar_history_context.py](../src/hybrid_tsad/timeradar_history_context.py)。首轮两个共享源模型及四个完整U已经完成。公共Z相对匹配原生的AP差为PSM +0.002653、SWaT +0.006124；同轴U相对匹配原生为−0.033549、+0.003945，两域均未建立自身AP净适配收益。历史路径在固定正常源面板有实际作用和对应性，但不能据此宣称异常检测贡献成立。六份权重、八个新评分银行、实际成本和必要复算见[完整结果](experiments/timeradar_history_development/RESULTS.md)。初版 F 支持中每域仅一个合法正常末点，后续按完整正常块合同修订并完成正式 F。第二轮仅检验同架构的U期历史路径更新范围。

第二轮U更新范围实验完成。固定源历史路径、只更新decoder的B在PSM相对联合A的AP增量为0.034547，SWaT为0.003346并伴随VUS下降。B在两域的AP仍低于同轴Z。保留B作为后续完整验证的U候选。F资格修订后，两域各有413个合法的重叠正常末点，该合同的正式 F 与正常支持续训对照已完成。[四指标、复核与成本](experiments/timeradar_history_frozen_u/RESULTS.md)

第三轮完整 SMD28 已完成，TEP＋HAI 源折排除所有 SMD。B 相对同轴 History Z 的宏 AP 增加 0.017511，相对联合 A 和原生 C 分别减少 0.003117、0.001707。继续以同一 TimeRadar 历史上下文模型开展匹配比较，保留 B 作为有任务边界的候选。SMD F 仅 10/28 台符合固定标签支持要求，10 台合格设备的正式 F 及去项目源阶段比较已完成，其余 18 台保持 NA。[SMD28 逐设备与宏平均](experiments/timeradar_history_smd28/RESULTS.md)

五块双循环更新接受门暂停作为主方法执行，无已启动实验需续接，不默认加入作业队列。保留原数学定义及CPU归约检查。TimeRadar、TimesFM和LEFT各自归属及历史负结果保持独立，当前原型的作用检查不计为检测增量。

## 已归档的公开 TSAD 验证

此前完成官方完整 TimesFM 3.0 冻结历史隐藏表示条件化 LEFT：三个源折的五臂源续训、PSM／SWaT／SMD28 的 Z 评价，以及全部30个目标的原生 LEFT／历史条件模型配对重放 U，共15份源端与60份适配终点。原生 LEFT 分数保持不变，没有使用预测残差融合。该固定架构未建立相对匹配 LEFT 的有意义增量，受控弱变化及相对时滞对照也未支持异常特异收益；按本轮规则结束该架构扩展，保留小幅正项、逐机 U 收益与所有负项。不自动开展额外种子、污染、F 或新模块。新增历史足迹不能覆盖原512点 CAL 全集，当前操作指标记 NA，不重选校准点。仅关闭此次架构，不否定公开 TSAD、多源预训练和混合目标学习的总体问题。[完整结果](experiments/left_timesfm_hidden_20261126/RESULTS.md) · [同轴外部主表](experiments/left_timesfm_hidden_20261126/PUBLIC_Z.md)。

连续片段留出比较已完成 PSM、SWaT 和完整 SMD28 的三个匹配历史臂。PSM 正常 N 及 SMD 冻结 Z 给出官方历史相对两条留出对照的有限正项。三域同预算原生 LEFT 的 N 仍有更高 AP。非重叠历史替换和现有受控对照未建立正确历史对应关系或微弱异常、时滞机制的稳定收益。固定 TimesFM 条件化及留出重建系列在 `3a849977f7471a62ad679cf4022746e9764b0da0` 收口，证据范围为公开 Z、正常 N 和固定机制对照。 [留出结果与成本](experiments/left_holdout_history_20261127/RESULTS.md)

独立 CPU 原型的已知关系正对照通过，同历史绝对残差在原合成银行已接近满分，原门槛未通过且在两组不可达。随后四臂冻结公共 Z 验证覆盖 PSM、SWaT 和全部 SMD28。PSM 的确认时延相对附加残差及无确认分支有局部正项，完整方法在三域 AP 均低于原生 LEFT。依事前实用收益判据结束该候选，主要研究目标和多源 LEFT 基座仍由完整检测证据组织。 [合成探针](experiments/left_confirmed_delay_20261127/PROBE.md) · [公共 Z 四臂结果](experiments/left_confirmed_delay_20261127/PUBLIC_Z_RESULTS.md)

此前的固定 Pearson Self-lag/Cross-lag 关系预测头及关系误差评分已结束扩展。其256点历史、192点当前窗口及独立受控结果保留于[历史结果](experiments/left_history_relation_20261126/RESULTS.md)，不并入新架构的分数或贡献。

此前的两个目标折采用完整 LEFT，使用 TEP FaultFree Training 和 SMD28 正常训练记录学习两份维度专用的跨域源模型，并分别检验冻结使用、目标正常训练和自然混合更新。[两阶段公开验证](experiments/left_multisource_20261126/RESULTS.md)。历史人工干预实验对完整预训练 TimeRadar 的原生副本方差开展人工编辑配对学习，项目源记录为 TEP FaultFree Training 和 SMD 正常训练段，两个目标域为 PSM 与 SWaT。[源检测与自然混合 U 的完整结果](experiments/intervention_reference_20261126/RESULTS.md)。已结束的 Hankel 方案从多源正常轨迹学习分频段滞后子空间，在混合目标记录上交替估计正常轨迹、局部偏离和目标子空间。PSM、SWaT 首轮已完成。冻结源模型在两域公开排序上优于两种目标正常更新，但均落后于 LEFT；混合 U 未建立超出二次损失适配的排序增量。[固定结果](experiments/trajectory_subspace_20261126/RESULTS.md)。仅使用公开数据。SWaT 作为项目源排除目标时，新的两源折使用 TEP 正常训练与 SMD 正常训练。历史末点 V 折用过 SWaT 真实事件与 SMD 正常源，实测结论仍归其[冻结阶段稿](../manuscript/native_endpoint_v_research_20261126/manuscript.md)。下方日期条目为历史记录。


## 2026-11-22 公开 TSAD 方法论文归位

以多源预训练和目标 Z／U／F 为同一方法的两阶段结构，研究公开多变量混合无标签数据的时频—时序异常表示、检测与污染鲁棒性。第一篇数据与标签不进入实验。Hybrid 是待验证的所提方法，TimeRadar、LEFT、TimesFM 和主流检测器保留外部身份。此前实证稿、四旋转、MeanT 及其他已停止配方维持归档状态。

[公开主比较](../manuscript/next_generation_20261115/README.md)按原生共同轴、末点可用性和训练权限展示，之前的跨协议总览作为资产索引保留。冻结 TimeRadar 特征上的小规模合成监督评分头试验已归档。下一项[原生末点方差的源事件阶段排序](../manuscript/next_generation_20261115/method_definition.md)修改原解码器源学习，首折以 SWaT 公开源事件和 SWaT／SMD28 正常源训练数据面向持出的 PSM。当前已实现目标与源权限封装，尚未做训练。Self/Cross-lag、长历史、微弱异常与污染鲁棒性仍为单独待证问题。

## 2026-11-18 混合无标签外部参照进度

第二篇保留方法论文定位。核心任务是在训练异常标签不可用、正常与异常混合的时序数据上学习有效的时频—时序表征和检测判据。两阶段框架保留。目标域完整混合无标签方法比较可以直接进行，无需先证明零样本迁移成功或污染特异退化。

历史参照匹配训练结束作为论文核心候选的扩展。PSM 三种子排序正项、SMD28 的覆盖代价及固定 SWaT 的排序负项分别保留。TimeRadar 适配、TimeRCD 局部 FRFT 和数值诊断归档。TimeRadar、LEFT、TimeRCD 保留具名外部方法身份，旧 Hybrid 属于内部历史版本。原权重、分数和评价见各自冻结记录。

TSAD-C 已完成一次既有 SWaT 任务的兼容性检查，裁定停止本次接入。项目核对了 [UAI 2025 正式论文](https://proceedings.mlr.press/v286/ho25a.html) 与官方提交 [7013d7d](https://github.com/Armanfard-Lab/TSADC/tree/7013d7d2053044acdd3aa980bcf309d48f94de0d) 的 18 个归档文件哈希。现有资产是源码与文献，未找到完整训练和评分产物。

- 数据可以直接对接。沿用原 31 通道、FIT/SELECT/CAL/QUERY、192 点训练窗、13 个供体事件、512 个 CAL 点及 QUERY `[608535,944919)` 上的 22 个完整事件。B 替换 25,600／256,000 次训练窗口曝光，其时间标签正值曝光为 4,915,200／49,152,000。两者均为 10%，分母不同，物理受影响通道及原背景真实污染率未知。
- 评分语义已核清。把一个真实的 192 点因果滑窗的完整 Eq. 11 融合分数赋给末点，可以保留区间评分，再用原 512 点 CAL 的 q99／higher／严格大于做项目评价。发布代码同时存在掩码 RMSE 的归约分母差异，以及用分项 `score1` 做二值判断、用融合分数排序的差异。区间分数广播及发明末点残差均会改变评价含义。掩码设置须独立于封存标签。
- 发布版本需要修复训练与推理核心，超出本轮接线范围。CPU 反例确认测试的 20 条反向轨迹产生 `[20,31,192]`，无法直接 reshape 为 `[31,192,1]`。选择单轨迹、平均重建或平均误差会定义不同的扩散证据。训练中原图展开在 batch 大于 1 时交错样本的邻接矩阵。构造和入口还存在命名、调用签名及缺模块问题。完整论文实现需要重建并验证上述路径。

本轮 TSAD-C 结果记为 NA。实际训练和模型推理均为 0，GPU 成本 0。已有 SWaT LEFT/noU、普通 U A/B/C 和 History Mean512 仍按其原权限与 CAL 规则引用。此裁定只涉及固定发布版本在本任务的实现兼容性。

## 当前完整 V1（2026-11-04）

当前研究实现是 `src/hybrid_tsad/hybrid_v1/`：历史512、局部时频窗100、预测长度32；包含真实外置 TimeRadar FRFT、TimesFM 3.0 轻量因果块、LEFT 多尺度交互，以及项目适配的有限 Self-lag/Cross-lag。实际官方代码来源、复用边界及许可记录见[模块映射](hybrid_v1/paper_module_map.md)，模型配置见[架构](hybrid_v1/architecture.md)。

源预训练、Z/U、含正常适配/校准对照的F、系统消融、限定H5污染实验、MSL和受控wave1已有完成记录，详见[本次结果范围](hybrid_v1/progress_20261104.md)。实现完成与科研主张分开：稳定弱异常/滞后检测收益、融合创新和混合无标签污染鲁棒仍未得到充分支持，整体HOLD。下面100/400/5描述的是早期独立预测原型，不是当前V1配置。

## 保留的早期预测原型

这是独立Hybrid候选的工程化入口，不是完整TimeRadar的官方分支，也不是已证明有效的异常检测方法。原始实验快照和完整数据留在外部研究工作区，仓库不包含业务项目、数据、权重或论文PDF。

## TimeRadar与新增时域分支

TimeRadar的FRFT本身覆盖不同的时频表示域，不能把它简化为只含频率信息的编码器。新增时域编码器只是引入因果Patch建模的归纳偏置，并使用较长历史；它不保证提供非冗余信息。联合模型必须与同历史、同容量、同预算的单支路、简单拼接及固定分数融合比较。

早期候选使用末100点FRFT、400点因果时域分支、下一5点预测与辅助重建。100/400/5及辅助权重是该历史原型的配置，不是TimeRadar或TimesFM官方最优配方。其时域块为独立编写，不是移植TimesFM官方模型或继承其预训练能力；当前V1的实际外置因果块复用另见上述映射。

## 早期原型的范围记录（不覆盖上方 V1 状态）

|原方案|当前候选完成范围|
|---|---|
|异构多源预训练|已经有受限源数据上的单/多源训练资产，数据来自外部清单|
|时频—时域交互|已实现候选，互补性及跨域增益尚未证实|
|Zero-shot|仅用源训练与源校准；已见开发数据不称独立确认|
|无标签目标适配|总体设计保留，尚未完成新原型的正式实现与验收|
|事件级少样本适配|总体设计保留，旧冻结线性探针不代替本候选适配证据|
|正常与异常混合的无标签学习|尚未证明；多来源正常数据混合不等于异常污染鲁棒|

预测误差改善不等于异常检测改善。完整TimeRadar的回顾重建评分与本候选未来Patch预测输入权限不同，不直接把两张不同协议的AP表当作同任务改进。

## 修改和证据顺序

先阅读论文及其实际官方实现，记录固定版本、文件、函数、许可和适用边界，再提出明确变更合同。区分上游直接复用、独立实现、仅思想参考和未取得源码；没有官方实现不能虚构仓库。频域分支不是永久不可修改，但新修改需有具体问题证据及公平对照，不能在同一次实现中随意更改多个因素。

工程整理不修改冻结实验的模型、评分或随机性。不仅保留涨点代码，也保留基线、负结果、失败和恢复记录。任何性能声明必须绑定代码commit、配置、数据划分、种子、原始分数与评价协议。
