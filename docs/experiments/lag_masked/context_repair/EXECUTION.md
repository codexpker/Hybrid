# 逐视图上下文修正与局部稳健学习

**12 月 9 日整包完成。** 固定完整候选 repair＋Huber 在两个开发目标的 QUERY AP 都低于自身 Z、共享 S 和同上下文平方 U。修正带来的 SWaT 局部正项保留，完整候选未建立净混合适配收益。[三组结果与复现](TABLES.md)

从 `d7a954fd8d97b332a0475ea17dbe2e52660f84be` 接续。主线为跨变量耦合与时滞下的弱分离检测和混合目标学习，沿用公开完整方法、同模型 Z/U/F、必要机制三组。工作基础为原始完整 lag_masked R0，seed2025，正常 SOURCE SELECT 第 4,000 步，SHA256 `8759a9d62191be7e87aee22aff71adf64a312a677303a38ab8ec2e56e55eb787`。全部 30 个原 Z 银行已逐项核对 checkpoint、银行哈希、目标数值与计划、公共及 QUERY 轴。范围约束的共同 warm、4c 和旧 F 继续按各自原身份引用。全位置预测的统计正确性不要求复合幂等。[外部主表](../external_comparison/README.md) · [训练定义核验](../reconstruction_constraint_design/definition_audit/REPORT.md)

## 固定定义与权限

保留 R0 网络参数、FRFT/lag 读取、W192/P16、五组外层遮挡及末点原评分。每个外层 view 单独将六个可见 patch 切成两个三 patch 子集，单视图入口分别隐藏 `H∪V1`、`H∪V2`，各自只预测新增隐藏的子集。两个对半结果合成该视图的可见上下文预测 `q`。修正 `a = (x−q)−clip(x−q,−tau_in,tau_in)`，外层可见输入改为 `x−stopgrad(a)`。另一外层视图独立计算。最终分数始终由原始观测和预测计算。这里使用当步网络、实际半梯度更新，目标 patch 项不受 Huber 影响上界约束。

正式前向统一 eval 数值模式，训练保留 autograd。共同 P 从 R0 权重以原源优化配置新建 AdamW，使用原 extend 计划前 800 步，两个分支使用之后 800 步，并复制共同选中 P 的优化器状态。真实正常源的 `outer MSE + .005 patch + inner MSE` 按域等权，inner 监督覆盖两次外层视图可见位置的并集，按对应坐标取均值。P 以正常 SELECT 的 outer＋inner 选权，raw/repair 各以本身正常 outer L0 选权。每 200 步并含第 0 步评估，平局取早。定标后在同一 P 上保存两种前向的正常风险、公共和 QUERY 银行。

tau_in 和 tau_out 分别是 P 的内层及原外层绝对正常残差的等域 q95。两源各 256 个固定 FIT 窗，按均权经验 CDF 的左逆计算，单位与原标准化输入相同，下限 1e−6。U/S 从各自 Z 新建 AdamW，使用原 2,000 步适配计划。raw/repair 分别做 PSM/SWaT 的平方 U 与 Huber U，保留目标 patch，目标不另计 inner 自监督。Huber 在 `|r|≤tau_out` 时使用 `r²`，否则为 `2*tau_out*|r|−tau_out²`。两份共享 S 各自保留两源正常 outer 和 inner，删除目标项。SWaT N 用既有已知正常 FIT 同预算平方重构，并核对相同正常 FIT/SELECT 面板。Z 的 SWaT 正常风险仅在选权封存后诊断，不进入源训练、阈值或选权。

外层训练 mask 使用原计划及随机流。为复现适配阶段同一步后续微批的原外层 mask，eval 前向结束后只在丢弃的零张量上推进历史 Dropout RNG。内层独立种子，不改变外层。正式五组外层 mask 沿旧入口，内层每组使用固定种子，单窗与批量的分配一致。部署按窗末发布。PSM、SWaT 和全部 SMD28 及机制银行均已有开发暴露。预先固定完整候选 repair＋Huber。

## 实测核验与队列

隐藏值干预检查通过。固定视图的 q、a、z、阶次网络、K/V 和隐藏预测均不变，覆盖内层两次和外层一次。大阈值精确复原原重构、L0 与评分，Huber 中心值和梯度精确匹配平方，inner 对重构 head 有直接梯度，outer 对 q 的修正路径断开。批量与单窗评分最大绝对差 4.47e−8。固定四个微批复现旧外层遮挡。测时用的临时阈值不进入正式定标。实际运行在已有 A40、PyTorch 2.12.0+cu130 环境。

| 真实微批初测 | raw | repair |
| --- | ---: | ---: |
| 两源训练步，秒 | 0.526 | 0.514 |
| SWaT U 和两源重放每步，秒 | 0.356 | 0.410 |
| SWaT 评分窗/秒 | 444.3 | 151.1 |

repair 的小批评分成本约为 raw 的 2.94 倍。每种前向约 399 万窗。匹配的 SWaT QUERY 作业实测 raw 759–765 秒，repair 2,241–2,254 秒。较早共享负载下的 raw 公共长轴约用 2,200 秒，实测工时包含共享竞争及 I/O。四卡按 P → 定标 → 双源续训/同权评分 → 固定目标适配执行，队列固定 **15 训练、1 定标、134 银行、16 机制作业**。

12 月 8 日实测共同 P 的两源 SELECT outer＋inner 从 1.050659 降至 0.993727，选第 800 步。唯一标尺为 `tau_in=1.5894843339920044`、`tau_out=1.535717487335205`。两个续训的起始权重与 AdamW 状态在归档上逐项核对为同一个 P。raw 和 repair 均选第 800 步，分别用时 440.62 和 576.54 秒。等源正常 SELECT outer L0 分别从 0.473543 降至 0.468197、从 0.477864 降至 0.471260。P 上同权修正扩大了正常隐藏预测误差，两条分支各自的正常学习均有改善。[定标](calibration.json) · [同权 P 正常风险](zero_source_risk.json) · [共同起步核验](fork_audit.json)

## 结果与归因

**公共检测。** repair Z 在 PSM、SWaT、SMD 的 AP 分别为 0.466569、0.714186、0.448336，raw Z 分别为 0.473963、0.707249、0.453960。相对 raw，repair 在 PSM、SMD 四指标都下降，SWaT 的 AP/VUS-PR/VUS-ROC 增加 0.006938/0.039900/0.035979，ROC-AUC 减少 0.000832。同权 P 直接开启修正时，PSM/SMD 公共 AP 分别改变 −0.001941/−0.013606，SWaT 改善 +0.003244。SMD repair 源续训取回 +0.011068 AP，但最终仍比 raw Z 少 0.005624，逐机 10 胜 18 负。原冻权外部参照在对应公共轴的 AP 为 TimeRadar PSM 0.494071、SWaT 0.734178，以及 TimeRCD SMD 0.474035。本轮未建立外部领先。P 相对 R0 的变化同时包含附加正常训练、inner 监督和训练数值模式，不能只归因于 inner。[表一](table1_public.md)

| 隔离 QUERY | 完整候选 U AP | U − 自身 Z | U − 同权限 S | Huber − 同上下文平方 | repair − raw，同为 Huber |
| --- | ---: | ---: | ---: | ---: | ---: |
| PSM | 0.465641 | −0.006825 | −0.007949 | −0.012156 | −0.011570 |
| SWaT | 0.662072 | −0.118788 | −0.118165 | −0.021282 | +0.020735 |

**目标学习。** Huber 相对平方在 raw 与 repair、PSM 与 SWaT 的四个匹配单元均使四指标下降。repair 的 SWaT AP 在平方和 Huber 下比同损失 raw 分别高 0.037491、0.020735，仍低于各自的 repair Z 与 S，且 ROC-AUC 和 VUS-ROC 均不及相应 raw U。PSM 的 repair 平方 U 相对自身 Z 和 S 四项均升，AP 分别 +0.005331、+0.004207，但对 raw 平方 U 的 AP 差为 −0.000745。它作为原定因子对照保留，不替代事前固定的 repair＋Huber 候选。完整候选在 SWaT 的 VUS-ROC 相对自身 Z/S 分别 +0.006668/+0.021563，AP、ROC-AUC 与 VUS-PR 都下降。[表二](table2_target.md) · [配对](table2_pairs.md) · [因子表](table3_factorial.md)

**已知正常 N。** SWaT SELECT 的 outer L0 从 Z 到 N，raw 为 0.076539→0.042518，repair 为 0.098779→0.048874。检测 AP 却分别下降 0.166433 和 0.015955。修正在 N 下仍保留显著 AP 局部差异，repair N 比 raw N 高 0.157589，VUS-ROC 略降。合法目标正常数据单独适配也能损害异常排序，混合污染不足以单独解释退化。对 repair N 的同权旁路，修正在正常 SELECT 使隐藏 MSE 从 0.044597 降至 0.036559，在正常 FIT 则从 0.066534 升至 0.097414。正常预测作用随面板而变。[正常风险](normal_target.md)

**机制。** 同一 P 上从 raw 切至 repair，系统弱变化 AUC 为 0.502423→0.502484，额外延迟为 0.619207→0.619412，两者基本不变。两份 repair＋Huber 的系统弱变化 AUC 为 0.502387（PSM）和 0.502466（SWaT），延迟分别为 0.619526、0.618996，接近原 R0 的 0.618013。repair Z 会修正约 15.30% 的合法平台改动可见坐标，改动坐标平均修正量 0.096386，并使同权合法平台的全窗隐藏 MSE 增加 0.071979。合法平台对 clean 的系统 AUC 由同权 raw P 的 0.758319 升到 repair P 的 0.900752，体现对合法持续偏移的误修正风险。它是固定合成条件间的排序比较，不能读成误报率。延迟银行的合法短时传播中，repair Z 修正约 19.15% 的改动可见坐标，但全窗隐藏 MSE 的同权差约 −0.000200。触发更多不代表隐藏预测更准确或检测更有效。[机制及修正](TABLES.md)

**裁定。** 安全隔离与局部目标的工程定义成立。现有证据支持保留修正在 SWaT 正常 N 及部分指标上的局部作用。Huber 对照未建立收益，完整候选缺少净适配和机制增量，不能替换工作版本。结论限于单种子和已开发暴露的目标及机制。本轮在固定范围收束。

**封存与成本。** 全部 166 项作业完成，训练/评分/机制分别为 3.023854/11.035413/0.258727 A40 进程小时，另含 19.174 秒定标，合计 14.323321 进程小时。GPU 队列从 12 月 8 日 22:44:20 到 12 月 9 日 02:28:45，墙钟约 3 小时 44 分。314 条单位结果的公共/QUERY 轴和正例分母逐项一致，333 条配对独立复算，独立 AP/ROC 核对最大差 3.33e−16。16 个机制端点保留 1,920 项分层对比和 1,296 项修正诊断。源分叉及 12 个目标端点的初态、优化器和对应计划已核对。[权重核验](fit_audit.json) · [评分与权重身份](sealed/identity.json) · [用时](sealed/costs.csv) · [复算](verification.json)

```sh
PYTHONPATH=src python -m hybrid_tsad.lag_masked.context_repair_run --check
PYTHONPATH=src python -m hybrid_tsad.lag_masked.context_repair_run --status
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m hybrid_tsad.lag_masked.context_repair_run --worker 0
PYTHONPATH=src python -m hybrid_tsad.lag_masked.context_repair_results --wait --external <axis-registry-dir>
```

每个 worker 索引和所用物理 GPU 明确登记，按输出和依赖领取作业。单种子开发范围为公共/QUERY PSM、SWaT、SMD28 和双域 U/S、单域正常 N，所有原机制强度保留。12 月 11 日导师审阅与 12 月 12 日阶段总结按原计划。
