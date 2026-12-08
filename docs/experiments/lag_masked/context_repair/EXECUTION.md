# 逐视图上下文修正与局部稳健学习

从 `d7a954fd8d97b332a0475ea17dbe2e52660f84be` 接续。主线为跨变量耦合与时滞下的弱分离检测和混合目标学习，沿用公开完整方法、同模型 Z/U/F、必要机制三组。工作基础为原始完整 lag_masked R0，seed2025，正常 SOURCE SELECT 第 4,000 步，SHA256 `8759a9d62191be7e87aee22aff71adf64a312a677303a38ab8ec2e56e55eb787`。全部 30 个原 Z 银行已逐项核对 checkpoint、银行哈希、目标数值与计划、公共及 QUERY 轴。范围约束的共同 warm、4c 和旧 F 继续按各自原身份引用。全位置预测的统计正确性不要求复合幂等。[外部主表](../external_comparison/README.md) · [训练定义核验](../reconstruction_constraint_design/definition_audit/REPORT.md)

## 固定定义与权限

保留 R0 网络参数、FRFT/lag 读取、W192/P16、五组外层遮挡及末点原评分。每个外层 view 单独将六个可见 patch 切成两个三 patch 子集，单视图入口分别隐藏 `H∪V1`、`H∪V2`，各自只预测新增隐藏的子集。两个对半结果合成该视图的可见上下文预测 `q`。修正 `a = (x−q)−clip(x−q,−tau_in,tau_in)`，外层可见输入改为 `x−stopgrad(a)`。另一外层视图独立计算。最终分数始终由原始观测和预测计算。这里使用当步网络、实际半梯度更新，目标 patch 项不受 Huber 影响上界约束。

正式前向统一 eval 数值模式，训练保留 autograd。共同 P 从 R0 权重以原源优化配置新建 AdamW，使用原 extend 计划前 800 步，两个分支使用之后 800 步，并复制共同选中 P 的优化器状态。真实正常源的 `outer MSE + .005 patch + inner MSE` 按域等权，inner 监督覆盖两次外层视图可见位置的并集，按对应坐标取均值。P 以正常 SELECT 的 outer＋inner 选权，raw/repair 各以本身正常 outer L0 选权。每 200 步并含第 0 步评估，平局取早。定标后在同一 P 上保存两种前向的正常风险、公共和 QUERY 银行。

tau_in 和 tau_out 分别是 P 的内层及原外层绝对正常残差的等域 q95。两源各 256 个固定 FIT 窗，按均权经验 CDF 的左逆计算，单位与原标准化输入相同，下限 1e−6。U/S 从各自 Z 新建 AdamW，使用原 2,000 步适配计划。raw/repair 分别做 PSM/SWaT 的平方 U 与 Huber U，保留目标 patch，目标不另计 inner 自监督。两份共享 S 各自保留两源正常 outer 和 inner，删除目标项。SWaT N 用既有已知正常 FIT 同预算平方重构，并核对相同正常 FIT/SELECT 面板。Z 的 SWaT 正常风险仅在选权封存后诊断，不进入源训练、阈值或选权。

外层训练 mask 使用原计划及随机流。为复现适配阶段同一步后续微批的原外层 mask，eval 前向结束后只在丢弃的零张量上推进历史 Dropout RNG。内层独立种子，不改变外层。正式五组外层 mask 沿旧入口，内层每组使用固定种子，单窗与批量的分配一致。部署按窗末发布。PSM、SWaT 和全部 SMD28 及机制银行均已有开发暴露。预先固定完整候选 repair＋Huber。

## 实测核验与队列

隐藏值干预检查通过。固定视图的 q、a、z、阶次网络、K/V 和隐藏预测均不变，覆盖内层两次和外层一次。大阈值精确复原原重构、L0 与评分，Huber 中心值和梯度精确匹配平方，inner 对重构 head 有直接梯度，outer 对 q 的修正路径断开。批量与单窗评分最大绝对差 4.47e−8。固定四个微批复现旧外层遮挡。测时用的临时阈值不进入正式定标。实际运行在已有 A40、PyTorch 2.12.0+cu130 环境。

| 真实微批初测 | raw | repair |
| --- | ---: | ---: |
| 两源训练步，秒 | 0.526 | 0.514 |
| SWaT U 和两源重放每步，秒 | 0.356 | 0.410 |
| SWaT 评分窗/秒 | 444.3 | 151.1 |

repair 的实测评分成本约为 raw 的 2.94 倍。每种前向预定约 399 万窗，按单卡测时投影，评分约需合计 9.85 A40 进程小时，训练另约 3 小时，机制/CPU 归约另计。四卡不同作业并行，目前主要依赖为 P → 定标 → 双源续训/同权评分 → 固定目标适配，预计上海时间 12 月 9 日凌晨完成核心运行，按共享卡与设备实际吞吐更新。队列固定 **15 训练、1 定标、134 银行、16 机制作业**，已启动 P，暂无新增检测结论。

12 月 8 日实测共同 P 的两源 SELECT outer＋inner 从 1.050659 降至 0.993727，选第 800 步。唯一标尺为 `tau_in=1.5894843339920044`、`tau_out=1.535717487335205`。两个续训的起始权重与 AdamW 状态在归档上逐项核对为同一个 P。raw 和 repair 均选第 800 步，分别用时 440.62 和 576.54 秒。等源正常 SELECT outer L0 分别从 0.473543 降至 0.468197、从 0.477864 降至 0.471260。P 上同权修正扩大了正常隐藏预测误差，两条分支各自的正常学习均有改善，公共与目标检测尚待完成。[定标](calibration.json) · [同权 P 正常风险](zero_source_risk.json) · [共同起步核验](fork_audit.json)

```sh
PYTHONPATH=src python -m hybrid_tsad.lag_masked.context_repair_run --check
PYTHONPATH=src python -m hybrid_tsad.lag_masked.context_repair_run --status
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m hybrid_tsad.lag_masked.context_repair_run --worker 0
PYTHONPATH=src python -m hybrid_tsad.lag_masked.context_repair_results --wait --external <axis-registry-dir>
```

每个 worker 索引和所用物理 GPU 明确登记，按输出和依赖领取作业。单种子开发范围为公共/QUERY PSM、SWaT、SMD28 和双域 U/S、单域正常 N，所有原机制强度保留。12 月 11 日导师审阅与 12 月 12 日阶段总结按原计划。
