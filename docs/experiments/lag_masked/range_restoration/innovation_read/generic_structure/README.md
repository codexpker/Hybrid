# 固定 Generic 训练后，跨变量读取与分数阶坐标分别贡献多少？

[完整 HTML 报告](report.html) · [统一数学定义与方法图](METHOD.md) · [实验协议](PROTOCOL.md) · [英文方法与实验草稿](PAPER.md) · [复现与独立推理](REPRODUCTION.md)

**后续研发选用 Time-G。** 保留独立训练的 Own-G 作为自身信息对照，FrFT-G 用于检验读取内部的时频增量。Time-G 保留过去线性预测、通道内遮挡编码、基于可见残差的关系偏置、多滞后跨变量读取和幅度控制，使用零阶坐标。先按正常源验证选权，再以 Generic 续训。所有域统一执行原末点评分。

## 检测证据

| 公开 AP | Own-G | Time-G | FrFT-G | Time-G − Own-G | FrFT-G − Time-G |
|---|---:|---:|---:|---:|---:|
| PSM | 0.43113 | 0.48856 | 0.48613 | +0.05743 | −0.00243 |
| SWaT | 0.71555 | 0.71710 | 0.71716 | +0.00155 | +0.00006 |
| SMD | 0.47171 | 0.48757 | 0.48870 | +0.01585 | +0.00113 |
| SKAB | 0.64219 | 0.65839 | 0.65320 | +0.01620 | −0.00519 |

差值先配对再舍入。三次训练中，Time-G 相对 Own-G 在 PSM、SMD、SKAB 均提高 AP。SWaT 的 AP 变化小且伴随三项指标下降。FrFT-G 在 SMD 的 ROC-AUC、VUS-ROC 与经验 TPR@5% 三次都优于 Time-G，但 AP 只在一次重复中提高。不能由此主张动态阶次普遍优于固定坐标。设备、事件和训练种子的分母分别保留。

[五指标与范围](main.csv) · [逐种子原值](absolute.csv) · [配对差](effects.csv) · [汇总](paired.csv) · [逐设备与文件](units.csv) · [SMD 设备分布](smd.csv) · [集中度](concentration.csv) · [历史参照](reference_summary.csv)

## 能力边界

合成实验使用单独父权重和一个训练种子。Time-G 在驱动可见条件下把响应斜率恢复到 0.736，配平时滞系统 AUC 达 0.576，仍有明显方向差异。三种模型在原八点 0.35σ 上都接近随机。强持续正控不能代替微弱变化结论。只有完整 FrFT 具备同预算 Base 对照。在该模型上，Generic 令正式时滞系统 AUC 下降 0.01785。不能把各模型从 Z 到续训终点的变化全归给辅助损失。

[合成主表](synthetic_main.csv) · [原始分层](synthetic.csv) · [同背景配对](synthetic_paired.csv) · [配对区间](synthetic_effects.csv) · [响应斜率](response.csv)

[既有 PSM 隔离 QUERY](../correspondence/repeat/README.md) 上完整 FrFT 的 Generic-U 比 Generic-S 平均低 0.01321 AP。本轮只增加 11 个真实源端点和 4 个合成端点。Time-G 是否能在同曝光 S 和自身初始化之上获得混合目标学习收益，是下一项待验证问题。

[模型与训练计划](models.csv) · [导出权重摘要](weights.json) · [公开评分索引](banks.csv) · [合成银行索引](mechanism_banks.json) · [推理实测](performance_summary.csv) · [正常源风险](normal_summary.csv) · [路径核验](check.json)
