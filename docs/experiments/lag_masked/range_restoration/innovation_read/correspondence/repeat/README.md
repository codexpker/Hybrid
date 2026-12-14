# 在联合检测器 D 上选择源侧训练目标

**采用 Generic 作为后续研发的默认源侧辅助目标。** 正常源预训练 Z 沿用原目标。继续源训练 S 和研究 PSM 混合训练 U 时，使用等能量高斯编辑判别。保留 Base 检查增加辅助任务的价值，保留 Relation 检查完整轨迹交换的特有价值。每种 U 必须保留相同源曝光的 S。

[完整 HTML 报告](report.html) · [三种子主表](main.csv) · [逐次绝对值](absolute.csv) · [论文实验段落草稿](PAPER.md) · [协议](PROTOCOL.md) · [复现、权重与评分索引](REPRODUCTION.md)

## 在相同的 PSM QUERY 上

| 源侧训练目标 | S 的 AP | U 的 AP | U − Base-U | U − S | U − Z | 相对 Base 的 U − S 变化 |
|---|---:|---:|---:|---:|---:|---:|
| Base | 0.49259 | 0.47586 | — | −0.01673 | −0.01507 | — |
| Relation | 0.49404 | 0.47931 | +0.00345 | −0.01473 | −0.01162 | +0.00200 |
| Generic | 0.49470 | 0.48150 | +0.00564 | −0.01321 | −0.00943 | +0.00352 |

三次训练均值，先配对再取平均。共同 Z 的平均 AP 为 0.49093。两种辅助训练的最终 U 都在三次训练中超过 Base-U。Generic 对 Relation 两胜一负，差值均值 +0.00219、样本标准差 0.00333。Relation 对 Base 的 AP 增量波动较小。Generic 的选择依据还包括 SMD 源端收益，尚无把握断言它普遍胜过 Relation。两者都仅有一次 U 超过自身 S。**不能把这项研发选择用作默认部署 U 的理由。**

[各状态五指标](query.csv) · [逐次差值](query_effects.csv) · [差值分布](query_summary.csv) · [读取分解](attribution.csv) · [全部事件](events.csv)

## 源端外推与机制边界

Generic-S 在 SMD 的宏平均 AP 三次均提高，三次平均增量为 0.00870，最小一次仅 0.00013。28 台中九台三次获益，七台三次退化。PSM 公开 AP 平均提高 0.00417，SWaT 和 SKAB 分别下降 0.00067 和 0.01005。Relation-S 在 SKAB 的损失较小，但在 SMD 的宏平均 AP 三次均低于 Base-S。以上均为公开面板的源续训对比。

纯残差读取增量扩大，主要伴随自身路径 AP 下降。正式排名改善不能说明读取已经普遍保留了事件偏离。沿用[原合成机制证据](../MECHANISMS.md)，Generic 缺少独立配对合成训练，不能据此主张弱变化或配平时滞检测有所改善。

[域级差值](public_effects.csv) · [逐设备及逐文件](units.csv) · [跨种子逐机 AP](smd.csv) · [集中度](spread.csv) · [异常降幅复核](outlier.csv) · [论文模型同轴参照](paper_summary.csv)
