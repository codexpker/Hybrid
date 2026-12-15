# Time-G 的目标更新均衡与源侧保持

[完整 HTML 报告](report.html) · [协议和数学定义](PROTOCOL.md) · [复现与独立推理](REPRODUCTION.md)

**决策**　以独立 QUERY 的 AP 为主要依据，默认使用 Time-G + Generic-S 排序，普通混合 U0 作为适配基线。U3 减轻部分设备的负迁移，保留为机制对照。三个新方案均不足以统一替换 U0。源正常阈值在目标域产生大量误报，不能直接用于现场告警。

| QUERY 平均 AP | Z | S | U0 | U1 均衡 | U2 强化源重放 | U3 联用 | U3−U0 | U3−S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PSM | 0.49335 | 0.49863 | 0.48496 | 0.48475 | 0.48660 | 0.48833 | +0.00337 | −0.01030 |
| SMD | 0.52204 | 0.53487 | 0.52926 | 0.53097 | 0.52922 | 0.53203 | +0.00277 | −0.00283 |

三次训练内分别配对，再汇总。SMD 各状态每个种子一份共享权重，逐机算指标后等权平均 28 台。普通 U0 已按设备等权抽样且含完整源回放。U1 在每通道和每窗口限制极端梯度，U2 用源 FIT 一次确定的系数加强完整源损失。U2/U3 与 S 的源曝光相同但系数不同，U−S 不能单独识别目标数据效应。两个域均已有开发暴露。

PSM 最长事件相对 S 的百分秩差从 −0.03200 收窄至 −0.00723，三个种子仍都降秩。SMD 中 U3 相对 U0 的宏平均 AP 三次提高，原先受损的 14 台均回升，原先获益的 14 台中有 12 台回落。两域相对 U0 的实际误报率均上升。下一步优先验证目标窗口的正常性判断能否减少对异常的过度重构，同时保留对正常关系的学习。

## 数据入口

- [主表](main.csv) · [逐种子](by_seed.csv) · [逐任务](metrics.csv) · [配对汇总](paired.csv) · [逐种子效应](effects.csv)
- [SMD 逐机 AP](SMD.csv) · [逐机配对](device_pairs.csv) · [跨种子设备统计](device_means.csv) · [离散程度和集中度](spread.csv) · [原受益和受损设备](cohorts.csv)
- [PSM 全部 50 个事件](PSM.csv) · [全事件](events.csv) · [配对变化](event_pairs.csv) · [事件汇总](event_summary.csv) · [正常与异常误差](risk.csv)
- [源正常和判别留出](validation.csv) · [源端汇总](source_summary.csv) · [参数位移](updates.csv) · [记录步裁剪](clipping.csv)
- [梯度与 Adam 位移](steps.csv) · [逐批贡献](gradients.csv) · [逐种子](gradient_seed.csv) · [均值](gradient_means.csv) · [逐窗](window_shares.csv) · [逐通道](channels.csv.gz) · [通道汇总](channel_gradient.csv) · [设备汇总](device_gradient.csv) · [高能量复核](energy.csv)
- [标定](fit.json) · [训练身份](training.json) · [训练记录](training.csv) · [耗时](cost.csv) · [权重索引](weights.json) · [评分银行](banks.csv) · [回放版本](probes.csv) · [首步核对](first_step.csv)

18 个新增端点均自对应 Z 独立训练 2,000 步。独立推理包 Balance.zip 与研究数据分开交付。只在推理中使用原 Time-G 结构与五组遮挡的正式评分。
