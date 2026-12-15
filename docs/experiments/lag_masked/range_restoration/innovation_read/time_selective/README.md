# Time-G 混合适配中的正常性引导

[HTML 研究报告](report.html) · [方法与固定协议](PROTOCOL.md) · [训练、复建和独立推理](REPRODUCTION.md)

U4 从原 Z 开始，用同种子的冻结 Generic-S 按窗口估计自身历史一致性、读取带来的跨视图一致性变化和多视图稳定性。每种子用独立于目标的 512 个正常源 FIT 窗口确定标尺。仅改变目标项的贡献，所有目标窗口保留。

**决策**　保留 Generic-S 作为默认排序模型，普通 U0 作为适配基线。U4 的 AP 增幅很小，相对 S 和 U3 均没有形成稳定的实际优势。停止扩充这项权重方案。

| 独立 QUERY | S | U0 | U1 | U3 | U4 | U4−U0 | U4−U3 | U4−S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PSM | 0.49863 | 0.48496 | 0.48475 | 0.48833 | 0.48643 | +0.00148 | −0.00190 | −0.01220 |
| SMD | 0.53487 | 0.52926 | 0.53097 | 0.53203 | 0.52977 | +0.00051 | −0.00227 | −0.00510 |

三种子平均 AP，差值在舍入前配对。SMD 每种子一份共享模型，按 28 台设备等权。U4 相对 S 在 SMD 的 VUS-PR、VUS-ROC 和经验 TPR@5% 三次都提高，普通 U0 已有类似优势。U4 在 PSM 的最长事件上仍三次低于 S。两域的源阈值实际误报都高于 U0。这里的默认选择限于排序。

## 结果入口

- [七个状态的逐任务绝对值](all_tasks.csv) · [主结果](main.csv) · [三次训练](by_seed.csv) · [逐次配对](effects.csv) · [配对统计](paired.csv)
- [SMD 全部设备](SMD.csv) · [设备配对](device_pairs.csv) · [设备均值](device_means.csv) · [原受损与受益组](cohorts.csv) · [增量分布和集中度](spread.csv)
- [PSM 全部 50 个事件](PSM.csv) · [QUERY 事后赋权](PSM_post.csv) · [逐事件变化](event_pairs.csv) · [三次汇总](event_summary.csv)
- [训练窗口权重分层](weight_groups.csv) · [同设备对照](weight_matched.csv) · [训练事件](adapt_events.csv) · [分布](weight_hist.csv) · [正常误差与识别能力](weight_separation.csv) · [误差分层](weight_error_bins.csv)
- [源端能力](source_summary.csv) · [正常和事件风险](risk.csv) · [梯度与同状态 AdamW 干预](gradients.csv) · [设备贡献](gradient_devices.csv) · [逐窗贡献](window_shares.csv) · [高能量回放](energy.csv)
- [标尺](fit.json) · [权重计算身份](inference.json) · [训练配置](training.json) · [参数变化](updates.csv) · [模型索引](weights.json) · [新增评分银行](banks.csv) · [既有银行](../time_balance/banks.csv)

研究以已有开发域为限。窗口统计使用完整 192 点足迹；按原末点定义计算正式 QUERY 排名。权重反向检查中的异常标签仅在六个模型全部封存后使用。PSM 的 QUERY 事件和适配期事件分别存档。独立推理包 Selective.zip 单独交付。
