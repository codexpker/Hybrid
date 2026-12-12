# 读取后归一化与完整模型证据

[英文正文与 PDF](../../../../../manuscript/next_generation_20261115/README.md) · [可编辑主表](tables/main_tables.tex) · [横向分组预览](tables/main_tables.pdf) · [近邻与独立性审查](SOURCES.md)

## 一、完整方法的公共检测

[表一](tables/table1.md)沿用全部同轴公共资产。冻结源训练、随机初始化目标正常训练、多源初始化目标正常训练三种条件下，完整读取相对完整 MMA 的公共 AP 差在 PSM 分别为 +0.0427、+0.0118、+0.0166，在 SMD 分别为 +0.0232、+0.0197、+0.0249，两个域的四指标均值均改善。SWaT 的源冻结 AP 和两项 VUS 下降。官方 TimeRadar 在 PSM、SWaT 的点级排名更强，C 在三个域的两项 VUS 均更高。相同评价点仍需区分模型到达时刻和正常数据权限。[事件与逐机记录](../paper_completion/RESULTS.md)

## 二、同版目标学习

[表二](tables/table2.md)保留三次重复。SMD 的 U−S 为 +0.0139 AP，C 相对 MMA 的目标数据交互仅为 +0.0034。PSM 的 U−S 为 −0.0136。PSM 上加入支持事件比仅正常支持高 0.0450，仍低于 MMA-F 0.0190。固定十台 SMD 中 C-F 超过 MMA-F 的有九台，但加入事件只改善三台，最大一台贡献正差之和的 56%。固定支持不代表独立事件抽样。所有目标均有开发暴露。旧支持单次明细与 LEFT 回放参照在附录中保留。

## 三、结构、机制和计算成本

[表三](tables/table3.md)增加两个匹配重训对照。沿特征轴 64 维使用单位 L2（范数下限 1e−12）或 LayerNorm（总体方差加 1e−5，无仿射参数）。新对照和 C 均为 180,533 个参数。实现身份 l2 和 layer_norm 与原坐标消融 D/E 区分。每种子从相同的 MMA 正常选中权重和相同读取初态开始，完整 4,000 步，确定性前向保留反传，正常源等权损失每 200 步选权并包含第零步。全程不新增 U/F。

| C 减重训对照 | 数据集 | AP | ROC-AUC | VUS-PR | VUS-ROC |
|---|---|---:|---:|---:|---:|
| 单位 L2 | PSM | −0.000006 | −0.000005 | −0.000047 | −0.000021 |
| 单位 L2 | SWaT | +0.000006 | −0.000007 | +0.000220 | +0.000017 |
| 单位 L2 | SMD | +0.000022 | +0.000017 | +0.000093 | +0.000015 |
| LayerNorm | PSM | +0.029687 | +0.014099 | +0.028519 | +0.014559 |
| LayerNorm | SWaT | +0.002049 | +0.003353 | +0.001564 | −0.003356 |
| LayerNorm | SMD | +0.001472 | +0.001649 | −0.005039 | +0.002827 |

MMA 的 patch 投影和每层 Mixer 都执行近单位化。三次重复、每次 30 个 TEP 和 32 个 HAI 正常验证窗口、五对遮挡共 1,471,680 个编码向量，平均范数 0.9999844。它们不是独立抽样。对封存 C 同权改用 L2，头输入向量差的平均范数为 1.48e−5，窗末分数平均绝对变化 2.27e−6。四窗微批（末批允许较小）中，完整损失梯度相对差的中位数在 e、r、编码器、读取、头部分别为 0.118536、0.000062、0.000202、0.000281、0.000146。正文第 4.3 节推导径向梯度经过最后一层归一化的衰减。LayerNorm 同权替换带来约 2.65 的分数平均绝对变化，因其同时改变均值与幅度，必须看重训结果。

**创新性判断。** C 对直接加法的 AP 增量在九个域与训练重复组合均为正。相对标准 L2，每个域都有正负方向，逐次 AP 差绝对值小于 0.00013。支持控制读取后的尺度，尚无证据表明按编码半径恢复有独立实质增量。保留 C，贡献限定于在物理对齐和可见性约束下按共同坐标读取变量片段，及这种完整实现的限定域实证。特定 K/V 对应只在部分任务有增量。八点 0.35σ 系统判断及配平时序仍近随机。三次重复没有预设等效界，不能证明普遍等价。新增对照未覆盖迁移，不能把公开 Z 的近似外推为 U/F 等价。

## 复建材料

- [初始化、选权、训练时间与哈希](identity.csv) · [全部检查点正常风险](curves.csv) · [评分回执](scoring.csv) · [180 条公共指标](entity.csv)
- [逐次配对](paired_run.csv) · [逐设备配对](paired_device.csv) · [训练离散度](paired_summary.csv) · [固定权重干预](interventions.csv)
- [原始代码](../../../../../src/hybrid_tsad/lag_masked/range_norm.py) · [同权及效率入口](../../../../../src/hybrid_tsad/lag_masked/range_norm_audit.py) · [效率表](efficiency.tex)

在具备原始合法数据与评分环境的仓库根目录中，沿用原 lag_masked 的依赖、训练计划和 warm 资产。使用新结果根 results/lag_masked_range_norm_v1，权重与逐点银行留在实验服务器。现有模型和评分不写入 Git。基于原始树加入 model、engine 和 range_norm 后启动四个 worker，启动时目录代码摘要不含随后部署的只读 range_norm_audit。目录摘要按 LF 规范化整个 lag_masked 子树。训练时 range_norm.py 文件末尾还有一个空行，提交时仅清理该空行。[执行树逐文件摘要](train_tree.json)对应服务器启动时的 67 个文件，整体 SHA256 为 21071d61fa70bc2bcc249d8f4fcb250b953a2c1be2564cd45a1f89beefd7262c。除上述空行，入口加载的 17 个包内模块逐文件核对一致。服务器树另有 7 个未加载的历史报告脚本版本不同，不含本地的 propagation_timing_results.py 和 projection_definition_audit.py。直接对当前仓库全目录取哈希会不同。复核运行身份使用这份执行树清单、原始回执与模型和银行哈希，避免把后续文稿脚本一并当作训练改动。脚本只认完成回执。中断时先确认原 worker 已退出，再清理对应未完成任务的独占空目录。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1
python -m hybrid_tsad.lag_masked.range_norm verify
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i python -m hybrid_tsad.lag_masked.range_norm worker --index "$i" &
done
wait
python -m hybrid_tsad.lag_masked.range_norm collect
for job in receipts diagnose A C TimeRadar LEFT; do
    CUDA_VISIBLE_DEVICES=0 python -m hybrid_tsad.lag_masked.range_norm_audit "$job"
done
```

在仓库中将新根目录的 CSV 放入本目录，运行以下命令，原论文主表输入无需再评分。

```bash
python scripts/range_postread.py
python scripts/range_c_main_tables.py docs/experiments/lag_masked/range_restoration/normalization/tables --pdf
python scripts/build_range_c_review.py --output tmp/submission --pdf --refresh-source
```

6 条训练共 1.847 进程小时，180 份公共评分共 7.671 进程小时。首轮 4 卡作业约 2 小时 26 分钟内完成训练、评分、指标复算与首次计时。训练和评分有共享负载，这些进程时间不等于独占 GPU 时间。AP、ROC-AUC 独立核对最大误差 4.45e−16 以内。首次计时与 CPU 指标汇总并行，结果保留在 first_timing。论文采用指标汇总结束后的同设置单卡复测，计时前后该卡均无其他计算进程。单卡单次测试会受主机调度和频率影响。外部方法按各自原生可用时间解释，TimeRadar 使用一个窗口的十个副本，LEFT 包括主机端归约。计算量只计列明的稠密矩阵乘加。
