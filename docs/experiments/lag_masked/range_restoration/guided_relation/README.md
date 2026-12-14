# 第四轮 · 显式关系与可预测性校准

[完整 HTML 报告](report.html) · [结论](FINDINGS.md) · [固定协议与数学定义](PROTOCOL.md)

## 复现入口

新模块均位于 `src/hybrid_tsad/lag_masked/guided_*.py`。在 c4581e0 的研究环境上使用现有 PyTorch、torch-frft、NumPy、SciPy、pandas、scikit-learn。运行目录是已有数据与 results 的工程根，计算端为 Linux + CUDA。读入版本固定的 TEP、HAI、PSM、SWaT 与 28 个 SMD 记录、合法窗口计划和 C 源检查点。第三轮原始续训目录在 `tmp/interval_relation16/out`，包含种子子目录及 scores。将私有资产挂载到这些相对位置，勿将数据、权重或服务器配置纳入源码。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1
lm=hybrid_tsad.lag_masked.guided
python -m ${lm}_check
for arm in B1 B2; do
    python -m ${lm}_adapt verify "$arm"
    python -m ${lm}_train source "$arm"
    for seed in 2025 2026 2027; do
        python -m ${lm}_train syn "$arm" "$seed"
    done
done
python -m ${lm}_synthetic oracle:0 regression:0
for seed in 2025 2026 2027; do
    python -m ${lm}_synthetic frozen:$seed B0:$seed B1:$seed B2:$seed
done
python -m ${lm}_metrics mechanism
python -m ${lm}_replay
python -m ${lm}_audit
```

上述训练可分卡并行。真实数据的 inference 与 training 工作者可与合成阶段重叠。每台可用 GPU 各启动一组以下进程，按输出身份锁分配作业，父模型齐备后自动放行；CPU 评价只需一份，按银行封存回执加载标签。

```bash
python -m ${lm}_queue training &
python -m ${lm}_queue infer &
python -m ${lm}_metrics watch
wait
python -m ${lm}_archive
python -m ${lm}_verify
```

结果目录 `results/lag_masked_guided_v1` 中 syn、real 分别保存合成、真实学习曲线和检查点。mechanism 保存逐背景局部读出、配对关系、阈值、预测误差充分统计与标尺。banks 保存逐时点评分、网络和输入身份、标尺及独立复算的指标；Z 覆盖两个轴的并集，S/U 只存 QUERY。各银行 scores 轴为时间、权限、读出；权限依次为源、目标正常，首两列读出未经校准变换，额外权限不重复计入。用 models.csv、scales.csv、banks.csv 定位模型和标尺。数据和训练种子身份由协议、原始 SHA 及本轮清单共同给出。引导层的主干与原 LagRead 共用同一计算定义，CUDA 图捕获时从原始切片索引还原相同的 lag 常量。训练代码沿用原生目标与采样计划。适配保留逐微批原随机流，交付训练入口采用原生反向。guided_adapt 的图重放仅用于微批核对。

单独推理输入为已按相应研究协议标准化的 FP32 数组，形状为窗口数 × 192 × 通道数。按需切换模型、任务与标尺，必须同时替换对应资产。输出为通道分数、系统分数、整个系统的正常阈值及超阈指示。真实源标尺只适用于相应参数，不能拿冻结态的标尺直接用于 U。

```bash
root=results/lag_masked_guided_v1
python -m ${lm}_predict windows.npy "$root/syn/B1/2025/selected.pt" "$root/mechanism/B12025/calibration.pt" output.npz
```

从导出的 CSV 和 FINDINGS.md 在本目录重建表格和 HTML，不需 GPU。由仓库根执行

```bash
python src/hybrid_tsad/lag_masked/guided_report.py docs/experiments/lag_masked/range_restoration/guided_relation
```

## 表格口径

- 预测和识别用 prediction、learning、identification，最后一张只看末点需要的发送样本可见时的 OLS 规则。前两张的网络识别看末片候选合法时的注意力。二者分母不同。
- weak、timing 完整保留逐层、逐方向与局部结果。detection、delay、noise 先按层均值再汇总训练重复。timing 的 bank 0、1、2 依次为两份原银行和独立抽样。paired 是基于背景聚类的近似区间，不把五对 mask 或训练种子当独立背景。
- location、attribution、calibration 报告驱动通道首位、超阈构成及难度分布。replay 对照旧 A0。各区间使用的关系可靠性分箱以末八点为准，尺度列为预测标准差的均值，rms 为标准化残差均方根，tail 仅是绝对值大于 1.96 的描述统计。
- real、domains、c_repeats、contrasts、effects 对应逐设备成绩、域均值、冻结 C 的训练重复、同轴逐机差及差值汇总。AP 收益集中度为前三台正增量之和除全部正增量和，无正项时不定义。计时为各进程墙钟，包含共卡等待，不能直接相加当作独占 GPU 时间。

## 实际核验与恢复

从原 C 扩展的合成训练每步每层 8 条，AdamW 学习率 0.001，衰减 0.0001，范数裁剪 1，4000 步；验证每 200 步含零步，按五对遮挡、六层等权全位置 MSE 选择。真实扩展从对应原 MMA warm 开始，每源每步 16 窗、微批 4、源等权。真实源选择每 200 步含 0 步，按既有两个正常验证面板原生损失等域平均最小，平局取早。B1 比 C 增加 5 个参数，B2 增加 6 个。U 的目标为 16 个目标窗口的原生损失加两源各 8 个窗口损失的半权和。S 删除目标项。全量更新，AdamW 0.0001、衰减 0.0001、裁剪 1、2000 步固定终点，确定性 eval 保留梯度。目标与源随机流分开，保留原遮挡抽样的随机数消耗。TimeRadar 的源数据绑定、LEFT 的独立 AP/ROC 校验、原 Range 扩展与混合回放执行器经已有模块调用。

训练的图加速试算曾发生 CUDA 内存访问错误。切换到原生入口后，对所有接触过图训练的 8 条轨迹执行完整原生复算，见 equivalence.csv。模型及 Adam 的最大逐张量差均为零。guided_equivalence 仅用于该次审计，常规复现不需要重复。首次真实评分发现 CUDA Graph 未持有 mask 存储到最后一次重放。隔离当时的 138 份回执，每份用新分配遮挡的原生前向复查首批、第二批、后续每 128 批以及尾批，发现受影响银行从偏移 48 开始分离。仅 10 份 PSM/SWaT 通过全部抽查后复用，128 份被隔离的评分不计入结果。固定闭包保留输入后使用同一批检查重新评分。恢复明细列于 recovery.csv。原始合成入口无 CUDA Graph，第三轮 A0 的 48 个模型×条件组最大差低于 1.5×10⁻⁶。check、replay 和 verify 分别覆盖隐藏干预、第三轮对照与原 C 全轴分数一致性。所有 GPU 作业都已退出。

本地私有交付目录保留 syn、real、mechanism、banks 和 verification，另有 parents/C{seed}.pt 与 parents/B0{seed}.pt。真实 B2 冻结推理示例使用 real/B2/source/selected.pt 与 banks/B2/2025/Z/shared/source.pt。对应目标需替换为同名 U 的 final.pt 和该任务的 source.pt，输入仍使用原协议的标准化数值。运行环境需 PyTorch、NumPy、torch-frft 和 vendor 目录，加载仅限可信本地权重。公开仓库不包含受限原始观测、模型权重和逐点真实评分。
