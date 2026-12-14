# 复现与逐窗口文件索引

正式模型及生成器取自 0ef027d7700580d687fe72f221801b25137f354e。上一轮输入定义、正式末点和核对表取自 2f47788dae139bf8d045161457a127c031b080e8。使用项目根目录运行以下入口。默认输入为原内部冻结权重目录和上一轮的合成评分目录，输出写入独立 records 目录。需要原 PyTorch 环境、NumPy、SciPy、scikit-learn、pandas 和 Matplotlib。

```bash
export PYTHONPATH=src
for seed in 2025 2026 2027
do
  python -m hybrid_tsad.lag_masked.conditional_gap "$seed" --root results --prev results/weak_readout --out records
done
python -m hybrid_tsad.lag_masked.conditional_gap_results --root records --out rebuilt
python -m hybrid_tsad.lag_masked.conditional_gap_figures --root records --out rebuilt
```

已有本轮逐样本文件时只需最后两条。携带 official.npz 的副本直接使用其冻结正式分数，首次提取时从上一轮评分复原。只需重算检测表时在 results 入口传 --scores-only。可在便携版解压根目录使用此选项，无需 PyTorch。清单中的训练种子对应同一原始输入。逐位置文件在内部独立交付目录，未纳入 Git。推理用三张 A40，各一份权重，每份 24,576 窗，批量 128。每卡提取和写入约 19.1–19.2 秒，未包含模型加载和本地统计。无优化器。

## 逐样本读取

[records.csv](records.csv) 给出层号 k、角色 role、行号 row、生成种子、lag、σ、原始八个通道在随机重排后的列号、末点五次可见性。channel_0 与 channel_4 为指定驱动和接收列。clean 与 weak 共用行号和生成种子。fit 独立。所有下标从零开始。每份文件按行号对齐。

- 每个 seed 目录的 k_role.npz 保存 pred [行,5,8,192]、cos [行,5,8,12]、local [行,5,8] 和 official [行]。同一 patch 的 16 点共享余弦偏离。local 是各 mask 各通道末点绝对残差加余弦，official 是复算的五组系统均值。k_role_error.npz 保存同形状的 signed、absolute、z，均为每个隐藏位置的误差。
- [masks.csv](masks.csv) 与各目录的 masks.npy 标记第一视图的隐藏位。值为 1 时使用第一视图的预测，值为 0 时取互补视图。给定 t，用 t//16 取片段。每组只保存被遮挡位置的输出。
- oracle/k_role_input.npz 提供 x [行,192,8]、order、generator_seed、各视图 signed、absolute、z。oracle/k_clean.npz 和 k_fit.npz 提供 mu、var、visible [行,5,8,192]。weak 与 clean 的这些量逐元素相同，存一份供两者共用。驱动列的 visible 固定为假，统计驱动可见率只取跟随列。没有把窗外位置循环移回。
- oracle/k_role_scores.npz 含末点 visible 和按训练种子命名的数组 [行,6,2,13]。第 0 至 4 行视图各自评分，第 5 行为五组读出。层级为接收、系统。分数顺序见代码 SCORES。official.npz 是上一轮正式五组评分，键为 seed_k_role，列为接收与系统。新推理最大差低于 10⁻⁶。因浮点末位可改变近并列排名，五组正式分数始终使用已核对的原值。36 组局部和系统正式指标与上一轮一致。
- 每个 seed 的 receipt.json 保存预测文件 SHA-256。[identity.csv](identity.csv) 记录权重和环境。[isolation.csv](isolation.csv) 对比同背景末片段隐藏预测。

```python
from pathlib import Path
import numpy as np
r = Path("records")
row, mask, t = 0, 2, 191
x = np.load(r/"oracle/0_weak_input.npz")
c = x["order"][row, 4]
ix = (row, mask, c, t)
frozen = np.load(r/"2025/0_weak.npz")
errors = np.load(r/"2025/0_weak_error.npz")
reference = np.load(r/"oracle/0_clean.npz")
print(x["x"][row,t,c], frozen["pred"][ix], errors["signed"][ix],
      errors["absolute"][ix], frozen["cos"][row,mask,c,t//16])
print(reference["mu"][ix], reference["var"][ix], reference["visible"][ix])
```

## 结果字典

- [errors.csv](errors.csv) 是接收变量干净记录的分布、分位数、方差、理论风险、标准化误差与覆盖率。span 为末 1、8 或全部 192 点。condition 为全部、可见或不可见。mask=all 在误差层面汇集视图。visible 是分层前可见比例，fraction 是当前条件比例。[prediction.csv](prediction.csv) 是全部角色的接收及系统误差。[gain.csv](gain.csv) 是可见斜率和聚类区间。[visibility.csv](visibility.csv) 是按滞后、噪声和 mask 枚举的可见性。[theory.csv](theory.csv) 是单视图理论 AUC。
- [main.csv](main.csv) 保存五组均值的主结果及种子样本标准差，单位为比例。[thresholds.csv](thresholds.csv) 为独立 FIT 阈值。[summary.csv](summary.csv) 中 main 为完整五组，seen_n 将末点可见组数分为 0–5 档，strata 标明有效层数。visible/missing 在每个层内按各 mask 样本数加权其指标，n 为视图数。paired_visible/paired_missing 对混合可见性的相同背景固定选最小合格 mask 编号，n 为背景数。该辅助分析不具有部署权限。
- [detection.csv](detection.csv) 保留每个训练种子、每层、每个 mask 或组别的完整指标。[runs.csv](runs.csv) 为逐种子宏平均。[paired.csv](paired.csv) 为主结果与匹配可见性差的区间。主表所有 AUC 和 AP 分层对照 scikit-learn，AUC 并列计半分。
