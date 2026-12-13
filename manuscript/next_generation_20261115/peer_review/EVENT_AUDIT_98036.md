# machine-3-4 固定支持事件复核

2026-12-13 · Codex 新会话审查 · `review_independence: same-family` · `acceptance_status: provisional`

**总评 WARN。** 证据支持该事件在两种模型、三个种子下均未带来额外参数变化。应记为有效配对中的零增量，保留全部十台合格设备。未发现应判废的事件、优化器停摆或结果错配。结论限于基线 `98036a1` 及本次工作区补充材料的回顾性核查（`global_order/PROTOCOL.md:9`）。

下文代码相对 `src/hybrid_tsad/lag_masked/`，实验表相对 `docs/experiments/lag_masked/range_restoration/`。

## 按严重性列出的发现

**中等 · 外推与因果边界（E WARN）。** 按原始查询轴配齐 10 台 × A/C × 3 种子，共 60 组 F 与 normal_support。仅 machine-3-4 的六组逐对具有相同检查点摘要，AP、ROC-AUC、VUS-PR、VUS-ROC 也各仅六组持平。六次复用同一事件和采样方案，不能当作六个独立事件。大间隔在首批已存在，与源模型已能分开该批样本、源域尺度偏小及有限精度共同作用的解释相符。未改变尺度或精度，无法分离各自贡献，更不能据此认定事件监督普遍无效。

**中等 · 反事实范围（D PASS，机制解释有条件）。** 训练与回放均先累加正常支持和两个各占 0.5 的源损失梯度，再仅对 F 加排序项，按范数 1 裁剪，用新建 AdamW 更新，学习率和权重衰减均为 1e−4。每步对照复制当下 F 的模型、梯度与优化器，只省去该步排序项。`adam_delta` 比较更新后的参数，未比较每步的矩状态。完整优化器仅在终点与两份归档核对。原训练日志只抽查 F 的第 1、100、200 步。不可声称逐步独立重跑了两条完整轨迹（`engine.py:210–216,240–284`，`range_support_audit.py:83–149`）。

**轻微 · 复现限度（C WARN）。** 2025 走 ConfirmationRun，后两年走 PaperRun。六份回执的源模型、源计划、支持计划、终点与尺度和两套归档一致，12 份分数包摘要逐一匹配各自记录。包内键名随模式变化，包摘要不同与数值相同相容。这里仅交叉核对本地文件，未取得原始标签、权重或分数数组，未运行训练、GPU 或远程回放。终点状态及分数数组相等依赖归档断言。建议回执增加逐步 CSV 摘要及运行代码版本，避免仅凭 JSON 存在跳过重验（`range_support_audit.py:58–81,139–164`，`range_confirmation.py:35–41,56–63`，`range_paper_train.py:30–56`）。

可追溯记录包括 `confirmation/sealed/entity.csv:2748–2754`、`confirmation/sealed/identity.json:2380–2405,21588–21610`、`paper_completion/entity.csv:752,758,1064,1070,1376,1382,1688,1694`、`paper_completion/asset_inventory.csv:288–308` 及 `global_order/audit/*.json:2–10`。

## 独立复算

**事件与真值（A PASS，F 为 real_gt）。** 权限表 `../evidence/permissions.csv:26` 与 `paper_completion/events/events.csv:3449` 对应完整事件 [2734,3520)，正常支持 [512,1024)，查询 [9050,23687) 含 14,637 点、112 个阳性。首个查询窗从 8859 开始。按 `../timeradar_history_paper.py:56–69` 和 `data.py:97–121` 在内存重建 Linux 格式 NPZ，SHA-256 为 `c9aaf8f30152908fd131a67ecf54c5a711ac2eef2db27a7e73d9bacb9dd92b33`，与六份回执一致。三层各 229 个合法正端点，每层每步抽五个，权重均为 1/15。240 步覆盖正端点 682/687、负端点 413/413、正常重建端点 321/321。正负评分末 16 点在标注内，早期上下文可越过标注起点，正常重建整窗 192 点均在标注内。查询标签由封存清单读取（`../timeradar_history_paper_metrics.py:102–107`，`../timeradar_history_smd.py:181–189`），训练使用了支持标注派生的计划。

**尺度与数值（B PASS）。** 排序项为加权平均 softplus(1 − 正负分差 / a)，a 为正常源拟合集分数的未缩放 MAD，下限 1e−6。该尺度只用于训练，查询指标直接使用原分数。每源 128 为抽样参数，实际窗口数为记录数 r 乘 max(1,⌊128/r⌋)，精确数量需源记录或尺度回执确认（`engine.py:151–166,253–264`，`data.py:63–71`，`external_common_axis.py:37–52`）。

独立遍历六份 `global_order/audit/*.csv:2–241`，核对分差、softplus 输入及输出极值，重算 `global_order/support.csv:2–7` 各列均一致。softplus 输入范围 [−214.976,−35.201]，21,600 个配对项中 13,244 项浮点输出为零。全部 1,440 步加权损失为正，1,437 步排序梯度非零，最大范数 9.26e−16。仅 C 有 25 步累加梯度改变，最大差 2.61e−37，与 13 个触发裁剪的步骤无交集。每步实际参数位移范数为 0.01054–0.04248，局部配对参数差全为零。故不应写成“排序梯度全为零”或“裁剪消除了差异”。逐对原始值未存档，零项总数按逐步计数加总。
