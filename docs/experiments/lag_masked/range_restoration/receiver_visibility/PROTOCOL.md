# 接收变量遮挡和可见信息辨识

父提交 `88b83e74f3db38c26f047e9a9b91e040c3964827`。固定 seed2025 的 C 及其 patch embedding。四格交叉学习预测和已知正常生成过程的条件预测参照，以及原遮挡和仅遮挡当前接收变量。公共 C 三种子及同版目标证据为主结果。

[四格结果与触发依据](DIAGNOSIS.md) · [独立修订和阶段判断](RESULTS.md)。

使用封存 384→192 生成记录 `2026120500+i`，及固定同过程重复 `2026122100+i`。平台两组种子从 `2026121500`、`2026123100` 开始。每个条件 96 个基础记录。生成对照沿原 lag 4/8/16、噪声 0.04/0.4、0.35σ 八点弱变化与平台。相同种子在六个 lag/噪声层共享 bootstrap 重抽索引。每次先对五组遮挡平均，再在基础记录级成对重抽 2,000 次，报告百分位 95% 区间。原遮挡中真实 sender 末点在 0–2 或 3–5 组可见的两个层使用相同固定分组。局部按已知接收变量评价，系统始终平均所有变量。

对每对正常驱动和跟随，若可见驱动点在窗内则采用 \(0.8x_{t-\ell}\) 预测跟随。若已到达且窗内的跟随点可见，则采用 \(0.8\sigma_x^2/(0.8^2\sigma_x^2+\sigma_\epsilon^2)\) 乘该观测来预测驱动。缺少对应点时使用零均值。恢复四对完整置换并核验封存样本逐点不变。预测计算对全部变量、全部隐藏位置对称，编辑身份只用于评价。所有评分固定 C embedding、绝对残差、patch cosine、末点、变量平均、五组平均。正常 MSE 按每个位置只采用一次该位置隐藏时的预测。

**条件训练判据。** 两个银行分别要求解析参照的正常隐藏 MSE 改善和系统延迟对合法传播 AUC 增量的配对 95% 区间下界均大于 0，系统配对分差增量为正，且六个 lag/噪声层至少四层 AUC 增量为正。按每个层等权平均。此判据在打开诊断分数之前固定，不使用真实目标指标或已知位置局部结果启动训练。

达到条件只允许 seed2025 接收变量遮挡的 C 与同信息完整 MMA，从各自固定 warm/零读取初态续训 4,000 步。MMA 如满足前向和梯度等价则复用 A。只评价公共 Z 及固定机制。原延迟编辑在评分末点幅度不同，所有延迟结论与原 A 和组内均值参照并列。

```sh
PYTHONPATH=src python -m hybrid_tsad.lag_masked.receiver_visibility
```

触发后，直接逐接收变量定义预测，以独立 C 代码身份学习。优化复用逐通道独立编码器对全可见、两组自身遮挡的表示。为某接收变量计算共同阶次时，先排除该变量的全可见表示，再加入它当前隐藏视图的表示。候选时间、可见性以及 K/V 仍按该视图计算，所有分量保留梯度。推理可直接取得末 patch 的读出，前向和梯度与逐变量直算在预检中校验。完整 MMA 的预测不依赖其他变量，额外信息安排的损失及梯度等价性校验通过，复用 seed2025 A。候选只运行公共 Z 和固定机制，其余 C 表格的身份独立。

```sh
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python -m hybrid_tsad.lag_masked.receiver_visibility_fit preflight
# 每卡各启动一个 worker，CUDA_VISIBLE_DEVICES 和参数对应其物理索引。
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 python -m hybrid_tsad.lag_masked.receiver_visibility_fit worker 0
PYTHONPATH=src python -m hybrid_tsad.lag_masked.receiver_visibility_results collect
PYTHONPATH=src python -m hybrid_tsad.lag_masked.receiver_visibility_results publish
```
