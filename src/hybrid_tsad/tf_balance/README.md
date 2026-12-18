# TF 的协调与破坏配平续训 v1

[本轮结论](../../../docs/experiments/tf_balance_1218/README.md) · [TF 实现和固定版本来源](../conditional_response/README.md) · [上一轮运行记录](../../../docs/experiments/conditional_response_1218/RUN.md)

继承 f03fe30e57b05adc53c22859df6eb7953ae2801a。CATCH、LEFT 的时频与条件预测经验沿用父实现。沿用对 CAROTS 关系保持的核读，四格、时刻标签和配对损失是项目独立假设。历史 Pair/Interaction 的方向抵消促使本轮在平均前分别计算四个 softplus。无新作者代码。TF 前向、原尺度信息、固定 own、92 维同边特征、多尺度原型、唯一系统评分保持原样。

## 权限和样本

- 2025 TF 的 2,000 步为历史预算。R/B/C 都重置 AdamW，FP32，lr 和 wd 各 0.0001，裁剪前记录全局范数，裁剪上限 1。只更新 response.weight 和 compare 的两个线性层与 LayerNorm，共 48,188 / 517,001。只有 compare 处于训练模式。原 source 损失提取为 source_from_output 以复用同次 dropout。预测辅助项只影响旧损失数值，无训练梯度。
- [配置与生成](sampling.py)在三个进程中逐步重放相同的 FIT 随机流。每轮顺序为 TEP、HAI、时滞、TEP、HAI、事件，各取 8 窗。200 轮中真实正常片段只在各自记录内取完整 192 点，代理编辑和恢复有独立元数据。替换最后一批时仍推进原流。每批按 x、可见位、局部标签、正常参照的连续字节计算 SHA-256。配对逆排列单独登记，真值 ID、幅度、真实滞后及配对编号均不进网络。
- 合成器在多取 32 点的驱动上生成滞后响应，通道随机重排。配平批前四格顺序为 N、J、R-only、D-only，后四格为两对未编辑与弱变化，再打乱。发送端起点 τ−ℓ，接收端 τ，标签只落在两异常格接收端的 τ 至末点。R-only 参照 N，D-only 参照 J。三阶段为 [−31,0]、[−190,−32]、[−384,−191]，正负各 100 组，幅度绝对值均匀取 [2,6]。弱变化正负由独立流分配给两个独立背景，末 8 点为 ±0.35σ。
- R 按原法，B 使用配平批，C 在相同配平批对两异常格和两正常格取四对 softplus(S正常−S异常) 均值，乘 0.5 加到旧损失。B 的 trace 同时记录该均值供核验，乘数为 0。所有其他批次为 0。真实代理、弱变化、脉冲批不加配对约束。

## 重放

使用归档 timeradar 环境，从独立工作根只读挂载父版数据、results/conditional_local_events_v1 和 results/conditional_response_1218_v1。后一目录需包含 P、TF 原诊断和 release/identity.json。设置 PYTHONPATH 指向本版 src，ATTR_DOC 指向含 balanced_interaction/plan.json 的 innovation_read 目录，OPENBLAS_NUM_THREADS 和 OMP_NUM_THREADS 均设 1。以下命令在包 hybrid_tsad.tf_balance 下调用，每个 GPU 进程分别设置 CUDA_VISIBLE_DEVICES。不要在已有输出根重训。

1. `python -m hybrid_tsad.tf_balance.train check` 登记父 SHA、代码、种子、流哈希和配对排列，核对遮挡、持续偏移、两种预测隔离、梯度及零权等价。使用最后一批配平 FIT 样本为 eval 核验锚点，不用于选择。三个进程每次在训练前和训练中都重算流。
2. 以 `python -m hybrid_tsad.tf_balance.train R` 为例，在 GPU 1、2、3 分别运行 R、B、C，GPU 0 同步运行 `python -m hybrid_tsad.tf_balance.diagnostics TF P`。每臂只保存 1,200 步。归因和斜坡共用同一进程，成本只计一次。
3. `python -m hybrid_tsad.tf_balance.campaign 0` 至 `campaign 3` 四路各占一张卡。非零路先在末步封存后完成对应臂的干预、机制和 SELECT 留出。各路按 R、B、C 顺序执行父评分器。全部诊断齐备后可执行 `python -m hybrid_tsad.tf_balance.analysis`。
4. `python -m hybrid_tsad.tf_balance.report` 等待 12 份 done.json，核对每份 67 条、权重身份、连续边界和文件摘要，核验历史 P/TF，封存后重放首尾和接缝，最后才接入公开标签。输出在 results/tf_balance_1218_v1/release。运行秒数和硬件相关文件摘要随重放变化，优先核对流、冻结状态、预测和分数。

SELECT 合成整窗沿用父版 256 个背景，每个背景两向共抽。独立斜坡以新种子 81218107 固定 256 背景，每个背景两向共享幅度，τ=−23，τ 至 τ+15 依次为 1/16 到 1。四格汇总将 N/J 合作负类，将 R-only/D-only 合作正类。表中 all 的 win 按 R-only 对 N、D-only 对 J 计算，另给全部四对直接比较。配平时滞按三批各 96 背景在六层同步重采样。弱变化每层独立 1,024 背景，正负同步。各版本共用 1,000 次抽样，区间取 2.5% 和 97.5% 分位。真实轴 SMD 按设备，SKAB 按文件，PSM/SWaT 按 1,024 点连续时间块，末块可短。无目标学习、阈值选择或按域切换。
