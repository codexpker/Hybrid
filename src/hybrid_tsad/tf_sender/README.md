# 发送端到期响应比较 v1

[实验结论](../../../docs/experiments/tf_sender_1218/README.md) · [父版固定来源与比较公式](../conditional_response/README.md) · [原配平流](../tf_balance/README.md)

代码父版 09df78d3c0131ed245b006bc3c6cd7fe950a49f4。原 TF 2025 Z 为唯一初始化。继承已核读 CATCH 3647c69、LEFT 3fadb48 的现有时频实现和 CAROTS 63a41f4 对关系保持与破坏的区分。新增出边聚合是本项目假设，无新作者代码。统计边仅指前缀预测关联。

## 实现与权限

- [outgoing.py](outgoing.py) 按每个接收端原先选中的唯一合法入边分组。直接使用已对齐的 ref，末端 T 和尺度 n 仅使用 k≤n−ℓ 的最大原尺度，接收区间 [T−k+1,T]，发送区间 [T−k+1−ℓ,T−ℓ]。不足 4 点时无信息。从不移动观测、读取未来、重选边或传递接收端分数。
- H 以 u=0、z=−w 构造临时参照，F 使用实际已到期的观测。二者均从各自参照完整计算 92 维特征及频带有效位。沿用逐点成对掩码和完整频带条件。按 ρ² × 前缀有效对比例 × k 点有效比例加权，各发送端以权重和与 1 的较大者为分母。无出边、未到期或缺测无配对时该项严格为零。独立批内矩阵乘法实现汇聚。
- 在 [Detector.scale](../conditional_local_events/detector.py) 的原比较器第一层与入边投影求和后、GELU 前加唯一的 64×92 共享投影。原 TF 全部参数和缓冲区冻结，所有模块 eval，无 dropout。初始化为零。原局部与系统 BCE 和无训练梯度的预测辅助项保持原样。F-ref 加载 F 同一权重，仅在新增路径使用 H 的响应参照。固定权重的原同伴交换只干预原入边比较，保持发送端新增路径不变。
- 复用 tf_balance.sampling.batches 的 new。每轮 TEP、HAI、脉冲、TEP、HAI、配平事件，各 8 窗。FIT 全部 192 点位于单一记录内。TEP 和 HAI 各 3,200 窗，脉冲 1,600，事件和弱变化 1,600。SELECT 与合成留出只作验证。实际观测仍按固定归档尺度输入，标签、边真值、设备 ID、阶段不参与网络前向。
- [train.py](train.py) 和 plan.json 锁定版本、流及判据。SMD 与 SKAB 相对 TF 均须正增量、平均至少 .005，各至少 15 与 17 胜，SMD 去 3-7 仍正。PSM、SWaT 和去最长 AP 损失最多 .005，最长持续与其余开头排名损失最多 .02。重点域至少一域 F−H、F−F-ref 同正，且两组对照各自两域平均均正。系统时滞 ≥.93，两个 h ≥.88。仅作为单种子开发判断，不按域选择端点。

## 复现

原 timeradar 环境，在独立工作根只读挂载归档数据及父版 results/conditional_local_events_v1、conditional_response_1218_v1、tf_balance_1218_v1 三个结果目录。保留原权重、plan、公开轴分数和指标、release 索引及 TF 逐格诊断。PYTHONPATH 指向当前 src，ATTR_DOC 指向带 balanced_interaction/plan.json 的 innovation_read 目录。OPENBLAS_NUM_THREADS 和 OMP_NUM_THREADS 为 1。每个 GPU 进程以 CUDA_VISIBLE_DEVICES 指定。新输出只写 results/tf_sender_1218_v1。

```bash
python -m hybrid_tsad.tf_sender.train check
CUDA_VISIBLE_DEVICES=0 python -m hybrid_tsad.tf_sender.train H &
CUDA_VISIBLE_DEVICES=1 python -m hybrid_tsad.tf_sender.train F &
CUDA_VISIBLE_DEVICES=3 python -m hybrid_tsad.tf_sender.diagnostics TF &
wait
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python -m hybrid_tsad.tf_sender.campaign $i &
done
wait
python -m hybrid_tsad.tf_sender.mechanisms
python -m hybrid_tsad.tf_sender.report
python -m hybrid_tsad.tf_sender.events
```

仅 2×1,200 步，FP32，AdamW，lr=wd=0.0001，clip=1，每个端点只取末步。训练检查不更新参数。归档基线分数只读。四路按原连续边界并行，保存 H、F、F-ref、TF 的分数和原 TF 主导通道的出边覆盖信息。各尺度冻结预激活只计算一次，复用原比较尾层和分类器。只有全体分数及身份封存、接缝重放完毕后才读取公开标签。mechanisms 可在所有受控结果齐备时提前计算，report 等待四份分片清单，events 等待 report 完成。

独立推理最小命令如下。输入为 FP32 的 N×通道×192 NumPy 数组，缺测用 NaN，输出为系统末点评分。只需原 TF 和对应端点权重及其身份文件，F-ref 直接读取 F。

```bash
python -m hybrid_tsad.tf_sender.inference F windows.npy scores.npy
```

[events.py](events.py) 固定原 TF 的局部四尺度 logmeanexp 最大通道，任一尺度有正权出边即为可用。每个设备、文件或单一长序列以 TF 在正常点的前 5% 固定样本，数量向上取整，同分按记录序。SKAB 文件内合并可评价片段筛尾，事件仍各片段独立。事件 AP 贡献按每个正点的并列组末端精度除以该记录正例总数求和。正常窗口表给出每台指定设备最高三点对应的 192 点输入边界，以及末 32 点内正常点的汇总；相邻窗口可重叠。百分位为各条公开轴完整升序平均秩除以长度。变动超过 ±3×10⁻⁶ 才计升降。原 TF 与 F 的差异衡量整个修改，F 与 F-ref 的同权差只反映新增响应。
