# 已标注正常目标参照复现

[结论](README.md) · [报告](report.html) · [事前协议](PROTOCOL.md) · [代码](../../../../../../src/hybrid_tsad/lag_masked/dn_read_normal_reference/) · [原 U 的实现与资产](../dn_read_adapt/REPRODUCTION.md)

## 无私有数据的统计重建

在仓库或解压包根目录使用 Python 3.12、NumPy 和 pandas。在副本中操作，以免修改已交付统计。历史目录 dn_read_adapt 提供原始三状态聚合表及受控记录，保留相对路径。新训练及评价程序另需已授权的现有 PyTorch 项目环境。

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
export ATTR_DOC=docs/experiments/lag_masked/range_restoration/innovation_read
rr=hybrid_tsad.lag_masked.dn_read_normal_reference
d=$ATTR_DOC/dn_read_normal_reference
python -m "$rr.tables" "$d"
python -m "$rr.report" "$d"
```

程序核对原始三状态 261 行逐机指标、源计划、同种子遮挡与 λ、固定组摘要、正式 AP 分解、事件贡献总和及区间点估计。原受控结果从相邻目录 control_cells.csv 读入。结论文字对应本次封存资产。

## 重建训练与银行

使用授权存储的原始研究根目录，保留历史结果。Z、S、U 见[旧索引](../dn_read_adapt/reload.csv)，NREF 文件见[新权重索引](reload.csv)。新权重和逐窗计划、银行保存在 results/lag_masked_dn_read_normal_reference_v1。请在独立空白输出副本复现。训练代码快照 d162c54a293a63bca2534c24e426f92b267f0751，后加的评价文件会改变全包摘要。正式轨迹只保存第 2,000 步权重与优化器，其他时间点留下摘要和探针。

```bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m "$rr.schedule"
for i in 0 1 2 3; do
  case $i in
    0) jobs="2025:SMD 2026:PSM";;
    1) jobs="2026:SMD 2027:PSM";;
    2) jobs="2027:SMD";;
    3) jobs="2025:PSM";;
  esac
  (export CUDA_VISIBLE_DEVICES=$i
   for j in $jobs; do
     python -m "$rr.training" "${j%:*}" "${j#*:}"
   done) &
done
wait
CUDA_VISIBLE_DEVICES=0 python -m "$rr.run" 2025:SMD &
CUDA_VISIBLE_DEVICES=1 python -m "$rr.run" 2026:SMD &
CUDA_VISIBLE_DEVICES=2 python -m "$rr.run" 2027:SMD &
CUDA_VISIBLE_DEVICES=3 python -m "$rr.run" 2025:PSM 2026:PSM 2027:PSM &
wait
python -m "$rr.evaluate" collect
python -m "$rr.evaluate" 9
```

实际作业在相应训练完成后流水启动无标签评分。上述串行阶段便于复建。评价仅在六个端点全部封存后执行。将该结果根目录 release 的 CSV 放入 d 的副本，再执行离线统计。源 N、去噪及目标 N 的梯度先累积，再统一裁剪。每 100 步及首步记录梯度，裁剪计数覆盖全部步骤。U 与 NREF 的目标遮挡种子相同，S/U/NREF 的源计划、编辑与实际遮挡摘要必须一致。冻结组逐字节验证。探针、独立 CPU 重载及完整和加速接口按原逐元素绝对与相对容差 2×10⁻⁵ 比较。

## 权限和窗口

- 使用原目标正常训练统计缩放，PSM 包含正常验证段，SMD 按机。标注仅在构造 NREF 计划时用于识别 ADAPT 完整足迹内是否出现异常。边界采用原 Pool，混合窗口最早起点及最晚末点均与 QUERY 足迹分离。复核 PSM 连续分钟与有限观测、SMD 单文件连续行索引及加载值。PSM 32,000 槽，SMD 每机 1,142 或 1,143 槽。独立复核用 192 点指示卷积检查资格，按排列顺序用计数向量的首个最小值逐槽重放。
- [计划摘要](plans.csv)对应私有 plans/{域}/schedule.npz 的 ids、original、ends。target_plan 是拼接机器编号矩阵及新端点矩阵字节的 SHA-256。封存后新种子直接加载同一文件，无需训练时再读标签。八台未发生替换的设备仍受到共享模型中其他设备输入改变的影响。
- [覆盖](coverage.csv)和[分布](distribution.csv)按实际槽计，repeats 为曝光减唯一端点数，effective_endpoints 为总次数平方除以各端点次数平方和，只描述重复程度。covered_points 为观测足迹并集点数。energy 是每窗标准化坐标平方均值，diff_energy 是相邻差分平方均值。all_slots 按槽汇总，SMD 的时间索引以各机起点为零，无共同日历含义。
- 读取增量为五视图平均预测后的 joint 纯绝对残差 AP 减同权 own AP。正式联合分在每个遮挡下先算末点绝对误差和末片余弦偏离，再平均。经验 TPR₅ 为 ROC 插值。源正常校准阈值取相同 510 个源正常窗第 486 小的分数，严格大于才报警。实际 FPR 和 TPR 是 QUERY 末点比例。
- 同域同种子同记录配对。正常预测风险要求整窗正常，事件风险按事件点统计，均用末点通道均方差。事件 [start,stop) 以原始记录为索引，百分秩相对于同记录所有正常末点，平局半分。按两种替换顺序平均拆分正常和事件侧。各事件正点精确率之和除以对应设备总正点数和域设备数，贡献差相加还原 AP 差。
- 95% 配对区间沿用 full_draws，对完整事件和 1,536 点正常块赋共享指数权重，2,000 次重算 AP，稀疏记录保持固定，设备等权后再平均种子。它与训练标准差分别解释。三批配平时滞背景按噪声、lag、批次等权，gEL/gLE 固定发送形状，hEL/hLE 固定接收形状。弱变化沿用原正负编辑。没有新增合成训练。

## NREF 独立推理

使用 reload.csv 同一行 path 与 checkpoint。输入为有限浮点 [批次,192,通道]，沿用原标准化和记录边界。部署时不需要标签。第一列是原正式分，随后依次为 own、joint 纯绝对残差，两者平方误差，正式绝对项与余弦项。

```bash
python -m "$rr.run" infer "$path" "$checkpoint" windows.npy prediction.npy cpu
```
