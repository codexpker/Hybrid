# DN-Read 目标学习复现

[协议](PROTOCOL.md) · [训练与评价模块](../../../../../../src/hybrid_tsad/lag_masked/dn_read_adapt/) · [初态和计划锁](../../../../../../src/hybrid_tsad/lag_masked/dn_read_adapt/plan.json) · [权重](training.csv) · [重载](reload.csv) · [源校准](normal.csv) · [冻结 QUERY 银行](scores.csv) · [受控银行](controlled_banks.csv)

## 公开表格离线重建

在仓库或复现包的根目录使用 Python、pandas、NumPy。保留相邻 preserved_own_read 的 metrics 和 mechanism_seed。建议在副本中运行。

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
export ATTR_DOC=docs/experiments/lag_masked/range_restoration/innovation_read
d=$ATTR_DOC/dn_read_adapt
da=hybrid_tsad.lag_masked.dn_read_adapt
python -m "$da.tables" "$d"
python -m "$da.report" "$d"
```

## 无标签独立推理

从 [索引](reload.csv) 同一行取 path 和 checkpoint 摘要。Z 是 DN-Read，S 跨域共用，PSM 和 SMD 各表示一份 U。输入为依原正常统计预处理的有限浮点 [B,192,C] 数组，窗口不得跨记录，末点到达后发布。使用包含完整 src 的授权环境，指定 CPU 或 cuda。

```bash
python -m "$da.run" infer "$path" "$checkpoint" windows.npy prediction.npy cpu
```

输出七列依次为正式分、同权自身与联合纯绝对残差、两者平方误差、正式绝对项与余弦项。只部署第一列。纯残差先平均五组预测再计算偏差，正式分先按视图计算偏差。加载时核对 SHA、父身份、目标计划和 λ。逐窗信号、银行与检查点留在授权存储。

## 重跑固定实验

使用已有 PyTorch 项目环境、四张 A40、原始授权数据与[前轮资产](../preserved_own_read/REPRODUCTION.md)，保留 [time_adapt 的目标索引](../time_adapt/inputs.json)。使用新输出根目录或在空白副本执行，避免覆盖归档。训练代码快照 ff1081bb9ad15158c2053653ece82d7346338524，后续增加评价模块，包级源码摘要随之变化。训练阶段取该快照的 src 可复原 training.csv 中的整包摘要。

```bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=0 python -m "$da.training" check
for i in 0 1 2 3; do
  case $i in
    0) jobs="2025:PSM 2026:S";;
    1) jobs="2026:SMD 2027:PSM";;
    2) jobs="2027:SMD 2026:PSM";;
    3) jobs="2025:S 2027:S 2025:SMD";;
  esac
  (export CUDA_VISIBLE_DEVICES=$i
   for j in $jobs; do
     python -m "$da.training" "${j%:*}" "${j#*:}"
   done) &
done
wait
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python -m "$da.run" worker "$i" &
done
wait
python -m "$da.evaluate" collect
python -m "$da.evaluate" 8
```

实际训练与无标签评分按权重就绪流水执行。上面的串行阶段写法便于复建。将 results/lag_masked_dn_read_adapt_v1/release 中的统计 CSV 放到副本的 d 目录后，再执行离线重建。报告解读对应本次归档，重复计算出现新数值时应重新核对解读。训练不加载目标异常标签，真实标签仅用于最终评价。零系数副本比较更新向量，绝对最大差低于 10⁻⁶、相对范数差低于 10⁻⁴。冻结摘要精确比较。自身函数核验使用原绝对和相对容差 2×10⁻⁵。

## 统计口径

- PSM 与 SMD 使用各自正常训练记录的历史标准化，PSM 共享正常验证统计，SMD 逐机。原 ADAPT 与 QUERY 的完整窗足迹隔离。每步 16 个目标窗，PSM 共 32,000 次，SMD 每机 1,142 或 1,143 次，合计也为 32,000。每源 8 个常规与 4 个编辑窗。遮挡摘要对实际进入源常规前向的张量和编辑轮换号累计，源编辑摘要复用前轮定义。每 100 步及首步记录裁剪前梯度，目标梯度取累计向量减源向量。
- 经验 TPR₅ 在完整经验 ROC 插值。每一模型复用同一 510 个源正常窗，以排序后第 486 个分数为界，严格大于才报警。域间阈值不重估。实际 FPR 与 TPR 是末点比例。正常风险仅用 192 点足迹完整正常的窗口，事件风险为事件点；均为预测末点跨通道均方误差。
- AP 配对区间沿用 full_draws。正类连续事件和负类 1,536 点时间块各用一个指数权重，跨状态和种子共享，每次先逐机算 AP 再平均 28 台和三个种子，取 2,000 次的 2.5% 与 97.5% 分位。支持不足的记录固定，见 blocks.csv。设备集合固定，不是新设备泛化区间。设备前三正增量占比以全部正增量之和为分母。
- 事件 [start,stop) 用原记录索引，百分秩按同设备 QUERY 全部负点计算，平局半分。替换正常分布和事件分数的两种顺序等权分解。每事件正点精确率之和除以该机总正点数、再除以域设备数，贡献之差求和应还原域 AP 差。
- 配平时滞沿用 EE、LL 合法和 EL、LE 错位。gEL 与 gLE 固定发送形状分别对 EE 和 LL，hEL 和 hLE 固定接收形状。每批每层先算 AUC，再等权汇总三个背景批次、三个 lag 和两个噪声层。弱变化按同背景无编辑与双方向编辑计算。已知接收端仅作局部诊断。三个训练种子不增加独立背景数量。

## 运行核对

- 快路径逐元素沿用 |误差| ≤ 2×10⁻⁵ + 2×10⁻⁵ |完整前向|。scores.csv 的 error 为七列中最大的未缩放绝对差。初次离线汇总只检验绝对差，遗漏相对项。追查最大值出现在 2026 S 的 machine-3-11，末批联合平方误差参考值 3,632.0498 对应差 0.00073242，该批正式分最大差 0.00000191。已按原逐元素规则复核，保留所有设备。零系数副本的更新最大差 7.45×10⁻⁹，冻结张量摘要仍逐字节相同。
- 受控入口初次调用漏载第三批 CLEAN 索引，在首个受控文件写出前中止。恢复既有 2026137000 后，用旧 Z 的接收端观测和排列逐层复核，48 项 Z 分层汇总 AUC 与前轮一致。未重训。
- [曲线](curve.csv)、[零系数副本](zero.csv)、[检查点](preservation.csv)、[受控索引](controlled_banks.csv)和[逐机原值](metrics.csv)均由同一套训练及评价程序生成。详见[文献认识](../relation_evidence/MATRIX.md)。原实验和论文版本保持独立。
