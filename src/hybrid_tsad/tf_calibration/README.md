# V8 · B3 冻结分量校准

[研究结果](../../../docs/experiments/tf_calibration_1219/README.md) · [登记计划](plan.json) · [V7 私有输入依赖](../tf_mixed/README.md)

保留 B3-Z 为最终版本。以下命令从仓库根运行。仅审计公开代码、统计和汇总时，Python 标准库足够。

```bash
python src/hybrid_tsad/tf_calibration/audit.py
```

另装 NumPy、pandas 后可从仓库归档重建跨阶段总表。重新生成会写入 docs/experiments/tf_calibration_1219 的 comparison 文件和 external.csv。审计检查表格摘要、父版本、背景和映射、梯度、AP 贡献、V7 配对区间、逐机差、机制汇总及版本判定。它不能替代私有数据重放。

```bash
PYTHONPATH=src python -m hybrid_tsad.tf_calibration.comparison
```

## 独立推理

沿用 V6 同种子冻结模型和输入权限。windows.npz 含 x，形状 B × C × 192，使用归档的固定预处理单位。可选同形布尔 valid。输出每窗一个分数。默认研究版本 Z 只需原 B3 依赖。显式给设备名才使用实验映射，需对应年度的 maps.json、seal.json，二者在公开档案中分别带年份前缀，私有根按年度分目录。接口 Endpoint(year, device=None)(x, valid=None)。不需要目标标签、历史窗口或异常描述。

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m hybrid_tsad.tf_calibration.inference 2026 Z windows.npz z.npy
python -m hybrid_tsad.tf_calibration.inference 2026 machine-1-1 windows.npz mapped.npy
```

## 授权环境全流程复建

Linux、CUDA、V6 和 V7 原始归档及依赖。保留完整 results/tf_pool_1218_v6、results/tf_mixed_1218_v7 和历史权重树，使用尚不存在的 results/tf_calibration_1219_v8。登记拒绝覆盖。先校验计划、代码、数值身份和足迹。准备过程不需要评价标签。三组封存全部完成再运行评价。

```bash
set -eu
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=hybrid_tsad.tf_calibration
python -m "$p.prepare" register
CUDA_VISIBLE_DEVICES=0 python -m "$p.prepare" 2025 & a=$!
CUDA_VISIBLE_DEVICES=1 python -m "$p.prepare" 2026 & b=$!
CUDA_VISIBLE_DEVICES=2 python -m "$p.prepare" 2027 & c=$!
wait "$a"
wait "$b"
wait "$c"
CUDA_VISIBLE_DEVICES=3 python -m "$p.verify" & a=$!
python -m "$p.query" & b=$!
python -m "$p.replay" & c=$!
wait "$a"
wait "$b"
wait "$c"
python -m "$p.release"
```

输出在独立根的 release。重建时登记时间、阶段时长及相关摘要会改变。按种子、设备、统计、最终指标及版本判定核对。不要将私有输出根或逐点银行上传。
