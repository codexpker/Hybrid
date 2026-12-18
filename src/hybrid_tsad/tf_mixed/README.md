# V7 · 只更新 B3 的两个残差权重

从 edfef562f782115a1d393edf16bc74728a23072c 接续。需要 [V6](../tf_pool/README.md) 的同版本依赖、CUDA、g++、完整私有树与原数据，另需原 numeric.npy 和 plan.npz。不要覆盖旧输出。公开检出可单独运行 `python src/hybrid_tsad/tf_mixed/audit.py`，无需 GPU、权重或私有时间序列。见[结果和证据](../../../docs/experiments/tf_mixed_1218/README.md)。

## 单模型重载

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m hybrid_tsad.tf_mixed.inference 2026 PSM-U windows.npz scores.npy
```

输入为固定预处理坐标下的 x，形状 B × C × 192，可附同形 valid。输出为每窗一个系统 logit。允许的臂名为 Z、S、S-extra、PSM-U、SMD-U，显式选择相应冻结权重。U 是实验端点。推理折回两个 β，无需载入辅助窗口、目标域统计、真实编辑或 QUERY 标签。软件接口为 `Endpoint(year, arm)(x, observed)`。除 V6 对应种子独立入口资产外，非 Z 需要私有输出根下对应种子的 weights.json，等同本轮发布的年度 weights 清单。

## 从空白 V7 根复验

仓库根目录、Linux、四张 GPU。输入清单相对于仓库根目录。schedule 在生成数据计划时拒绝覆盖已有 V7 根。缓存按原始记录在 CPU 取窗，四个进程按目录互斥领用 75 个任务。每个任务生成哈希和完成标志。拟合和封存按种子依赖执行，两个评价进程均等待三个分数封存标记。若个别进程异常应先查日志和完成标记，避免其他进程无限等待。

```bash
set -eu
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run() {
  device=$1
  stage=$2
  shift 2
  CUDA_VISIBLE_DEVICES="$device" python -u -m "hybrid_tsad.tf_mixed.$stage" "$@"
}
run 0 schedule docs/experiments/lag_masked/range_restoration/innovation_read/time_adapt/inputs.json
pids=()
launch() { run "$@" & pids+=("$!"); }
for i in 0 1 2 3; do launch "$i" cache "$i"; done
for y in 2025 2026 2027; do
  launch 0 fit "$y"
  launch $((y-2025)) seal "$y"
done
launch 0 measure
launch 1 mechanisms
for pid in "${pids[@]}"; do wait "$pid"; done
run 0 release
```

- schedule 核对 V6 代码、权重清单和旧 Pool 的逐设备 u、排列、时间边界及哈希。生成原槽位、通道选择、方向、区间、幅度、同记录配对和共同掩码。
- cache 仅执行冻结前向。原预测及编辑后预测均在输入空间独立执行。fit 只在 FP64 数组上优化两个乘数。SELECT 只算阈值。
- seal 对齐 V6 公开轴，PSM、SMD 仅取 QUERY。其他两域只测迁移。重载、五视图、排序和跨批核验通过后写 sealed.json。measure 独立读取真实评价标签，mechanisms 在独立输出根编译 V6 的配对统计内核。release 只导出聚合文件、参数及哈希，实际分片分配和耗时随运行变化。
- 核验时请使用 Python 默认断言模式。复现实验的数值比较应使用分数和指标，计划摘要应重现。计时、并发任务归属、含时间戳的元数据文件摘要预期不同。
