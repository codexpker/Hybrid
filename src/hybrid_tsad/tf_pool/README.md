# TF 内部的尺度分工、统一出口与弱变化验证

V6 以 f5850aef5a7085f41bd7c46c616f449edbf424ac 为父提交。所有命令在仓库根目录下执行。需要与 [V3](../tf_multiscale/README.md) 相同的源数据、公开数据、历史 TF 与原 V3 私有树，并需要 2026、2027 对应的 full/own 与 DN-Read 权重。Linux、CUDA、g++ 和既有 Python 依赖。ATTR_DOC 默认为 docs/experiments/lag_masked/range_restoration/innovation_read。保留旧根，复验使用全新的 results/tf_pool_1218_v6。资产索引及种子规则在 [plan.json](plan.json)。

## 仅推理

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m hybrid_tsad.tf_pool.inference 2026 B3 windows.npz scores.npy
```

输入 NPZ 的 x 为归档固定尺度 FP32 的 B × C × 192，valid 可选，同形状布尔数组。缺测未给掩码时用非有限值。输出每窗一个 logit。可选 B0、B1、B2、B2-end 或 B3。入口只执行选中版本的四次 scale。使用同种子的 TF、抽取后的自身子模块、A-MS、AR-MS、heads 与 frozen 及哈希登记。推理不依赖完整 DN-Read、AR16、目标标签、编辑信息或历史逐点分数。2025 使用 V3 原始权重。2026、2027 依赖各自的 registration、checks 及权重元数据。

## 复验整轮

下面给出与实际并行依赖一致的 bash 调度示例。所有子进程须正常退出。遇到失败应检查对应日志和封存标记，不能混合不同运行的部分结果。V3 仅被读取。新种子的 A-MS 进程内部自动接续 AR-MS。每个 public 进程按种子依次领取分片，四卡共享队列。不同 GPU 的分片数由调度决定。

```bash
set -eu
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run() {
  card=$1
  stage=$2
  shift 2
  CUDA_VISIBLE_DEVICES="$card" python -u -m "hybrid_tsad.tf_pool.$stage" "$@"
}
pids=()
launch() { run "$@" & pids+=("$!"); }
launch 0 backbone 2026
launch 1 backbone 2027
launch 0 train 2026 A-MS
launch 1 train 2027 A-MS
launch 2 train 2026 AR16
launch 3 train 2027 AR16
for y in 2025 2026 2027; do
  launch $(( (y-2025)%4 )) fit "$y"
  launch $(( (y-2024)%4 )) checks "$y"
  launch $(( (y-2023)%4 )) controlled "$y"
  launch $(( (y-2022)%4 )) inference "$y"
done
for i in 0 1 2 3; do launch "$i" public "$i"; done
launch 3 public seal
launch 0 measure
launch 1 mechanisms
for pid in "${pids[@]}"; do wait "$pid"; done
run 0 release
```

- backbone 初始化顺序与 conditional_response.train 相同，固定 TF 窗口与编辑流。train 复用 V3 的 Micro、losses、diagnostics 与 masks，分种子检查。fit 缓存三元组和弱项并逐组求解。checks 验证独立与共享路径，在 SELECT 上固定阈值。
- public seal 仅在每种子所有分片结束后核验。measure 等三个 verified 全部就绪后才读目标标签。controlled 保存原始受控缓存，mechanisms 使用 paired.cpp 核对并列和配对背景抽样。CPU 并行使用 Linux fork。
- release 生成汇总。只发布检查过的聚合表、代码、配置和摘要。运行 `python src/hybrid_tsad/tf_pool/audit.py` 可在没有私有资产的公开检出中重验事件、文件权重、代码、判据及封存关系。跨平台源文件按 LF 计算哈希。
- [中文报告与选择](../../../docs/experiments/tf_pool_1218/README.md)。
