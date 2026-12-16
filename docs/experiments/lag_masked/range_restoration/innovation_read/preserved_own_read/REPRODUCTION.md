# 重建与独立推理

[结论](README.md) · [报告](report.html) · [比较定义](METHOD.md) · [训练代码](../../../../../../src/hybrid_tsad/lag_masked/preserved_own_read/)

## 离线重建

使用仓库根目录或复现包解压根目录。Python 3.12、NumPy、pandas、PyTorch、pytest。保留 balanced_interaction 的 plan.json 及 conditional_denoising 的 main.csv。建议在副本中复算，避免覆盖交付表。

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export ATTR_DOC=docs/experiments/lag_masked/range_restoration/innovation_read
d=$ATTR_DOC/preserved_own_read
pr=hybrid_tsad.lag_masked.preserved_own_read
python -m pytest -q -p no:cacheprovider tests/test_{preserved_own_read,conditional_denoising,visibility_generic,time_visibility}.py
python -m "$pr.tables" "$d"
python -m "$pr.report" "$d"
```

读取 [训练](training.csv)、[同一标尺](lambdas.csv)、[摘要与函数](preservation.csv)、[模型级评分](metrics.csv)、[事件](events_seed.csv) 和 [受控统计](controls.csv) 等。全程不需要原始设备记录。完整权重、逐窗银行和原始数据保存在原授权研究环境。

## 加载实际权重

在授权存储根目录下按 [reload.csv](reload.csv) 任选一整行的 arm、path 与 checkpoint。G-M0 与 G-O0 使用同一摘要，信息条件必须显式传入。DN-All、DN-Read 还核对内嵌父摘要、种子、目标、训练步数和同伴模式。输入为原协议标准化的有限数值 [B,192,C]，C≥2，观察必须已经到达。输出路径应不存在。无编辑、无标签、无未来数据或干净参考输入。

```bash
read -r arm ck sha < <(python -c 'import csv,sys
r=next(z for z in csv.DictReader(open(sys.argv[1])) if z["arm"]=="DN-Read" and z["seed"]=="2025")
print(r["arm"],r["path"],r["checkpoint"])' "$d/reload.csv")
python -m "$pr.run" infer "$arm" "$ck" "$sha" windows.npy scores.npz cpu
```

可选 cuda。official 为唯一部署分数，own、joint 为同权纯残差归因。对每个条件和种子独立 CPU 重载，核对与完整 GPU 前向同三个控制窗的五组正式分。源阈值取 [normal.csv](normal.csv) 对应行，严格大于才报警。

## 原授权环境的完整复现

基点 4bbd220。沿用[原去噪依赖与数据权限](../conditional_denoising/REPRODUCTION.md)，需私有父模型、源 FIT 与 SELECT、编辑存档、目标预处理、四格背景缓存、历史公开及 QUERY 银行。训练快照为 [1f103a1](https://github.com/codexpker/Hybrid/commit/1f103a1b262a6152e41564cfea260d26c56efd90)。其 lag_masked 下 273 份 Python 文件按 POSIX 相对路径分量排序，对每份依次输入相对名、NUL、LF 源码，合并 SHA-256 为 `57f5e04d3dff02ec8cefa662ffbe6247fcaec6f1de394b579ab78fc32b600259`。在独立目录用 git archive 取该提交的 src 解到 snapshot，评价使用交付源码。先建立上述环境变量。

```bash
export TV_OUT=results/lag_masked_time_visibility_v1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
r=results/lag_masked_preserved_own_read_v1
test ! -e "$r" || exit 1
for s in 2025 2026 2027; do
  CUDA_VISIBLE_DEVICES=$((s-2025)) PYTHONPATH=snapshot/src python -m "$pr.training" "$s" prepare &
done
wait
for job in "0 2025 DN-All" "1 2025 DN-Read 2026 DN-Read" "2 2026 DN-All" "3 2027 DN-Read 2027 DN-All"; do
  (set -e
   set -- $job
   export CUDA_VISIBLE_DEVICES="$1"
   lane=$1
   shift
   while [ "$#" -gt 0 ]; do
     PYTHONPATH=snapshot/src python -m "$pr.training" "$1" "$2"
     shift 2
   done
   python -m "$pr.run" controlled "$lane"
   python -m "$pr.run" score "$lane") &
done
wait
python -m "$pr.manifest"
python -m "$pr.run" collect
python -m "$pr.run" evaluate 7
```

实际队列按依赖接续。初查全分数时逐位相等断言遇到浮点尾差，按既有绝对及相对容差 2×10⁻⁵ 比对完整开放预测。修正预检中诊断调用的接口后才启动优化。某受控分片先于最后一份权重就绪，等待该权重后按 complete.csv 跳过已完成任务，未重复训练。交付队列显式等待各自 done.json。真实评分只用时间并集，按分片动态领取。将 $r/meta、$r/mechanism、$r/release 的表格复制到结果目录副本后运行离线步骤。

## 结果身份与分母

- [父状态](parents.csv) 和 [权重](training.csv) 分开列出。源计划和辅助输入流均绑定摘要。每臂首步、每百步记梯度以及 TEP、HAI 分项误差。另见 [定权](probes.csv)、[参数](parameters.csv)、[初态](checks.csv)、[隐藏隔离](isolation.csv)。
- [银行索引](scores.csv) 每个新开放状态 72 份分片。G-M0 复用每种子 72 个历史主分片和 29 个 QUERY 记录，逐点比对重叠部分，不重复计入计算成本。原公共分片只有正式分和 own/joint 绝对残差，缺少的 MSE 与分数拆分留空。QUERY 和新分片保留七列。各模型先在同一设备内配对。SKAB 78 个连续片段中 37 个有窗，34 个可排名，来自 33 个文件。不跨文件或数据缺口构窗。
- 经验 TPR₅ 用标签计算，源正常工作点另列。每事件按同记录正常侧分布取百分秩。实际正类精确率之和除以同记录正点数，按同文件片段数和域文件数加权后，事件增量之和应复原域 AP 差。报告同时保留事件等权和时长加权。真实块和合成背景区间都与三次训练 SD 分列。
- 受控评价为真实权重迁移到既有生成过程。按相同背景保存四格、噪声、lag、编辑方向和原可见组，不对遮挡组重复计数。真实公开区间已经用于开发，QUERY 仅冻结读出。阈值、工作点与排序不得相互替代。

- 旧机制输入索引中的文件摘要包含各自种子的历史模型输出。按种子和分层核对文件，另对通道顺序、可见支持和接收端观测作跨四臂、三种子的逐值摘要比对，见 [背景身份](background_identity.csv)。不同种子不会产生三套独立故障。训练后半程的误差描述使用相同 1,100 至 2,000 步的十个记录点，未用于调权或选步。
