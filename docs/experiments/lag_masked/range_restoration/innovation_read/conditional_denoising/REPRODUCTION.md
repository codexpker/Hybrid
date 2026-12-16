# 复现与核验

[报告](report.html) · [数学定义](METHOD.md) · [登记](PROTOCOL.md) · [父状态及代理摘要](plan.json) · [新权重与旧对照路径](training.csv) · [代码](../../../../../../src/hybrid_tsad/lag_masked/conditional_denoising/)

## 离线重建

在仓库根目录或复现包解压根目录，保留同级 visibility_generic 已发布的受控与真实底表和 balanced_interaction 计划。使用 Python、NumPy、pandas、PyTorch、pytest。重建会写出派生表，建议在副本中执行。

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
export ATTR_DOC=docs/experiments/lag_masked/range_restoration/innovation_read
d=$ATTR_DOC/conditional_denoising
dn=hybrid_tsad.lag_masked.conditional_denoising
python -m pytest -q -p no:cacheprovider tests/test_conditional_denoising.py tests/test_visibility_generic.py tests/test_time_visibility.py
python -m "$dn.tables" "$d"
python -m "$dn.report" "$d"
```

`tables` 比对父状态、训练流、初始梯度定权、旧 N/G 权重与银行、背景四格、区间和逐事件 AP 加和。`controls` 或 `real` 作为路径后的可选参数仅复算指定部分。报告为离线 HTML。

## 授权权重推理

在原授权工作根目录，取同一行的路径及摘要。输入 windows.npy 为原标准化且全部到达的有限数值数组 [B,192,C]，C≥2。输出路径须不存在。选择 CPU 或 CUDA。

```bash
read -r ck sha < <(python -c 'import csv,sys
r=next(z for z in csv.DictReader(open(sys.argv[1])) if z["kind"]=="real")
print(r["path"],r["checkpoint"])' "$d/training.csv")
python -m "$dn.run" infer "$ck" "$sha" windows.npy scores.npz cpu
```

输出 official 为正式分，own 和 joint 为同权纯残差归因。CPU 重载在每份检查点的同三窗对照 GPU 完整开放预测。授权之外不分发权重、原始数据或私有逐窗分数。

## 从源资产重建

原数据依赖与角色见[既有复现说明](../visibility_generic/REPRODUCTION.md)。使用 Linux、四张 A40、原 FP32 和正常源 FIT/SELECT，目标使用原标准化权限。训练快照 [fa95fbb](https://github.com/codexpker/Hybrid/commit/fa95fbbf42b9df49e87c901b930714e23adfbd4b) 下 lag_masked 的 265 个 Python 文件，按 POSIX 相对路径分量排序，逐一串接相对名、NUL、LF 正文的 SHA-256 为 `871a099c097df9b109b9c12c72923030e15b6b6e74ef6543e1b2208e63816fbe`。取 `git archive fa95fbb src` 解到 snapshot。评价与统计使用交付版本。在独立副本中保留原训练父权重、原代理与 SELECT 记录、O-N、O-G 运行目录、原受控银行、公共输入与标签缓存。使用新的空输出目录。

```bash
export TV_OUT=results/lag_masked_time_visibility_v1
r=results/lag_masked_conditional_denoising_v1
test ! -e "$r" || exit 1
for job in '0 real 2025' '1 real 2026' '2 real 2027' '3 syn 2025'; do
  set -- $job
  (export CUDA_VISIBLE_DEVICES="$1"
   PYTHONPATH=snapshot/src python -m "$dn.training" "$2" "$3" &&
   python -m "$dn.run" controlled "$1" &&
   python -m "$dn.run" score "$1") &
done
wait
python -m "$dn.manifest"
python -m "$dn.run" evaluate 6
```

实际按依赖并发。四条训练只运行一次。`controlled` 各自处理新权重的开放条件及三模型共同留出批，`score` 四进程动态领取真实计分分片，`evaluate` 在相应模型齐备后计算 CPU 指标。将 `$r/meta`、`$r/mechanism`、`$r/release` 的 CSV 和 csv.gz 复制至独立的结果目录副本，执行离线命令。

## 记录说明

- `training.csv` 记录父状态、配对 N 和 G、全程编辑数据流、配置、训练代码、权重路径与摘要。`probes.csv` 是不更新的定标，`curves.csv` 记录首步和每百步梯度、源内辅助误差与份额，0 为 TEP 或合成，1 为 HAI。`checks.csv` 涵盖原窗和编辑窗的末片预测、梯度、隐藏隔离、目标替换与误接旧遮挡的对比。首次预检在校验数组时误把通道索引用于时间轴，在任何优化步之前更正，原编辑算法和训练数据未动。
- `held.csv` 保留源、种子、遮挡和配对批。每个源共 256 对、512 窗，三模型同一行号使用相同输入。按位置数汇总每类接收端误差，按种子平均。`held_effects.csv` 的差值逐种子计算。预测幅值为 RMS，不能单独证明保留了关系利用。
- `controlled_banks.csv` 按原 6 个 lag 与噪声层记录，含 48 份旧银行及 24 份新增。`quartets.csv.gz` 背景标识与批号、层共同使用。四个单元的原分为 float32，交互按 float64 计算。时间配平每层三批各 96 个背景。弱变化每层 1,024 个背景，强正控前 96 个，合法平台两批。1,000 次配对背景重抽，训练重复另列。
- `scores.csv` 是 432 份历史和 216 份新增的分片索引。公共／QUERY 取时间并集。原目标预处理、窗口和分段不变。SKAB 78 段中 37 段可评分、34 段来自 33 文件可排名。净正常窗另有两个片段不满足 192 点条件，风险按相同片段报告。历史训练状态不参加当前父状态配对。时间块区间使用原 2,000 次事件与 1,536 点阴性块指数重加权，事件或正常块不足两个的片段固定，全部固定不填区间。训练、评分秒数是进程求和，历史成本按存档值，不作理想并发估算。