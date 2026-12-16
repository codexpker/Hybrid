# 同伴信息与 Generic 的复现入口

[首页](README.md) · [研究报告](report.html) · [方法](METHOD.md) · [训练前协议](PROTOCOL.md) · [计划与权重摘要](plan.json) · [代码](../../../../../../src/hybrid_tsad/lag_masked/visibility_generic/)

## 数据和版本

基点 [30e1006](https://github.com/codexpker/Hybrid/commit/30e1006e37821527e61b5a986b3f45a014c84ad2)。[登记](https://github.com/codexpker/Hybrid/commit/706bc343c22122871bc974384c53b00a0c19e1a5) 在训练前固定四格。训练使用 [d903a68](https://github.com/codexpker/Hybrid/commit/d903a68eb2729c60e1f6a67f9c936aada40bad39) 的 src。lag_masked 下 257 个 Python 文件按相对 POSIX 路径分量排序，串接相对路径、NUL 和 LF 正文，SHA-256 为 `a28802ba14be081e06ecc53b7ecd41764f06f6e7a3da97df296291c04be43779`。复现训练快照可使用 `git archive d903a68 src`。分析代码与公开表使用本目录最新版本。

按[原数据协议](../time_generic_attribution/PROTOCOL.md)与[信息协议](../time_visibility/PROTOCOL.md)运行。原始与预处理数据、输入和标签缓存、源权重、代理银行、逐窗预测及模型仅在授权实验目录内保存。提交内容为代码、配置、校验摘要、合成分解与统计结果。历史 [Time-Base-S 父权重](../balanced_interaction/plan.json) 以及 M-N 与 O-N 的同源关系均由 `training.identity` 验证。真实源和合成父权重不通用。

## 离线复查

从仓库或解压根目录启动。保留同级的 `balanced_interaction/plan.json` 与 `time_visibility` 中的历史指标、受控结果、区间。无需训练、联网或读取私有数据。可先在副本中重建输出。

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
g=hybrid_tsad.lag_masked.visibility_generic
export ATTR_DOC=docs/experiments/lag_masked/range_restoration/innovation_read
d=$ATTR_DOC/visibility_generic
python -m pytest -q -p no:cacheprovider tests/test_visibility_generic.py tests/test_time_visibility.py
python -m "$g.tables" "$d"
python -m "$g.report" "$d"
```

`tables` 按实际底表验证 N 的旧值、四格对齐、AP 区间点估计、逐事件对宏 AP 与交互的加和。可在路径后附加 `controls` 或 `real` 分开复算。

## 独立推理

从 [training.csv](training.csv) 选择已授权的一行，按同一行取权重路径、摘要和信息模式。以下示例使用真实源 O-G。输入为原缩放后的有限浮点数组 [B,192,C]，C≥2，所有点已到达。输出文件应不存在。

```bash
read -r ck sha arm < <(python -c 'import csv,sys
r=next(v for v in csv.DictReader(open(sys.argv[1])) if v["kind"]=="real" and v["arm"]=="O-G")
print(r["path"],r["checkpoint"],r["arm"])' "$d/training.csv")
python -m "$g.run" infer "$ck" "$sha" windows.npy scores.npz "$arm" cpu
```

可换用 cuda。加载器核对摘要、训练终点、模型类型、目标、条件和信息路径。`official` 为原五组正式系统分，`own` 和 `joint` 为同权纯残差旁路与完整路径。`manifest` 从磁盘独立加载全部八份检查点，用 CPU 回放正常三窗，与实际信息路径的完整 GPU 前向比较。

## 仅供有训练资产的环境重建

Linux、Python 3.12、PyTorch FP32、四张 A40。准备原运行根目录的副本，已有 `results/` 中保留原始数据、代理、父状态、两种 N 和分片依赖。沿用[历史输入准备](../time_visibility/REPRODUCTION.md)。以下命令只用于重建本轮，不覆盖已有目录。`snapshot/src` 指向上述训练快照。四个任务可分别固定到不同卡，列表按依赖给出。

```bash
export TV_OUT=results/lag_masked_time_visibility_v1
r=results/lag_masked_visibility_generic_v1
test ! -e "$r" || exit 1
for job in 'real 2025' 'real 2026' 'real 2027' 'syn 2025'; do
  for arm in O-G M-G; do
    PYTHONPATH=snapshot/src python -m "$g.training" $job "$arm"
  done
done
for i in 0 1 2 3; do
  for arm in O-G M-G; do
    python -m "$g.run" controlled "$i" "$arm"
  done
done
python -m "$g.manifest"
python -m "$g.controls"
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python -m "$g.run" score "$i" & done
wait
python -m "$g.run" evaluate 6
```

新权重、定标与曲线位于 `$r/train/{real,syn}/种子/条件/`。`$r/controls` 为受控银行，`$r/public` 为分片及正常阈值缓存，`$r/posthoc` 为 CPU 重抽样。将 `meta`、`mechanism`、`release` 三目录内的 CSV 及 csv.gz 复制到独立结果副本，再运行离线命令。训练终点固定，定标探测不保存为训练模型。

## 表的统计单位

- [端点](training.csv) 给出父状态、配对 N、计划、代理文件、完整 2,000 步原窗和编辑窗输入流、权重与配置的 SHA-256。`normal_seconds` 是对应 N 的历史计时。`a1/a2` 对应 TEP/HAI，独立合成只有第一项。`median_sample_ratio` 为[首步和每百步](curves.csv)裁剪前已加权辅助梯度范数除以正常梯度范数的中位数，`clip_rate` 计全部步。另见[定标探测](probes.csv)、[训练接线](checks.csv)、[隔离核验](isolation.csv)。
- [受控银行](controlled_banks.csv) 按六种 lag 和噪声组合保存。每个信息模式都核对原支持、通道顺序与观测。箭头后的字母仅改变推理输入。`quartets.csv.gz` 的背景 id 在批号及分层内标识同一记录。三批时序每层各 96 背景，原正负弱变化每层 1,024，强正控每层 96。对同一背景的方向、视图与重复模型共用抽样索引，1,000 次有放回重抽，不等同于训练波动。
- [真实计分](scores.csv) 每种真实源权重对应 72 个分片，公共与 QUERY 窗口取并集。`source` 区分复用与新增。[原片段](segments.csv) 保留 SKAB 排除说明。先在片段内计算，再对同一文件的片段等权，最后文件或设备等权，逐种子配对。AP 在原时间块内配对重抽 2,000 次，稀疏片段固定，全部固定的面板不报区间。[事件](events.csv) 的正常百分秩、分侧差值和 AP 贡献分开，事件等权方向不等于宏 AP 方向。
- [风险分母](risk_counts.csv) 保留净正常窗不足的文件。`common_risk` 仅比较三种风险组都非空的相同片段，`metrics` 保持完整检测范围。SKAB 排名使用 33 文件，净正常风险使用 32 文件。PSM 与 SMD 的 QUERY 和 public 重叠，均为冻结评分。
