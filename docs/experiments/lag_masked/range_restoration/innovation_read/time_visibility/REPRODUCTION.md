# 复现入口

[结果首页](README.md) · [研究报告](report.html) · [信息定义](METHOD.md) · [登记](PROTOCOL.md) · [代码](../../../../../../src/hybrid_tsad/lag_masked/time_visibility/)

## 身份与输入

从 [f1e415b](https://github.com/codexpker/Hybrid/commit/f1e415b6a9bbc66c73a4a8b933175751b381a24f) 开始。[冻结前登记](https://github.com/codexpker/Hybrid/commit/ffb399a52fddedd4ecf69cf24c6e0e1d7ed3b81d) 先固定历史银行、信息定义与是否继续的条件。[触发记录及训练快照](https://github.com/codexpker/Hybrid/commit/04f9578e476b8b3ebd79bb92522082782078192c) 包含四条轨迹启动时的实现。该快照的 lag_masked 下 247 个 Python 文件按 POSIX 路径分量排序，逐一串接相对名、NUL 和 LF 正文，SHA-256 为 `0dd45fc8ff694c431fcfacc13e20b79758bf4ca4e14e769e0b0fb06ddcec037e`。四个最终检查点均携带该摘要。后续提交增加了复算、评分、统计与报告模块。

[审阅附件摘要](inputs.csv) 和 [逐种子分解](source_factorial_by_seed.csv) 对应上轮 [源分数](../balanced_interaction/source_scores.csv)。附件中的 `decompose_source_quartets.py --archive Hybrid-Balanced-Interaction-20261216.zip` 复算 15,120 行，42 个逐种子与 18 个分组条目，最大恒等式误差约 3.33×10⁻¹⁶。另保存 [旧聚合值](controlled_mean_effects.csv)。本轮 [逐背景账本](ledger.csv.gz) 使用私有脉冲银行补全 g/h、分布与新干预，未由聚合均值反推方向 AUC。

真实运行环境沿用 [上轮配置](../balanced_interaction/REPRODUCTION.md)，Linux、四张 NVIDIA A40、Python 3.12、PyTorch、FP32。原时间轴、目标正常统计缩放、分段限制、缺失处理、公开与隔离 QUERY 均沿用 [既定协议](../time_generic_attribution/PROTOCOL.md)。原选择和评估有开发暴露。未以目标标签决定训练或阈值。发布内容限代码、汇总、事件与合成追踪，授权运行根目录中的数据和权重保持私有。权重索引 [training.csv](training.csv) 给出原 Normal 与新权重各自路径、摘要、初态、计划、耗时及优化器状态项数。

## 仅复核已发布结果

仓库根目录，建议 LF 换行。在副本中重建聚合表时保留同级 balanced_interaction 目录，以便校对历史 Normal。无需私有数据或训练。

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ATTR_DOC=docs/experiments/lag_masked/range_restoration/innovation_read
v=hybrid_tsad.lag_masked.time_visibility
d=$ATTR_DOC/time_visibility
python -m pytest -q -p no:cacheprovider tests/test_time_visibility.py
python -m "$v.ledger" . "$d" summary
python -m "$v.tables" "$d"
python -m "$v.verify" "$d"
python -m "$v.report" "$d"
```

`verify` 验证原 Normal 279 行同轴数值、各条件的样本和权重摘要、四格恒等式、局部绝对与余弦分解、逐时间块 AP 差及独立推理记录。`summary` 仅读取已导出的受控表。

## 使用授权权重独立推理

输入为沿用原预处理的有限浮点数组 [B,192,C]，C≥2，窗内真实观测均已到达。下例使用新真实源首个端点，输出路径须不存在。`open` 在原 Normal 上为 Frozen，在新权重上为 Candidate。`masked` 分别对应 Normal、Reverse。在 CPU 增加部署便携性时，把批量遮挡路径原有七列归约提取为共享函数。与原入口在 8、25、31、38 通道逐值核对，计算相同。

```bash
read -r ck digest < <(python -c 'import csv,sys;r=next(csv.DictReader(open(sys.argv[1])));print(r["path"],r["checkpoint"])' "$d/training.csv")
python -m "$v.score" infer "$ck" "$digest" windows.npy scores.npz open cpu
```

正式读 `official`。`own`、`joint` 是同权纯残差归因，将五个末点预测先平均再与观测作差取绝对值，最后平均变量。`own` 含严格过去项和 MMA 全窗合法自身信息，不能称为独立训练的 Own-G。原正式逐视图绝对项的 AP 与 joint AP 的差对应归约次序；再加余弦得到正式 AP。此顺序的差值不具有可交换的因果分解含义。

## 从私有资产重建

仅在有上轮结果、封存数据与授权的工作副本内执行。以下重建命令供复现，公布的四条训练已完成。切勿覆盖历史目录。`TV_OUT` 默认 `results/lag_masked_time_visibility_v1`。上轮目录固定为 `results/lag_masked_balanced_interaction_v1`。GPU 任务可逐卡分配并行，下面按依赖列出。

```bash
export TV_OUT=results/lag_masked_time_visibility_v1
python -m "$v.archive"
for job in 'real 2025' 'real 2026' 'real 2027' 'syn 2025'; do
  python -m "$v.freeze" $job
done
python -m "$v.gate" "$TV_OUT"
```

在训练前先按 [登记](PROTOCOL.md) 与 [冻结证据](GATE.md) 核对三项条件。完全复刻训练程序摘要时取上述训练快照。后续分析及推理用交付版本。

```bash
for job in 'real 2025' 'real 2026' 'real 2027' 'syn 2025'; do
  python -m "$v.train" $job
  python -m "$v.freeze" $job --trained
done
python -m "$v.manifest"
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python -m "$v.score" "$i" & done
wait
python -m "$v.evaluate" --workers 6
cp "$TV_OUT"/{checks,frozen,gate}.csv "$d/"
cp "$TV_OUT"/release/*.csv "$d/"
python -m "$v.ledger" "$TV_OUT" "$d"
python -m "$v.tables" "$d"
python -m "$v.verify" "$d" "$TV_OUT"
python -m "$v.report" "$d"
```

计划与 [父权重](../balanced_interaction/plan.json) 逐一验证。原 Normal 只补抽取逐视图解释字段及平台记录，原脉冲和弱变化等指标保留旧分。`archive` 只抽取，不训练。合成训练与真实源训练分开。`manifest` 在已有权重上验证空优化器起步后的状态步数，并在两种信息下从磁盘重载每份权重，对照三个正常窗口完整前向。评分程序执行时按分片独占写入，原 Normal 公共银行整份复用，每个新条件各有 72 份分片。按到达时间取 public 与 QUERY 的并集，同窗只推理一次。`evaluate` 可与评分并行等待，也可对存量 CPU 缓存使用 `--collect`。

## 数据字典与统计单位

- [训练轨迹](curves.csv) 首步及每百步记录。`grad` 为原裁剪前范数。`source0/1` 为两源，`normal` 为单独合成流。新旧 [冻结](frozen.csv) 和 [匹配训练](trained.csv) 各 24 个分层文件的银行和摘要，`error` 只在有旧分可比的原权重计算。对应 [旧](checks.csv) 与 [新](trained_checks.csv) 参数梯度和隐藏隔离测试。
- [四格](factorial.csv)、[逐层](pulse.csv)、[分布](distribution.csv) 与 [逐背景](ledger.csv.gz) 保留批号、方向及读出层级。账本 72,576 行含重复种子、对照和局部／系统读出，不能作为独立记录数量。时间条件三批，每批 96 背景，层内比较后等权。四个 `*_views.csv.gz` 文件按训练来源和种子区分，每个原时滞背景的每个视图保存原支持、实际支持、真实接收值、预测、有符号误差、绝对项、余弦项和系统分量。真实驱动与接收角色仅在此生成诊断可见。
- [视图](views.csv) 中 0–4 为单视图，5 为先平均分数后的正式读出，6、7 为后者按原末点可见的视图数 0–2、3–5 分组。[分解](decomposition.csv) 按原条件划组，unavailable 为候选片段全缺，partial 为同期末点缺但片内其他点可见，visible 为末点可见；[汇总](components.csv) 按组内视图数加权。
- [正常预测](response.csv) 在每个滞后与噪声层计算斜率与 RMSE，再等权。`aligned` 含全部可对齐位置，`endpoint` 仅末点，`prior` 为原遮挡状态。[可见统计](visibility.csv) 也以原支持分层，开放后对齐末片 16 个点均可用。弱变化每层 1,024 背景、正负各 0.35 倍创新标准差、8 点。持续正控每层前 96 条、正负各 1 倍、32 点。两批合法平台各 96 条。受控 AP 两类权重各半。区间在同批按背景共抽，保留四格及正负配对，1,000 次。合成种子只有一次。
- [逐段指标](metrics.csv) 经片段→文件／设备→训练种子聚合。SMD 全 28 台，SKAB 的 78 段中 37 可评分、34 段来自 33 文件可排名，保留 [排除表](segments.csv)。[告警](normal.csv) 使用 510 个独立 HAI 正常末点的第 486 小分数，严格大于。经验 TPR@5% 取有标签 ROC 插值。`clean` 要求 192 点均正常，`negative` 只要求末点阴性。事件秩为相对同段阴性点的百分秩，平分并列，按三次训练平均。时间块区间按事件和每 1,536 点阴性块赋同一指数随机权，2,000 次。少于两个事件或两个正常块的段固定，全部固定则不报区间。工作点、设备和事件并非额外种子。

## 数值与速度检查

FP32 末片快路径在每个分片首批、末批及每 512 批取前 6 个窗口与未裁短前向比较七列，沿用原绝对和相对容差各 2×10⁻⁵。最大的七列绝对差出现在 Candidate 第三次训练、machine-3-11。单独重放分片首尾，末批起点 28643 的最大差 0.0009765625 属于 joint 平方误差，正式分数差 9.54×10⁻⁷，七列最大差占对应容差的约 4.0%，重放快路径与封存值一致。独立入口的 [CPU 核验](cpu_replay.csv) 使用另一组合成窗口。

新增真实轴评分共 11,307,366 窗，分片累计约 2.96 卡时。四份训练累计 1,174.52 卡秒。两者均为进程计时求和，四卡并行，未计受控前向、输入准备和后处理。另见 [分片](scores.csv)、[逐训练](cost.csv)、[逐任务](cost_task.csv)、[CPU](cpu_seconds.csv)。原 Normal 直接复用历史计时。开放模式复用同伴表，反向模式逐视图计算，同一硬件上的绝对速度也受并发和任务顺序影响。

[分母](risk_counts.csv) 逐条件记录风险统计有效文件、片段和点数。SKAB 的 sk_57、sk_60 无完整正常窗，正常窗口风险保留 32 文件，事件与排名保留 33 文件。PSM 与 SMD 共 29 个 QUERY 范围均与公共范围交叠。评分索引的 source 按本轮来源填列，216 个原 Normal 分片为 archived，648 个新评分分片为 new。原通用加载器的 new 表示七列格式，现只校正来源标签。数值、路径和摘要不动。
