# 从配对分数到训练目标选择

[结论与比较表](README.md) · [离线图表](report.html) · [运行前协议](PROTOCOL.md) · [实现](../../../../../../src/hybrid_tsad/lag_masked/time_generic_attribution/)

## 读取结果

`main.csv` 的每一行是一个时间范围、表示、目标的三次训练结果。无后缀的数值为均值，`_std` 为样本标准差，`_min` 和 `_max` 为训练范围。`by_seed.csv` 保存各次结果。模型、片段与设备的绝对值都能追溯至 `metrics.csv`。完整字段以文件首行为准。离线图表不用联网，所有判读均可从 CSV 重建。

|材料|解释|
|---|---|
|[计划](planned.csv) · [实际资产](assets.csv) · [配置](config.json)|16 个续训状态和 8 个父权重。code 是各运行启动时的包摘要，path 从私有工作区根目录起算。首轮计划中四个未训练项的终点摘要为空。|
|[训练快照](launch.json) · [源码清单](launch_sources.csv) · [首步](checks.csv) · [训练曲线](training.csv) · [推理](inference.csv)|先验计划与源数据索引、初始梯度、可丢弃一步重放、正式训练各步日志抽点、权重与评分抽查。aux_loss 仅有 Generic，按源等权。|
|[评分索引](scores.csv) · [源标尺](normal.csv) · [片段](segments.csv) · [评价耗时](cpu_seconds.csv)|包含复用和新增推理的模型、分片、有效端点范围及摘要。旧文件中的空值表示原记录未存该诊断。正常标尺为 HAI 510 个窗口分数的第 486 个升序值，严格大于计告警。|
|[记录](metrics.csv) · [种子](by_seed.csv) · [绝对主表](main.csv) · [逐次差](effects.csv) · [配对](paired.csv) · [交互](interaction.csv)|每个原始记录同一时间轴内配对，先按记录、文件再按域平均。`tpr5` 是经验 ROC 上插值，`fpr` 和 `tpr` 是各自正常源阈值下的实际比例。排序和源阈值分开解释。|
|[SMD](devices.csv) · [SKAB](skab_files.csv) · [分布](device_summary.csv)|每个单元五类配对，AP 也给三次独立原差值。wins/losses 按正负号计，FPR 越低越好。top3 为三项最大正差的和除以全部正差之和，无正差时未定义。all_up/down 指三种子全正或全负。|
|[块结构](blocks.csv) · [AP 区间](ap_intervals.csv)|复用配对事件和 1536 点正常时间块指数重加权，2,000 次。事件或正常块不足两个的片段固定。全为固定片段不报区间。相同事件、时间块在四格、三次训练间共用权重。条件于设备和模型，不估计新域或新训练种子的外推误差。绝对值的 statistic 带 `level/` 前缀，其余五项为配对差。最终检查发现早期汇总里 FrFT 的绝对值和配对差重名，已分开命名，从原配对重抽结果重建全部 216 行，并用各次 AP 和差值逐行核对。|
|[同权路径](diagnostics.csv) · [逐机](read_devices.csv) · [读取分布](read_distribution.csv) · [误差与分项](levels.csv) · [风险](risk.csv)|`own` 为同权关闭读取，`joint` 保留读取，两者先平均预测再取绝对值。精确逐视图绝对项 `direct` 和余弦偏离仅在有两套同轴分项记录的 Time QUERY 展示。`negative` 按端点标签，`clean` 要求 192 个点全无异常，`event` 按端点阳性。风险按记录、种子等权。|
|[全部事件原值](events_seed.csv) · [配对](events.csv) · [分组](event_summary.csv) · [预定案例](cases.csv) · [按联合预测误差分组](prediction_events.csv)|零基半开区间。一个事件是同一记录评价范围内连续阳性点。AP 贡献是该事件各点所在分数阈值的 precision 之和除以该记录总正点数。宏贡献还按该文件片段数与域内文件数均分。`long` 为本记录事件长度不小于中位数。等事件、按时长、宏平均是三种不同计量。预测误差分组只在 Time QUERY 上按三次平均的事件联合 MSE 是否下降事后划分。|
|[合成银行](synthetic_banks.csv) · [分层](mechanism_strata.csv) · [汇总](mechanisms.csv) · [配对](mechanism_effects.csv) · [正常响应](response.csv)|独立合成模型与合成标尺。bank_seconds 和 positive_seconds 按模型记录，汇总时每个模型只计一次。`interaction4` 为 EL+LE−EE−LL 的平均分差，与表示×目标的差中之差 I 不同。|

### 五项配对与两种分解

- `Generic-Time` 与 `Generic-FrFT` 分别为各表示内 Generic−Base。`FrFT-Base` 与 `FrFT-Generic` 为各训练目标下 FrFT−Time。`interaction` 等于前两项的后者减前者，亦等于后两项的后者减前者。配对表比较独立训练端点，不能将差值作为模块贡献百分比。
- 正式 AP = 同权 own AP + (joint−own) + (逐视图绝对项−joint) + (正式−逐视图绝对项)。这是按一种固定顺序比较不同读出的排序差。第二项为读取增量，第三项由平均与取绝对值的次序造成，最后一项为加入余弦偏离后的差。不能换成独立 Own-G 的成绩。
- 令 R(E,N) 为事件 E 各点相对该记录所有正常端点 N 的平均百分秩，平局计半。分别将事件或正常分布从 Base 换为 Generic，平均两种替换次序的边际差，得到 event_side 与 normal_side。二者之和等于 ΔR。原始表中这两列在 Generic 行表示变化量，Base 行为零参照。仅按事件长度加权时回到该记录的 ROC-AUC 差，不能用 ΔR 替换 ΔAP。

## 直接离线复建

从完整仓库根目录运行。配对与验证仅需 Python 3.12、NumPy 和 pandas。生成网页另需 mistune 3 与 beautifulsoup4。离线包已带齐计算表和页面，不需要加载原数据或权重。`--history` 选项另需仓库的 Git 对象与对应历史结果。

```bash
export PYTHONPATH=src
m=hybrid_tsad.lag_masked.time_generic_attribution
python -B -m "$m.tables"
python -B -m "$m.verify" --history
python -B -m "$m.publish"
python -B -m pytest -q tests/test_time_generic_attribution.py
```

`verify` 从逐事件 precision 贡献复算 AP，从按长度加权的百分秩复算 ROC-AUC，并在原始合成精度下检查所有分层汇总。`--history` 还逐行比对之前的结构、FrFT 目标与 Time-S QUERY 结果，并按训练时文件名顺序重建源码摘要。实际训练入口来自 [8f73757](https://github.com/codexpker/Hybrid/commit/8f73757d392da20dd9eb997401c36ecebf366ab0)。该包摘要涵盖所有 Python 文件。当时计算目录尚未同步上一轮的两个展示文件与一个验证文件。`launch.json` 记录省去的 publish.py、使用的 verify.py 历史版本与 report_tables.py 的行差，三个均位于 reference_excess。只在内存重建，训练入口、网络、损失及数据模块与本轮提交逐字节一致。后续分析文件会改变整个包的摘要。

## 单独推理

只使用 [权重索引](inference.csv) 指定的路径与 SHA256。给定沿原协议标准化的有限 FP32 数组 `[N,192,C]`，输出 `official`、`own`、`joint` 和检查点摘要。每行只发布该窗末点。命令拒绝错误哈希及覆盖输出。推理入口仅导入网络、已有 MMA 组件、torch-frft 与完整评分，不访问私有训练计划或事件标签。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1
m=hybrid_tsad.lag_masked.time_generic_attribution
python -B -m "$m.score" infer \
  results/lag_masked_time_generic_attribution_v1/real/2025/BaseS/final.pt \
  009a9c3714c3585d520f258ae5ebb3e2f582713f68a73fc1acaf96f1e5280542 \
  standardized_windows.npy scores_local.npz --device cpu --batch 16
```

对每个真实权重用 PSM 公共首、中、末窗检查三列。对每个独立合成权重用 lag=4、σ=0.04 的首三个确认背景检查正式评分。原始权重、训练缓存与受限数据留在授权存储。

## 复现实验

在具备[原结构实验资产](../generic_structure/REPRODUCTION.md)、[历史目标重复](../correspondence/repeat/REPRODUCTION.md)、[Time 适配原始分项](../time_adapt/README.md)和合规预处理输入的全量检出目录中运行。已存在的私有结果保留。完整重演使用新环境和空的 `results/lag_masked_time_generic_attribution_v1`，不在存档上重跑。GPU 侧为四张 A40，Python 3.12.13、PyTorch 2.12.0、torch-frft 0.8.1、NumPy 2.4.6、pandas 2.3.3、SciPy 1.15.3、scikit-learn 1.7.2。真实与合成权重互相独立。以下以串接依赖为例，实际执行中各评分队列在对应权重写完后立即开始。

```bash
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
m=hybrid_tsad.lag_masked.time_generic_attribution
d=docs/experiments/lag_masked/range_restoration/innovation_read/time_generic_attribution
r=results/lag_masked_time_generic_attribution_v1
python -m "$m.train" plan
python -m "$m.banks" archive
for i in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$i python -u -m "$m.train" run real "$((2025+i))" &
done
CUDA_VISIBLE_DEVICES=3 python -u -m "$m.train" run syn 2025 &
wait
python -m "$m.train" seal
CUDA_VISIBLE_DEVICES=3 python -m "$m.score" synthetic
python -m "$m.mechanisms"
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python -u -m "$m.score" real "$i" &
done
wait
python -m "$m.real" --workers 5
python -m "$m.collect"
python -m "$m.receipts"
python -m "$m.tables" --input "$r/release" --output "$r/release"
```

- `train plan` 针对四个缺项比较已有父权重、选权、旧配对与计划，`train seal` 复核完整 16 项，包括有更新的 Adam 状态、权重、步数、计划和首次普通损失。原训练函数只放行显式指定新初态的 2025 BaseS。Base 与 Generic 保留相同第一阶段、第二阶段正常计划、优化器与随机流。训练的辅助判别采用第 t mod 5 组逐视图 softplus，部署仍是五组分数平均。
- 评分先单独封存各模型的权重与记录。输入相同的公共与 QUERY 使用边界并集，SWaT 可按六片并行。先对每个原始文件核验摘要，再用同轴旧结果；旧 FrFT-Base 2025 的 PSM QUERY 取原独立银行，Time-Generic 的 QUERY 用七列银行，主分与公共银行核对。只对缺失的指标调用原 VUS 入口。所有记录用独立实现复算 AP 与 ROC-AUC。SKAB 逐段构窗，保持 78 段中的 41 段过短、3 段单类、34 段可排名，先文件内再 33 文件等权。当前真实域已有开发暴露。
- 合成校准按 6 个 lag/噪声层分别生成。序列共 384 点，取后 192 点，8 通道随机置换，4 对驱动与响应。`scale`、`cal` 各层 2048 条，起始种子 56000000、57000000，每层偏移 100000。阈值取正常第 ceil(0.95(n+1)) 个值。弱变化在 65000000 起始的每层 1024 个背景上检测，正控复用其中前 96 条。时序三批起始种子 2026120500、2026122100、2026135000，各批六层共享 96 个索引。EE 与 LL 为合法传播，EL、LE 为相对错位，合法传播超阈率即该任务的 FPR。局部允许事后定位。正式系统对通道取均值，A2 按原规则取最大区间证据。先算层内指标再平均，类别等重，受控 AP 不与真实 AP 混排。1000 次配对背景重抽仅描述单训练种子下的背景波动。

## 从精读认识到本轮检验

沿用[已核实材料与可见证据范围](../relation_evidence/MATRIX.md)。这里列出使用这些认识后实际改变的对照或解释。

|已有认识|本轮如何检验|由此限定的结论|
|---|---|---|
|CARMA 区分关系输入与关系监督，CLOSURE 区分联合重构和独立证据|同结构同 Z 比对 Base 与 Generic，固定部署出口。独立统计项沿用 [Excess 的已有结论](../relation_evidence/reference_excess/README.md)。|本轮差值归于源辅助训练流程。高选边命中率和代理分离度不能代替系统检测增量。|
|RiAD 提醒人工异常覆盖有限|分别检验真实事件、弱变化、持续偏移和两方向时序错位。|高斯编辑对一般异常和错位的影响应分别报告，人工偏移不足以代表真实故障。仅沿用原矩阵可核实的材料。|
|PLDA 讨论高损失困难正常，NegCo 关注度量可靠性|检查正常端点与完整正常窗、事件侧与正常侧秩变化、经验 ROC 和固定源阈值。|正常 MSE、AP 与阈值误报可以不同向。没有据损失判定污染。NegCo 仅沿用已取得的证据。|
|TimeRadar 和 CATCH 的表示及信息分配思路，LEFT 的事件解释|分别测两种目标下的表示差以及差中之差。保留每台设备和预先指定的事件。|将效果限定在相应数据与表示配置，不能用宏平均代替覆盖范围。|
|MMA 提供通道内编码、重构和评分基础|保持原 patch 对比、同一共享嵌入和五组评分。沿用[独立 Own-G 训练记录](../generic_structure/README.md)，另做同权 own 与 joint 的函数比较。|分离结构贡献、训练目标差和同权旁路，不能将三者互相替代。|
|DACAD 使用源异常标签|本轮多源仅使用正常数据及原人工编辑，真实目标标签只在封存后参与评价。|不能据此声称已验证有监督跨域对齐或混合目标学习。|

### 沿用的研究边界

[Time 适配](../time_adapt/README.md) 中的 U 需要在同曝光 S 上另加目标项。本轮量化的是两套 S 的差。此前 SMD QUERY 的有符号发送贡献 +0.05308 中，正部舍弃约 +0.04857，主要来自一侧为负、另一侧为零的配对，两侧严格为负时净贡献约 −0.00007。零值涉及截断或发送不可见。源内四分位数未触底，重标后有效系数仍会改变。上述观察解释[独立附加评分的边界](../relation_evidence/reference_excess/README.md)。本轮未改变这一历史分支，也不据此评价神经联合读取是否有用。

## 实际耗时及复核

|本轮新增作业|工作量|累计记录时间|
|---|---:|---:|
|真实 Time-Base-S 训练|3 × 2,000 步|876.18 秒|
|合成 Time-SynBase 训练|1 × 2,000 步|217.09 秒|
|新增真实端点评分|216 个分片，3,769,122 个窗口|4,898.01 秒|
|新增源端正常风险与工作点|3 份|27.87 秒|
|合成正常、配平与弱变化及持续正控|同一合成端点|55.43 秒|
|真实评价与配对块重加权|67 个处理记录|377.93 秒|

记录时间分别来自 `assets.csv`、`scores.csv`、`normal.csv`、`synthetic_banks.csv`、`cpu_seconds.csv`。四张 A40 按空闲分片补位，CPU 评价与推理重叠。表中为进程内计时之和，不含装载、编译与汇总开销，不能直接相加作为墙钟。真实分片合计约 770 窗/进程秒。三种子共复用 731 个既有真实分片或分项文件，和本轮新分片一起形成 947 行索引。93 个可排名记录与范围组合乘四格三种子得到 1,116 行。已存的 669 行保留原四项成绩，补齐 279 行 Time-Base 和 168 行 FrFT SMD QUERY 的新同轴评价。

GPU 快路径与完整评分抽查的最大绝对差为 3.82×10⁻⁶ 以内。独立 CPU 抽查最大差为 2.94×10⁻⁶ 以内，均按原绝对与相对容差 2×10⁻⁵ 核对。对旧合成读出的均值分差沿用 FP32 比较，排名指标按双精度复算。首步权重和历史标尺均未根据这些差异重选。固定配置、模型与发行表之间的对应关系可通过 `verify --history` 复核。
