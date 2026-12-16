# 复现、统计单位与结果索引

[主报告](README.md) · [可离线阅读的页面](report.html) · [事前协议](PROTOCOL.md) · [实现目录](../../../../../../../src/hybrid_tsad/lag_masked/reference_excess/) · [测试](../../../../../../../tests/test_reference_excess.py)

## 三种使用方式

**只读数字。** 从仓库根目录运行。报告内嵌图表数据，打开无需联网。核对汇总表只用 Python、NumPy 和 pandas，生成 HTML 另用 mistune 3 和 BeautifulSoup 4。全文和主表以 UTF-8、LF 归档。Windows PowerShell 可用 `$env:PYTHONPATH="src"`。独立审阅包也保留下面的相对路径。

```bash
export PYTHONPATH=src
M=hybrid_tsad.lag_masked.reference_excess
R=docs/experiments/lag_masked/range_restoration/innovation_read/relation_evidence/reference_excess
python -m "$M" check
python -m "$M" report
```

`check` 从逐任务表独立重算训练重复、配对差和分母，核对输入与定标哈希、全轴 AP 记账、符号分区和文中数表。它核验公开摘要和索引。原始 NPY、私有权重、原始逐窗数据与分数在授权的研究存储中验证，不随 Git 分发。`report` 依此再生成 HTML。修改配置不会产生额外模型。

**独立推理。** 使用完整工程、受信任的原始 Time-G + Generic-S 权重及与其 SHA-256 对应的配置。模型加载入口按工程中的 `Joint("C")` 读取 Time-G，不能改为论文历史 C、FrFT-G 或同权 own。传入原标准化的 float32 [B, 192, C] NPY。每行是单个记录内完整窗口。输出文件必须尚不存在。

```bash
W=results/lag_masked_generic_structure_v1/real/Time/2025/GenericS/final.pt
python -m "$M" infer "$R/config/2025.json" "$W" input.npy output.npz
python -m pytest -q tests/test_reference_excess.py tests/test_conditional_validity.py
```

输出的 `Time` 是完整联合重构分，`R` 是除 q 后、乘 κ 前的等权统计量，`Excess` 是唯一新候选总分，`above` 是严格大于本种子 HAI 阈值的布尔数组。输入只需观测，不能传标签、事件、受编辑通道、真实发送端或真值滞后。`score.feature(x, trace)` 可检查边、共同可见均值、局部尺度、支持、两种绝对偏离和正部。保留父模型的末点发布时间。

**完整复建。** 基点 [ead39f0](https://github.com/codexpker/Hybrid/commit/ead39f0f419e2466fbcd9a3d45e3f4c992fe4d9b)，[事前提交](https://github.com/codexpker/Hybrid/commit/dff20522d695ed6d58e740be9f813c43e74cc444)，[冻结计算与主数表](https://github.com/codexpker/Hybrid/commit/1cf0a507aeb3c8d9a4552b32ecf21777f5c20d72)。需要完整研究树和原[三种子仓库布局](../REPRODUCTION.md)、[原匹配与局部输出](../conditional_validity/REPRODUCTION.md)。在 Linux 上使用 Python 3.12.13、PyTorch 2.12.0、torch-frft 0.8.1、NumPy 2.4.6、pandas 2.3.3、SciPy 1.15.3、scikit-learn 1.7.2。原数据预处理、统计权限与测评环境不变。不要用 `python -O` 关闭断言。

- 原记录及其身份、正常源、评价标签和计划沿用 `results/native_fraction_v1/inputs`、`results/lag_masked_v1/plans` 等原路径。SKAB 仍用既有文件校验、独立的正常缩放与连续段边界。受限数据按原许可准备。
- 旧模型、真实评分、原序 FIT 特征和受控银行沿用 `results/lag_masked_generic_structure_v1`、`results/lag_masked_relation_evidence_v1`。需要其中 `mechanism/controlled{seed}_{stratum}.npz` 和 `mechanism/syn{seed}.csv`。不使用缺少 Uniform 的早期版本。
- 原 `results/lag_masked_conditional_validity_v1` 需要 `plans/`、`layers/` 的全套索引和旧末点分解。以仓库父目录的 `conditional_validity/tables/` 为哈希与数值依据。主匹配和敏感性宽度都不重新选邻居。
- 本次授权研究存储目录为 `results/lag_masked_reference_excess_v1`。复建时另设空目录。下例使用 4 张 GPU，仅在提取和确认批前向时调用。每批后台进程逐个检查退出码。大型服务器可以用相同编号并行执行 CPU 分片。

```bash
set -eu
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export REX_OUT=results/lag_masked_reference_excess_repro
test ! -e "$REX_OUT"
M=hybrid_tsad.lag_masked.reference_excess
python -m "$M.inputs"
workers() {
    for pid in "$@"; do wait "$pid"; done
}
pids=()
for i in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$i python -m "$M.extract" fit "$((2025+i))" &
    pids+=("$!")
done
workers "${pids[@]}"
python -m "$M.extract" lock
pids=()
for i in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$i python -m "$M.extract" test "$i" 3 &
    pids+=("$!")
done
CUDA_VISIBLE_DEVICES=3 python -m "$M.extract" synth 0 1 &
pids+=("$!")
workers "${pids[@]}"
pids=()
for i in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$i python -m "$M.banks" syn "$((2025+i))" &
    pids+=("$!")
done
python -m "$M.banks" real 0 1
workers "${pids[@]}"
python -m "$M.banks" seal
for i in {0..8}; do python -m "$M.real" "$i" 9; done
for i in {0..5}; do python -m "$M.synth" "$i" 6; done
for i in {0..7}; do
    python -m "$M.matched" "$i" 8
    python -m "$M.distributions" "$i" 8
done
python -m "$M.aggregate"
python -m "$M.explain" "$REX_OUT"
python -m "$M.secant"
CUDA_VISIBLE_DEVICES=0 python -m "$M.zero_origin"
python -m "$M" check --root "$REX_OUT"
```

## 数据与归约

- 时间点沿用原始样本索引，区间左闭右开。每个末点 t 只用 [t−191, t]。PSM 公共 [611, 87744)，QUERY [23115, 87744)。SWaT 公共 [495611, 944856)，其数值数组起点为 495000，标签使用绝对时钟。SMD 按设备使用 [real_scores.csv](tables/real_scores.csv) 的 start/stop。部分 QUERY 尾部在公共轴之后，不能统一切成公共轴子集。新统计按原并集分片一次提取。SKAB 文件独立，41 段短于 192，3 段可打分但单类。公共 4 域只有 34 个 SKAB 连续段进入排名。
- 未更新源模型。每种子依原源计划取 32,000 次 FIT 曝光，前 512 窗使用同一组曝光估计尺度比。独立 510 窗只定阈值。Uniform 对照保留旧银行，另以相同计划复核标尺。组合用 float64，局部统计保留 float32，IQR 输入精度转换误差小于 10⁻⁶。局部量无关训练种子，真实统计中的 seed=0 表示三种子共用，未产生第四个模型。独立合成校准为 6×2,048 个正常背景，局部和系统阈值分开。
- 确认时序起始种子 2066121600，附加元数据编号 2066122600 不参与四格随机抽样。四格及通道排列由背景种子决定，生成 384 点后取末 192 点。额外 clean 流 2066123600 参与去重，不代替独立校准。弱变化每层 1,024 个独立背景，种子 83000000 + 100000k + i，其中 k 为 (4, .04)、(4, .4)、(8, .04)、(8, .4)、(16, .04)、(16, .4) 的零基序号。与旧批及正常校准核对驱动、输入和随机索引。六层以及旧批次先各自计算再等权。合成 AP 保持正负类总权重相等。
- 四格合并 AUC 比较两个异常格与两个正常格的边际分布。同背景胜率则按各自两格均值的差评价。弱变化合并胜率同理取正负方向的均值，与逐方向胜率不同。合成局部只看已知接收端，系统严格未知位置。可见层统计生成驱动的对应末点在五组中可见次数，不暗示选中正确边。
- 完整轴用项目原 `fusion_evaluate.assess` 和 `external_common_axis.subset_metrics`。每次在设备内配对，SMD 全 28 台等权；SKAB 各可评段按文件内均值、文件间等权。对 2025、2026、2027 报均值、样本标准差和最小最大值。完整轴 TPR@5% 为同一经验 ROC 的线性插值，非独立阈值。FPR、TPR 则来自源正常阈值。异常事件百分秩以同轴所有点标签为阴性的时点作参照，不同于只取足迹全正常的 clean 组。
- 匹配沿用原始单通道边际动态六项及不重叠最近邻。先按每个有支持事件等权，再宏平均有支持设备。完整 AP 的内外贡献用全轴精确率在每个阳性点的和，除该设备**全部**阳性点数。重叠点未视为两个独立实验，未配事件保留原 n 和 paired=0。
- 区间是 2,000 次配对重抽样的 2.5% 和 97.5% 分位数。时滞背景编号跨层、四格、方向、视图、方法与训练重复共抽，弱变化按层独立。真实 AP 使用同一次抽样的事件与阴性时间块指数权重，按 1,536 点划块，并列计入全部同分项。匹配分差和胜率按事件与复用对照时间块的乘积加权。少于两个事件或两个块的设备固定在设备宏平均中，全部固定时区间留空。AP 的 SMD 公共/QUERY 各有 1/3 台固定。区间针对既有设备集合，不等价于训练随机性区间，也未作多重比较筛选。

## 核验与开销

四张 A40 上分配提取及合成任务，真实 T 完全复用。128 个真实并集分片共 1,256,374 个端点，连同 6 个 FIT、1 个 HAI 与 42 个合成分片，177 份局部回执累计 527.8 进程秒，其中真实并集 450.9 秒。合成读出与归档累计 134.1 进程秒。仅原匹配点补取的支持与截断标志累计约 12.2 进程秒。计时包含分片 I/O，部分含上游读取，彼此并行，不作墙钟或部署吞吐。提取进程所报最高 PyTorch 分配 1,833.2 MiB。私有分析存储约 20 GiB。训练步数为零。

原真实 Uniform 分数最大差 1.14×10⁻¹³，旧合成组合复算最大差 1.03×10⁻⁶。独立入口每模型在 PSM QUERY 等距抽取 64 窗，最大绝对差小于 6×10⁻⁸，阈值判定完全一致。检查覆盖全部 177 个局部与系统文件对、414 个新评分文件的私有摘要、54 行历史真实模型配对、58 个原匹配计划和 46 张从分片独立重建的逐字节一致汇总表。初次正常窗检查发现 SWaT 原始数组是测试段，改按已归档的起点平移数组下标，仅恢复对应的后处理分片。没有改变测试轴、打分或校准。

**事后解释的边界。** 主读出、确认背景、匹配和代价规则均先于结果固定。新旧定标的对称恒等式、旧 RMS 分差内的正负细分以及单侧零值的原因归因只解释本次结果。零值复核在已配对时间点的并集上只补取支持和 ±8 截断标志，保留旧的边、分母和评分，不重做神经预测。在同一视图、接收通道上把两窗的负部按符号分区，用原系数 h 逐项记账。各项之和还原两侧及其分差。不同输入的选中边可不同；同一个输入的实际和参考计算严格同边。

## 结果索引

CSV 中 Time 对应 T。Uniform 与 Excess 同用等权，R0 和 Rnew 是各自除 q 后的关系项，均未乘 κ 或加 T。E-S 只复用存档。所有配对的 comparison 取前者减后者。seed 为训练重复，case 为异常侧，control 为正常侧。AP、AUC、百分秩与胜率都用 [0,1]。以下覆盖全部 60 张表。

### 原始身份、定标与银行

- [parent_assets](tables/parent_assets.csv) 包含原始 SHA-256，[plans](tables/plans.csv) 对应每设备、每面板的配对文件，[backgrounds](tables/backgrounds.csv) 对应控制输入、驱动和排列，[segments](tables/segments.csv) 给出 SKAB 连续段、排除理由和有效点数。
- [registered](registered.json) → [locked](locked.json) → [sealed](sealed.json) 记录背景、源定标及评分的固定顺序。各模型 [2025](config/2025.json)、[2026](config/2026.json)、[2027](config/2027.json) 含 checkpoint 摘要。相同目录的 `{seed}_parent.json` 复算旧标尺，`synthetic_{seed}.json` 是局部与系统的合成工作点。[scales](tables/scales.csv) 含 q、原始 IQR、下限、κ、实际系数与 HAI 阈值。
- [extraction](tables/extraction.csv) 每行对应授权目录 `fields/{name}.npy` 与 `fields/{name}_u.npy`。前者为 [样本,5,通道,21]，最后一维按 old、reference、delta、positive、new 各 4 项及 rho2 一项排列。后者为 [样本,2,4] 的旧、新通道 RMS。delta 未加权，positive 为逐视图正部，signed=ρ²δ，old、reference、new 已加权。四项依次为 end、abs、sum、diff。signed 不进入系统归约。
- [real_scores](tables/real_scores.csv) 的新银行 `scores/score_{panel}_{task}_{seed}.npz` 保存 Excess，父 T、Uniform、E-S 从行内 parent 对应旧文件读取。SKAB 单类段按以前的 Time-G 分数补记，ranking=False。[synthetic_scores](tables/synthetic_scores.csv) 的 `scores/syn_{seed}_{batch}_{stratum}.npz` 保存每方法的 [格,背景,局部和系统] 数组。timing 的格序为 EE、LL、EL、LE，weak 为正常、正、负。没有用 E-S 在确认背景上再做实验。

### 真实完整轴与工作点

- [complete](tables/complete.csv) 逐段、逐模型、逐种子。绝对值 [file_seed](tables/file_seed.csv) → [full_seed](tables/full_seed.csv) → [full](tables/full.csv)。配对值 [file_pairs](tables/file_pairs.csv) → [file_summary](tables/file_summary.csv)、[paired_seed](tables/paired_seed.csv) → [paired_full](tables/paired_full.csv)。[device_effect](tables/device_effect.csv) 的 top3_share 是前三个正差占正差总和的比例，没有正差则缺省。FPR 降低才好。
- [ap_clusters](tables/ap_clusters.csv) → [file_intervals](tables/file_intervals.csv) → [ap_intervals](tables/ap_intervals.csv)。fixed 标记稀疏单位，sparse 是对应个数。[ap_parts](tables/ap_parts.csv) 和 [ap_support](tables/ap_support.csv) 分解完整 AP。
- [events](tables/events.csv) 与 [event_summary](tables/event_summary.csv) 保留所有事件的秩、精确率、AP 贡献及覆盖，lo 指比较基准，hi 指被比较项，不代表优劣。[cases](tables/cases.csv) 和 [case_wins](tables/case_wins.csv) 沿用历史三例。
- [tails](tables/tails.csv) → [tail_summary](tables/tail_summary.csv)。negative 为阴性端点，clean 要求 192 点全正常，large 为后者中大变幅组，positive 为阳性端点。add 仅指附加分，没有自己的总分告警阈值。[scale_effect](tables/scale_effect.csv) → [scale_summary](tables/scale_summary.csv)，rise 统计逐点附加分增大的比例。[scale_ledger](tables/scale_ledger.csv) 用固定两套系数作对称分解。分位数先按记录求再按文件平均，表中不是将全部设备串起来的尾部。
- [real_values](tables/real_values.csv) → [distribution](tables/distribution.csv)。分源 FIT、HAI 校准和真实测试的四分量。negative、positive 列为各符号部分按**全部**位置的均值，neg、zero、pos 列为比例。

### 匹配与有符号差

- [support](tables/support.csv) → [matched_seed](tables/matched_seed.csv) → [matched_macro_seed](tables/matched_macro_seed.csv) → [matched_summary](tables/matched_summary.csv)。[paired_events](tables/paired_events.csv) 是有支持事件。[matched_devices](tables/matched_devices.csv) 是各设备层面分差、胜率和条件 AUC。匹配 win 比同一对，auc 比加权边际分布。point_win 未作事件等权。
- [matched_stages](tables/matched_stages.csv) → [stage_summary](tables/stage_summary.csv)。view 是全部视图和通道位置等权，channel 是五视图平均后再按位置比较，system 才做通道 RMS。erased_gap 只在两侧都非正处保留原差，按全部位置平均。
- [unit_effects](tables/unit_effects.csv) → [matched_intervals](tables/matched_intervals.csv)。old_gap = anchor + signed_gap，signed_gap = negative_gap + positive_gap。rms_gap 使用新局部量真正重做 RMS。raw 与 scales 是组合附加分的量变与尺度项。repair−loss = net，平手权重为 1/2。
- [secant_devices](tables/secant_devices.csv) → [secant](tables/secant.csv) 给出同一系数下两侧的投影。discarded 被分成两侧负、一侧零另一侧负、一侧正另一侧负。另列 both_nonpositive 为前两类之和。[zero_flags](tables/zero_flags.csv) → [zero_devices](tables/zero_devices.csv) → [zero_sources](tables/zero_sources.csv)。只拆末点中一侧为零另一侧为负的项。rho_zero 为权重零，invisible 为选中发送值不可见，clip_ceiling 为两误差绝对值均触顶，visible_tie 为其余可见并列。case_neg_control_zero 及反向列是无条件质量，case 与 control 为包含未命中位置零项的投影贡献。

### 合成背景与方向

- [controlled](tables/controlled.csv) → [controlled_seed](tables/controlled_seed.csv) → [controlled_summary](tables/controlled_summary.csv)。[controlled_paired](tables/controlled_paired.csv) 与 [controlled_intervals](tables/controlled_intervals.csv) 给出系统 AUC 逐种子配对差和背景区间。[controlled_lag](tables/controlled_lag.csv)、[controlled_noise](tables/controlled_noise.csv)、[controlled_visibility](tables/controlled_visibility.csv) 保留分层。
- [synthetic_channels](tables/synthetic_channels.csv) → [component_summary](tables/component_summary.csv)。view 先按视图逐个算 AUC 再平均，local 对生成接收通道取五视图平均，system 为全部通道的 RMS。[synthetic_values](tables/synthetic_values.csv) → [sign_summary](tables/sign_summary.csv) 保存各格符号比例和两侧尾部。真实任务没有通道级故障真值，不能把生成接收端的局部效果转给它。
