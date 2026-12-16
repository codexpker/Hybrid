# 复现与字段说明

[离线报告](report.html) · [主要结论](README.md) · [数学定义](METHOD.md) · [预登记](PROTOCOL.md) · [入口](../../../../../../src/hybrid_tsad/lag_masked/balanced_interaction/)

## 环境与可见范围

本轮在 Linux、四张 NVIDIA A40、Python 3.12.13、PyTorch 2.12.0+cu130、torch-frft 0.8.1、NumPy 2.4.6、SciPy 1.15.3、pandas 2.3.3、scikit-learn 1.7.2 上运行。原神经路径使用 FP32，不做半精度变换。零阶读取保留原实现。随机计划采用 NumPy PCG64 和原 Torch 遮挡流。训练及真实评分需有原工程合法源记录、原预处理输入与私有权重。数据和权重不随公开结果分发。所有 results/ 路径相对授权运行根目录。分析层可离线复算，不要求 GPU 或原始时间序列。

- [起点](https://github.com/codexpker/Hybrid/commit/0c2cdbdd721e37cb8fea260449b589c416c803f1) 归档 [Time-Base 权重](../time_generic_attribution/assets.csv)、训练计划和 Time-Generic。原评估银行的时间边界和输入摘要沿用上一轮。
- [训练前协议](https://github.com/codexpker/Hybrid/commit/5204decee98665171fc25c19d9da1884ef2006c2) 固定 [随机流及父摘要](plan.json)。[训练快照](https://github.com/codexpker/Hybrid/commit/4856e992cb7bd36118f42c2accab3c27412c21b1) 的 234 个 Python 文件按路径分量排序，逐一串接相对名、NUL 和 LF 正文后计算 SHA-256。导入时摘要见 [launch.csv](launch.csv)。后续加入分析模块，并把构造器的数据加载移入函数以支持无源数据的 Windows 几何测试。训练进程持续使用原快照。
- 核验计划及历史 CSV 请使用 LF 换行，克隆时保留 Git 原始行尾。四个父状态各自独立复制，均从空优化器开始。沿用原 S 正常训练流，再次曝光原正常训练计划，未引入新的独立正常数据集。跨臂首步比较针对同一初态。参数更新后不同轨迹上的损失和梯度无需相同。真实 S、合成 S、历史参照绝不互换。
- 原始数据访问仍按[长期范围](../../../../../research_scope.md)及[既有公共和 QUERY 协议](../time_generic_attribution/PROTOCOL.md)。沿用各目标正常统计缩放。SKAB 按独立记录和连续片段构窗。没有目标训练、U、F、增补域或目标标签定权。

## 一、只复核现有结果

在仓库根目录运行，使用完整仓库可增加 `--history` 校对 Git 训练快照和历史边界。下列检查不启动训练。

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ATTR_DOC=docs/experiments/lag_masked/range_restoration/innovation_read
m=hybrid_tsad.lag_masked.balanced_interaction
python -m pytest -p no:cacheprovider -q tests/test_balanced_interaction.py
python -m "$m.verify" --history
```

离线表格使用 `python -m "$m.tables" --root <含CSV的副本目录>` 重建，报告使用 `python -m "$m.report" --root <同一目录>` 生成。读者只想查看结果时直接打开 `report.html`。事件、阈值与方向均不通过浏览器端重新拟合。

## 二、单模型独立推理

输入为既定正常统计缩放后、足迹完整的有限浮点数组 `[N,192,C]`，不拼接不同记录。指定 [assets.csv](assets.csv) 对应终点的路径及完整 SHA。原分数只需要训练后的 Time 权重和窗口。不能向接口输入标签、接收索引、代理类别或其他窗口。输出文件必须不存在。

```bash
python -m "$m.score" infer "$checkpoint" "$sha256" windows.npy predictions.npz --device cpu --batch 16
```

`official` 为五组逐组算绝对偏离与余弦偏离再平均的正式分数。`own` 和 `joint` 是先将五组预测平均、再计算绝对偏离的同权函数诊断。前者绕开读取；二者都不是独立训练的 Own-G。`checkpoint` 回写经核对的 SHA。见 [CPU 复算误差](inference.csv)。

## 三、重建实验

使用全新运行根目录和已有输入的只读副本。每条命令均从该根目录执行。`ATTR_DOC` 默认指向仓库内 `docs/experiments/lag_masked/range_restoration/innovation_read`，外部分离部署时设置为该目录的路径。复现原导入摘要时，构造、定标和训练使用 4856e99 的源码，之后切回本次交付源码做冻结评分。重算的序列化文件摘要用于本次重建内部核对，不要求跨软件版本逐字节相同。

```bash
r=results/lag_masked_balanced_interaction_v1
mkdir -p "$r/release" "$r/logs"
date -u +%FT%TZ > "$r/logs/start.utc"
for d in 0 1 2; do python -m "$m.quartets" "$d"; done

for spec in "real 2025" "real 2026" "real 2027" "syn 2025"; do
  read -r kind seed <<< "$spec"
  python -m "$m.train" "$kind" "$seed" check
  for arm in Normal Pair Interaction; do
    python -m "$m.train" "$kind" "$seed" "$arm"
  done
done
```

`check` 的源定标、八步梯度测量和可丢弃一步验证只生成定标记录。四格索引只生成一次。原窗口先从完整记录重建，交叉后逐通道逐值、频谱、可见支持再次核对。以下为评价源码入口。每个状态一经封存即可评价，不需要重新运行训练。`public` 可在四卡上各启动一个进程，分片锁确保只写一份。单进程也可遍历所有已完成状态。若部分端点尚未就绪，待全部就绪后再运行 `public 0` 会跳过已封存分片。

```bash
python -m "$m.receipts" plans
python -m "$m.receipts" train
for spec in "real 2025" "real 2026" "real 2027" "syn 2025"; do
  read -r kind seed <<< "$spec"
  for arm in Normal Pair Interaction; do
    python -m "$m.score" characterize "$kind" "$seed" "$arm"
  done
done

python -m "$m.score" public 0
python -m "$m.evaluate" --workers 8
python -m "$m.receipts" infer
python -m "$m.proxy"
python -m "$m.mechanism"
python -m "$m.tables" --root "$r/release"
python -m "$m.receipts" costs
cp "$ATTR_DOC/balanced_interaction/plan.json" "$r/release/"
python -m "$m.verify" --root "$r/release"
```

`mechanism --ready` 可先处理已封存的受控银行，完整调用会复核其摘要并继续缺项。每个 `fixed2025` 路径后缀表示固定的合成评价流；训练种子与真实或合成身份取上级目录和表格列。`evaluate` 按记录等待九套正式分数到齐再读取标签，SWaT 切为六个连续分片。工作目录含上轮已授权的输入、预训练父状态及原机制流。`scores.csv` 按模型、分片记起止与摘要，`lo,hi` 和事件 `start,stop` 为零起半开区间。节省推理的并集不改变评价边界。

## 四、表格与统计单位

|问题|入口和分母|
|---|---|
|哪些数据参与训练|[全部曝光](exposure.csv)、[提议与接受](proposals.csv)、[四格索引](quartets.csv)。索引尺寸 14,160 = 3×(4,000+360+360)。角色 seen 与 held 均在独立于更新的 SELECT，分别是训练偏移和留出偏移。跨四格允许重叠。HAI 仅一条留出记录，有 130 和 115 个四格与阈值窗足迹相交；不能将它们当作阈值的独立泛化数据。|
|如何知道梯度真实生效|[资产](assets.csv)、[启动](launch.csv)、[首步核验](checks.csv)、[一次定权](gradients.csv)、[可丢弃一步](updates.csv)、[训练曲线](training.csv)、[CPU 回读](inference.csv)。`gradients.read` 不含共享过去项，后者单列 history。梯度比为合并来源后计算；非逐源定权。`D` 是原始分差。|
|能否跨背景|[源银行](source_banks.csv)、[四格分数](source_scores.csv)、[逐偏移结果](source.csv)、[均值和配对](source_summary.csv)、[正常风险](source_risk.csv)、[风险差](source_risk_summary.csv)。offset=0 在表中表示全偏移汇总，实际没有零偏移。both 的 win 统计 D>0，both_win 要求两向都>0。AUC/AP 直接汇总不同背景的原始分数。joint_mse 为五组各自计算的全窗预测误差均值。|
|局部能力与系统迁移|[控制输入及摘要](controlled_banks.csv)、[正常响应](responses.csv)、[完整分层](mechanism_strata.csv)、[逐种子](mechanisms.csv)、[逐次配对](mechanism_effects.csv)、[区间](mechanism_summary.csv)。计时在同一模型六个分层重复登记，成本按模型去重。syn 是单次合成训练，real 是三次真实源模型的合成迁移。|
|真实表现|[分数银行](scores.csv)、[原有参照](references.csv)、[源工作点](normal.csv)、[SKAB 片段](segments.csv)、[记录级](metrics.csv)、[逐文件](by_file.csv)、[三次训练](by_seed.csv)、[绝对值](main.csv)、[逐次差](effects.csv)、[同预算](paired.csv)、[历史差](historical_differences.csv)、[各次历史差](historical_seed.csv)。AP、ROC-AUC、VUS-PR、VUS-ROC 均沿用原实现。tpr5 在带标签的经验 ROC 上插值；fpr、tpr 用各自 HAI 预设工作点。|
|哪些设备受益|[逐设备](devices.csv)、[逐次逐机](device_seed.csv)、[分布](device_summary.csv)、[分次分布](device_spread_seed.csv)、[SKAB 文件](skab_files.csv)。同记录同种子先取差。SMD 28 台等权，SKAB 先段后文件。wins 一律按正差计，FPR 正差表示代价。top3 为前三项正差之和除以全部正差之和，无正差时留空。|
|从何处改变排序|[同权分解](reading_means.csv)、[逐次](reading_seed.csv)、[增量](reading.csv)、[按文件](reading_by_file.csv)、[分组误差](levels.csv)、[正常与事件](risk.csv)、[风险配对](risk_effects.csv)、[逐机风险](risk_by_file.csv)。negative 指末点正常，clean 要求完整窗口无异常，event 指末点有事件。过滤空组后按文件等权。|
|哪些事件主导|[逐事件三次原值](events_seed.csv)、[正常与事件侧](rank_parts.csv)、[全事件配对](events.csv)、[按时长](event_summary.csv)、[固定案例](cases.csv)。一个事件为同一轴上连续正标签。每事件的 ap_part 是事件内各正点精确率之和除以该记录全部正点数；再按段和文件加权，其差加总即该轴宏 AP 差。这是排序记账，其他事件也会影响精确率。|
|评价样本波动|[事件和块](blocks.csv)、[配对区间](ap_intervals.csv)、[CPU 耗时](cpu_seconds.csv)。每一事件及每 1536 点阴性时间块各赋一个共享的指数随机权，重抽 2,000 次；少于两事件或两正常块的片段保持固定。全为固定段时不报区间。|

### 判据与作用解释

每条事件的秩是其正样本在同记录末点阴性分数中的平均百分秩，平局计半。normal_side 与 event_side 分别替换新旧模型的阴性点和事件点分数，按两种替换顺序平均。相加还原百分秩变化，单项受尺度漂移影响。长事件按各记录事件长度中位数及以上定义，短事件为其余。事件等权和长度加权是描述统计，不能代替先按设备评估的 SMD 宏 AP。

同权分数分解采用

\[
\mathrm{AP}(S)=\mathrm{AP}(o)+[\mathrm{AP}(j)-\mathrm{AP}(o)]
+[\mathrm{AP}(a)-\mathrm{AP}(j)]+[\mathrm{AP}(S)-\mathrm{AP}(a)].
\]

o、j 是五组平均预测后各自的绝对偏差；a 是逐组先取绝对偏差再平均。四项依次为 own_AP、read_AP、order_gap、cosine_gap。差值依这一路径定义，不能视为模块各自的因果贡献比例。训练改变共享权重，同权旁路也随训练变化。

时滞机制保持旧三批背景，每批 96 个基础记录，六个 lag/噪声组合（4、8、16 × 0.04、0.4）。同批跨层共用背景索引。EE、LL 为协调，EL、LE 为相对错位。弱变化采用各层 1024 条确认背景、±0.35 倍创新标准差、8 点；正控取各层前 96 条、±1.0 倍、32 点。方向与两类总权重配平，先分层计算指标再等权平均。受控 AP 的正负总权重各半，与真实 AP 不同。`g_mean` 为合成同背景配平分差 D，未除二的历史四项交互量为 2D。`local` 知接收通道，`system` 使用原归约。A2 沿用独立合成正常 scale/cal，与正式分数互不替换。重抽 1000 次时每个背景的四格、方向、模型和种子共享索引。`auc_lo/hi` 为条件于这些权重的背景分位区间。`auc_seed_sd` 另计三次训练的样本标准差。

## 五、复算细节与时间口径

- 生成四格前后核对完整轨迹及频谱，五组原始遮挡不变。可加函数在双精度下的最大绝对交互差、梯度绝对最大值分别为 5.55×10⁻¹⁷ 和 4.57×10⁻¹⁷。原 Time 的同权自身预测按末点和嵌入共同构造正式次序的分数。联合路径的完整与加速实现对同一输入的辅助梯度最大相对误差为 1.59×10⁻⁵ 以内。每个初态三臂的首步正常项相同。
- 使用独立 CPU 加载流程，对九个真实源模型各复算 PSM 公共轴首、中、末三个窗口的三列分数，对三个合成模型各复算原合成确认流前三个正常窗口的正式分数。最大绝对差 4.92×10⁻⁷。只有模型及合法输入进入推理，不加载标签或代理索引。
- 首次汇总旧受控参照时，CSV 中转将原 FP32 分差均值提升到 FP64，导致与历史 gap 列最大相差 3.59×10⁻⁷ 以内。聚合前恢复原字段类型后，沿用同一组缓存，历史排名、工作点、分差和区间 648 个数全部通过原 10⁻¹⁰ 容差。g_mean 保留逐对相减再做双精度平均的数值。未变更样本与正式评分。
- 九个实际 HAI 校准分数序列中，严格低于、第 486 小值本身及严格高于分别为 485、1、24 个窗口。源侧经验超越率是 24/510。实际告警用严格大于，阈值点本身不算超越。
- 真实指标汇总时，pandas 的 `sparse` 属性曾与表格同名字段冲突。改用列名索引后从原分片汇总，没有改动权重、评分或待评价样本。三次训练平均事件百分秩的分母为 `2 × 3 × 事件长度 × 同轴阴性点数`。保留浮点差，将分差乘回分母并核验整数以判定升降和平局，避免把末位舍入当作变化。可在 [events.csv](events.csv) 通过 `rank_delta_pairs2` 复算。
- 真实源每个模型评分 1,256,374 个不同记录末点，九个模型合计 11,307,366 次，写入 648 个分片。公共与 QUERY 共享前向。九个模型各有 93 个可排序的记录与评价范围组合。SKAB 的 78 个连续片段中 41 个不足 192 点，另有 3 个在合法窗末仅含一种标签。实际推理 37 段，参与排名 34 段、33 个文件。全部分母见 [segments.csv](segments.csv)。公共与 QUERY 共记录 738 个按各自边界定义的事件，两种面板不能合并成 738 个独立样本。
- [各阶段计时](costs.csv)中，12 次训练共 4,578.50 进程秒，公共和 QUERY 评分共 16,420.10 进程秒。计入源定标、验证及受控推理后，GPU 作业已计时部分为 6.48 进程小时。四张 A40 并发，训练、评分和汇总重叠。按[起止记录](elapsed.csv)从计划启动到最后模型封存为 21.36 分钟，到最后一条真实记录评价完成为 76.20 分钟。前期研发、最终表格复核与写作另计。
