# 先预测自身，再读取其他变量

[Clean-Read 源侧取舍](clean_read_ablation/METHOD_DECISION.md) · [完整报告](clean_read_ablation/report.html) · [外部比较](clean_read_ablation/BENCHMARK.md) · [英文草案](clean_read_ablation/PAPER_UPDATE.md) · [复现](clean_read_ablation/REPRODUCTION.md)

[DN-Read 已标注正常目标参照](dn_read_normal_reference/README.md) · [完整报告](dn_read_normal_reference/report.html) · [复现与独立推理](dn_read_normal_reference/REPRODUCTION.md)

[DN-Read 混合目标学习](dn_read_adapt/README.md) · [完整报告](dn_read_adapt/report.html) · [复现与独立推理](dn_read_adapt/REPRODUCTION.md)

[保持自身预测与定向训练读取](preserved_own_read/README.md) · [完整报告](preserved_own_read/report.html) · [复现与独立推理](preserved_own_read/REPRODUCTION.md)

[O-DN 正常目标条件去噪](conditional_denoising/README.md) · [完整报告](conditional_denoising/report.html) · [权重与复现](conditional_denoising/REPRODUCTION.md)

[开放同伴与 Generic 的匹配四格](visibility_generic/README.md) · [完整报告](visibility_generic/report.html) · [权重、核验与复现](visibility_generic/REPRODUCTION.md)

[Time 同伴可见性复验](time_visibility/README.md) · [训练与推理四格报告](time_visibility/report.html) · [复核入口](time_visibility/REPRODUCTION.md)

[近时四格的 Normal、Pair 与 Interaction](balanced_interaction/README.md) · [双向迁移和真实检测](balanced_interaction/report.html) · [Time 与 FrFT 的 Base／Generic 匹配比较](time_generic_attribution/README.md) · [训练目标交互图表](time_generic_attribution/report.html) · [同边均值参考与额外偏离](relation_evidence/reference_excess/README.md) · [边际动态匹配与设计依据](relation_evidence/conditional_validity/README.md) · [关系证据的来源与检测价值](relation_evidence/README.md) · [正常性引导的选择性适配](time_selective/README.md) · [目标更新均衡与源侧保持](time_balance/README.md) · [Time-G 混合目标适配](time_adapt/README.md) · [固定 Generic 的结构与能力比较](generic_structure/README.md) · [四窗对应关系判别](correspondence/README.md) · [同权读取与异常区分](read_gain/README.md) · [研究报告](report.html) · [开工合同](PROTOCOL.md) · [第五轮参照](../evidence_fusion/report.html) · [第四轮参照](../guided_relation/report.html)

## 机制

输入是沿用原缩放的 192 × c 窗口。对每个通道分别抽取 6/12 个隐藏 patch，单片 16 点。记 a 为当前视图可见位，越界取零。每次调用只读该视图。令 J={1,2,4,8,16,32}，训练所有变量共享的严格过去预测

    p_i(t) = Σ_{s∈J} [ w_s a_i(t−s)x_i(t−s) + u_s a_i(t−s) ].

12 个参数从零启动。编码 e 由原 MMA 单变量 Mixer 对 ax 产生，允许采用同窗已经到达的其他可见点。关系输入在原值格为 z=ax，条件格为 z=a(x−p)。这一步从发送和接收两侧扣除共享线性过去预测分量。不能消除所有非线性趋势或共同冲击，也不构成因果条件独立检验。

对每个非自身候选 (j,l)，l∈{0,1,2,4,8,16,32}。在前 160 个位置上用 a_i(t)a_j(t−l) 为 1 的位置计算 n、相关 ρ 及带截距最小二乘斜率 β。少于 16 对或中心化平方和过小者无统计偏置。沿用 B1 的五项可训练线性偏置，输入为截到 [0,12] 的 √(n−3)atanh(|ρ|)−4、ρ、n/80、tanh β 和 ρ²，初始仅第一项权重为 1。输入统计对 p 停梯度，权重参与反传。该统计只调节注意力，不将回归值混进解码输出。

在原采样轴切出对齐 patch，越界整片或全隐藏的键无效。从 e 的跨通道均值产生片内共同阶次 α，时域格置 0。按原离散 FrFT 基底变换 z，四个频带各含四系数的实虚部。K/V 含该频带、可见位、物理滞后及发送通道编码，Q 来自接收编码。对合法变量及 lag 进行带偏置的缩放点积注意力，用接收编码决定频带权重，投影成增量 r。全体 K/V 均排除接收通道，发送编码仍含该通道原始可见信息。机制只约束统计和片段，不声称隔离了全部自身可预测信息。

    h=(e+r) √[(‖e‖²+10⁻⁴)/(‖e+r‖²+10⁻⁴)]
    联合预测 = p + head(h)           无读取诊断 = p + head(e)

无读取诊断与联合预测共享实际权重，只做函数干预。它仍使用自身同窗信息，应与纯过去 p 区分。训练取两视图各自隐藏位置拼回预测，以原 MSE + 0.005 原生 patch 损失，加两视图平均的全位置 p 预测 MSE。真实 U 对目标也用同一损失，S 只删去目标项。先验分支通过辅助损失、直接预测和条件格片段三条路径学习。白噪声过程下自身历史缺少总体预测信息，未必有收益。

正式分数对每视图对取末点绝对误差加末片共享嵌入余弦偏离，通道和五组取均值。另存纯末点绝对项。预定区间诊断 A2 按[原定义](../guided_relation/PROTOCOL.md)从独立正常样本拟合五视图精度与末端 1/2/4/8/16/32 点残差和的中心尺度，取通道及长度最大双侧偏离。区间难度特征一律沿用原可见上下文，不随模型改变。三种统计分别用独立正常系统第 ceil(.95(n+1)) 顺序统计量，严格大于才报。真实使用 HAI 正常 SELECT 窗口以外的三组空隙，每组 510 窗，原参照用同一组 510 窗重新确定阈值。源正常标尺不保证目标误报率。标准化依旧有目标正常权限。

## 运行与复建

代码在 src/hybrid_tsad/lag_masked/innovation_*.py。沿用第四、五轮数据路径、环境和原始受控生成器。需已有 results、SKAB 合法文件及本项目依赖。MMA 上游版本与许可见 vendor/UPSTREAM.json 和 LICENSE。仅在受信任的本地环境加载权重。站在工程根执行

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
m=hybrid_tsad.lag_masked.innovation
for i in 0 1 2 3; do
  a=$(echo DCBA|cut -c$((i+1)))
  for j in source syn; do
    CUDA_VISIBLE_DEVICES=$i python -m ${m}_train $j $a > "$j$a.log" 2>&1 &
  done
  for j in synthetic real; do
    python -m ${m}_queue $a $j &
  done
done
wait
python -m ${m}_metrics synthetic
python -m ${m}_paired
python -m ${m}_metrics real
python -m ${m}_archive
f=results/lag_masked_innovation_v1
python -m ${m}_summary "$f/tables"
d=docs/experiments/lag_masked/range_restoration/innovation_read
# Render with the interpretation in this checkout. Use a temporary copy for regenerated tables.
python src/hybrid_tsad/lag_masked/innovation_report.py "$d"
python -m ${m}_predict input.npy "$f/real/D/source/selected.pt" "$f/banks/D/Z/source.pt" output.npz
```

使用新的空结果目录复现，勿覆盖历史训练。队列只接管完成训练后的依赖。S 与 U 从同一 D 的选中点独立开始，源计划相同，按原 fit_batch 重放掩码流。PSM U 不使用异常标签，端点固定，逐点评价标签只在相应银行封存后由指标入口读取。共享 Target 加载器也会载入既有 F 计划和合格任务支持区间元数据，U 仅索引 u，S 不初始化目标，支持区间不参与更新、选权或阈值。源训练与适配使用全网 AdamW、weight decay 10⁻⁴、裁剪 1、eval 数值和 autograd，学习率分别为 10⁻³ 和 10⁻⁴。真实训练四窗微批；S/U 每源 8 窗、目标 16 窗，源各占 0.5，U 加单位系数目标项。合成和真实使用不同训练权重。推理输入为已标准化 float32 [B,192,c]。独立入口逐视图返回 [B,5,c,192] 的 past 对应 prior、own、prediction 和 residual=x−prediction，channels 为 [B,3,c]，scores 为 [B,3]，列序为正式、纯绝对、A2。传入合成权重时额外给 --cell D 和对应 bound.pt。

TEP、HAI 的正常诊断复用选权面板，属于训练外的开发诊断。目标正常诊断使用原正常验证段，不更新权重；预处理沿用历史缩放。真实全轴按时间和通道保存五对平均的末点四个量、三种局部分与系统分。对全部正常面板保留五对逐位置逐通道四个量，values 末维依次 prior、own、joint、有符号残差。另存每层配对诊断前 96 背景的正常、正、负完整轨迹。评分加速只省去最后两片以外的读取输出，编码与统计仍用完整可见窗。加速路径的每个实体首末批和每 256 批与完整前向核对，形状相同的图重用固定掩码并保持其存储。模型、分数银行及含观察信息的轨迹保留在私有交付中。

## 统计口径

合成按 lag 4/8/16 × 噪声 0.04/0.4 分层。沿用第四轮已暴露的两批双侧记录，主表为 confirm 每层 1024 背景，正常与编辑各半权重，正负编辑共享背景且平分编辑权重。强度×长度网格使用每层前 96 个背景，两方向，主结果用完整背景。配平按三批 EE/LL 对 EL/LE 计算，六层等权。pass_exceed 是合法传播编辑超阈率，不能视为所有正常数据的误报率。Oracle 已知生成配对和滞后，仅为额外信息参照。PSM、SWaT 与 SMD 公共和 QUERY 逐轴复算，SMD 设备等权。SKAB 沿用既有可评分连续片段，不跨文件，先段再文件。事件秩为段内各点相对同轴正常点的胜率（平分并列）的平均值。top3 是前三项正增量占全部正增量之和的比例，不将 AP 做事件加法分解。

## 复核与开销

输入每窗 192 点，每组互补遮挡各独立调用两次，全窗评分共十次。四格均存 180,550 个参数，其中严格过去分支 12 个，每视图增加 192×12×c 次乘加。时域两格把阶次输出置零，阶次网络的 2,113 个参数不获得任务梯度，保留相同矩阵运算以隔离坐标。与原值相比，条件化每视图额外执行 192×c 个减法与有效位乘法。原始轴切片后，两种坐标均实际执行实、虚投影。以 p 个解码片、c 个通道计，每视图 K、V 的稠密投影为 2×89×16×4×7×p×c 个乘加，注意力两次矩阵乘为 2×16×4×7×p×c²。训练 p=12，末端加速评估 p=2，编码始终处理 12 片。以上是指定算子计数，未包含 Mixer、FrFT 基底构造、统计量、softmax 和评分，不能当总 FLOPs。

四卡并行。training.csv 中训练累计 7,234 进程秒，controlled_cost.csv 中受控银行与敏感性约 741 秒，cost.csv 中成功真实评分累计 14,244 秒。共享卡、并发和观测存储影响速度，进程时长不可相加当墙钟。计时不含失败尝试、数据传输及 CPU 构表。真实四格加两条适配共 5,154,754 次窗口评价，跨条件重复窗口不计作独立背景。SKAB 37 个可评分段，只有具备两类标签的 34 段进入排名，合计 33 个文件，详见 metrics.csv.gz 与 banks.csv。

首个计时预检发现 CUDA 图索引会从 CPU 拷贝，已改设备内切片。B 的 machine-2-9 抽查有一个通道 A2 值绝对差 5.56×10⁻⁵、相对差 3.18×10⁻⁵，超过 atol=rtol=2×10⁻⁵ 联合容差。未使用失败银行。该文件整段改用完整原前向，其他未完成记录分片接续；默认代码对这一格同样执行完整前向。banks.csv 的 full=True 表示完整前向，无加速比较。其余记录的差值为抽查系统分最大绝对差，不能单看绝对值判断相对容差。独立入口始终执行完整前向。按 SHA 核对输入、选中检查点、适配初态、实际分数与本地副本；训练回执保留内部身份，不上传权重或真实轨迹。

normal.csv 的 suffix_skill 是辅助外推检查。在各视图前 160 点选最强非自身可见对，直接用该对的前缀回归预测末 32 点共同可见位置，取 1−误差平方和/接收端前缀均值基线误差平方和。原值格和条件格预测对象不同，选择的对和支持也不同。近常量变量可产生极端负数；保留原值，不把这一检查作为模型预测或选权。synchronous 是上述候选中零滞后比例，不是测得的真实时滞。

paired_auc.csv 按同一基础记录在全部方法、方向及配平格之间重采样。同一配平银行的六个噪声和滞后条件复用同一随机驱动，故也共用重采样权重。区间基于 500 次背景重采样的百分点，不覆盖训练波动。AP 交互和事件秩只作描述。transfer.csv 与 psm_events.csv 是隔离 QUERY，paired.csv 为逐实体结构差，所有差值均在未舍入数据上计算。


## 复核说明

本轮采用同系列模型的独立检查与确定性复算。检查者核对 270 个银行、10 个交付权重的摘要和 8 个选权最小值。由分数与归档事件区间重算 1,134 行新增真实 AP、ROC-AUC、FPR、TPR，最大绝对差小于 4×10⁻¹⁶；24 个合成分层银行上复算 360 个系统 AUC，最大差小于 3×10⁻¹⁶。未独立重写 VUS，沿用项目固定实现。正常重构和合成实验各自保留数据身份。所有目标均已开发暴露，单种子只能支持本次配对。

复建全流程须有完整仓库的 src 与私有数据目录。稀疏检出可能缺少 src/hybrid_tsad/trajectory_evaluation.py。该文件在基点 Git 树内，计算端与仓库规范化 LF 后 SHA256 均为 6781bd725572a794038bd80d84bb79eacc352ce636fac1e801e12bf35c088773。独立检查时未取得原始标签，执行者另在计算环境复核了其中 PSM、SWaT 的载入与固定 SHA256 断言。独立推理包不需要这些文件。
