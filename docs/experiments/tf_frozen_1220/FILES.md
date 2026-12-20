# 冻结复算、底表与审计

[一页结论](README.md) · [分析](REPORT.md) · [项目交接](../../research_scope.md) · [研究代码](../../../src/hybrid_tsad/tf_frozen_1220/)

## 可公开复算

从仓库或交付包根目录运行。只需要 Python、NumPy、pandas。验证封存摘要、历史总体结果、三格分层统计、各对比点估计、设备排名不变、历史时钟、两组展示表。公开结果无法重建私有逐窗打分。

~~~bash
python src/hybrid_tsad/tf_frozen_1220/audit.py
~~~

用 Git 归档源代码、结果及对照。保持原始换行，尤其 protocol.md 与包初始化文件的登记字节。

~~~bash
git -c core.autocrlf=false archive --format=zip -o Hybrid-Frozen.zip HEAD src/hybrid_tsad docs/research_scope.md docs/experiments/tf_frozen_1220 docs/experiments/tf_local_v13
~~~

## 表格入口

- [登记](lock.json)、[评分封存](sealed.json)、[时间与复算差异](verification.json)、[总覆盖](counts.csv)、[各模型与 W 的取舍](tradeoff.csv)。按原 [V13 权重索引](../tf_local_v13/weights.csv)、[封存索引](../tf_local_v13/index.json) 和 [协议](../tf_local_v13/PROTOCOL.md) 衔接。计数合计看 counts，B_public、C_query 中 points、positives、events、recovery_n 等字段与比率一样是文件内和文件间的平均值。
- A 理想生成背景　[逐层](A_strata.csv) · [六层均值](A_mean.csv) · [配对差与区间](A_effect.csv) · [NumPy 逐层核对](A_numpy.csv) · [历史错位、协调、缺失、交换](A_historical.csv) · [间隔保持下界](A_shortfall.csv)。kind 0 至 4 依次为 TEP、HAI、微弱、双向、协调。
- B 原始真实故障　[逐记录](B_public_records.csv) · [逐文件](B_public_files.csv) · [域表](B_public.csv)。源阈为 threshold，经验指标为 fpr5 和 tpr_at。
- B 真实背景编辑　[资格与失败原因](B_coverage.csv) · [逐段](B_records.csv) · [逐文件](B_files.csv) · [设备差异](B_file_delta.csv) · [主表与分层](B_injected.csv) · [区间](B_effect.csv) · [事后上限计数](B_ceiling.csv)。normal 表示整窗正常，mixed 表示全体，all 表示不分相关强度，both 为双向编辑均值，local 仅在评分后查看被编辑通道。win 平局计半，tie 为原窗与编辑窗同分率，ceil_base 为原始分数恰好到 1 的窗口数。files_at5、records_at5 为达到分辨率要求的文件数、记录数。空白表示无法估计。
- C 隔离告警　[时钟与采样摘要](C_schedule.csv) · [逐机](C_records.csv) · [逐机差](C_device_delta.csv) · [变化方向与幅度](C_device_counts.csv) · [主表](C_query.csv) · [域差](C_domain_delta.csv)。past 减 source，empirical 是使用评价标签回看的工作点。gap 表示 ADAPT 最后末点与首个 QUERY 完整足迹之间空置的时间点数。SMD 阈值均值仅描述设备阈值，实际使用各机各自的常数。
- 所有区间为 1,000 次同步配对抽样的 2.5% 和 97.5% 分位数，不做多重比较校正。A 沿用 V13 的 121804 随机流，先走过 256 和六组 1,024 抽样，再对六层各 2,048 个背景重抽。B 对同一文件内的段先平均，再按 SMD 设备或 SKAB 文件重抽，种子分别为 91219102 和 91219103。单序列用 91219101 从首个完整窗口末点起划分不重叠 1,024 点块。三格、模型和训练种子共用抽样。各分层空样本留空。valid 是可用重复次数。区间只反映该面板抽样波动。

## 授权环境中的完整流程

需要已核验的原研究资产，按既有路径挂载只读输入和冻结父状态，工作目录为新的独立副本，输出 results/tf_frozen_1220 必须尚未登记。复用 V13 的运行环境与 ATTR_DOC 配置。正式环境为 Python 3.12.13、PyTorch 2.12.0+cu130、NumPy 2.4.6、pandas 2.3.3、scikit-learn 1.7.2。下列 GPU 编号为调度示例。公开核验不依赖私有环境。

~~~bash
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
f=hybrid_tsad.tf_frozen_1220
d=results/tf_frozen_1220
python -m "$f.test_paired"
python -m "$f.freeze" register
CUDA_VISIBLE_DEVICES=0 python -m "$f.freeze" prepare
CUDA_VISIBLE_DEVICES=0 python -m "$f.freeze" forward 2025 & a=$!
CUDA_VISIBLE_DEVICES=1 python -m "$f.freeze" forward 2026 & b=$!
CUDA_VISIBLE_DEVICES=2 python -m "$f.freeze" forward 2027 & c=$!
python -m "$f.history" bank
wait "$a"
wait "$b"
wait "$c"
python -m "$f.history" seal
python -m "$f.evaluate"
python -m "$f.describe"
python -m "$f.crosscheck" "$CHECK_WEAK_PY"
~~~

CHECK_WEAK_PY 指向作者复核包中通过摘要白名单的 check_weak.py，仅附加交叉核验需要。新复跑的时间戳、摘要与历史登记分开存放。发布时复制新 release 底表、lock.json、sealed.json 到独立导出副本，再运行 audit.py --derive 生成 counts 和 tradeoff 并将无点估计的从属区间留空。禁止对历史目录执行覆盖导出。原独立附件、私有分数与标签、权重、编辑输入均不公开。

## 执行记录与限制

- 基准分支 codex/latest，起点 738f6462c3aadbab258d0433800ccee0e41b30c2。登记 SHA-256 为 a4b64cc04a106c5466f435962263031dcb14d37138f12cfb9261537165374bf5，评分封存为 e98b772522ec8cd99178366d24fa4ceb907d8788a8d7653edc45c7e218d61f9c。封存覆盖评分、阈值、父封存、计划和主评价代码。主统计协议在评分前登记，统计实现随主评分封存。后续 crosscheck、describe、audit、test_paired 不在首次封存中。登记与生成输入后去掉 freeze.py 未使用的 INPUT 导入。公开校验能逐字节还原先前摘要。
- 复核原 978 个分片与父状态。W/W1 银行与真实三格重叠原窗最大差 0，四个模型与旧分在各种子最大差不超过 1.14×10⁻⁶。三格给模型的输入为独立张量，按原批形状用共享 Panel 计算。新增 0 个参数、0 次更新。每个种子 6,626 × 3 个窗口，三张 A40 同时跑三个种子，另用 CPU 从原银行取分。三个进程分别 97.36、153.86、191.13 秒，合计约 .123 卡时，峰值分配各约 1.92 GiB。准备 9.74 秒，读历史和定阈 2.93 秒，评价进程主函数 35.86 秒。登记开始至主评价完成约 287 秒，含进程间隔，不计之后的审阅与导出。私有结果目录约 513 MiB。
- 本机独立脚本曾在检查生成背景的浮点字节时失败。没有放宽校验，改在原实验环境重跑。六个 V13 摘要全部通过，附件结果表逐值相等。逐格核对 36,864 个 FP32 输入与接收端排列，W/W1 对 NumPy 的最大绝对差 2.77×10⁻⁶ 以内，逐层 AUC 最大差低于 3.6×10⁻⁷，TPR 相同。差异在原生 FP32 与 NumPy 双精度计算联用时的微小排序范围内。未调参匹配数字。
- 原始 768 条公开与 174 条 QUERY 的段、种子、模型组合，AP、ROC、经验工作点和源阈告警率与 V13 逐值一致，按事件平均恢复误报最大差 2.23×10⁻¹⁶。底表直接与 V13 对齐。公开脚本另按文件重算域级指标。test_paired 将含并列和小样本的加权结果与显式复制后调用 sklearn 的结果比对通过。
- **实验审计 WARN**。独立上下文走 Codex 原生深度路由，路由指定 gpt-6-astra / ultra，实际返回标注 Codex / GPT-6，推理档位未独立核实，same-family / provisional。真值来源、归一化、执行链、研究边界和评价分类通过。覆盖项提示两处展示问题。已补充各域总点数，另将 PSM 正常低相关 14 窗的 10 个工作点从属区间屏蔽，因 45 次重复抽样达到 20 不会提高原样本分辨率。私有初始 B_effect.csv 摘要 90b9100052c9e10248d8975c68a5ba5da43e6ca0d936f509c3938d26992fe0fb 未改，处理只在公开导出层执行。审阅者核对了 480 个 B 效应点估计和 160 个 SMD、SKAB 有效区间。无法从公开材料独立核验私有真值、逐窗分数、源缓存和单序列重采样。A 属理想生成，B 注入属受控代理，B 原始及 C 用真实系统标签。
