# 底表、审计与复算入口

[一页结论](README.md) · [方法与输入权限](METHOD.md) · [报告](REPORT.md) · [代码](../../../src/hybrid_tsad/tf_w14/)

## 公开复算

解压交付包或从仓库根目录运行。公开核对只依赖 Python、NumPy 和 pandas。脚本先校验文件摘要，再从分段表重算、核对父模型、异背景 AUC、各层汇总、判断差值及覆盖。默认只读。可在独立副本中加 --derive 重建展示表。真实逐窗分、真值、原始传感器数据、模型权重及附件原件留在原授权存储中。

~~~bash
python src/hybrid_tsad/tf_w14/audit.py
~~~

按提交复建交付包，使用原始换行保留登记摘要。

~~~bash
git -c core.autocrlf=false archive --format=zip -o Hybrid-V14.zip HEAD src/hybrid_tsad docs/research_scope.md docs/experiments/tf_w14 docs/experiments/tf_frozen_1220 docs/experiments/tf_local_v13 docs/experiments/tf_calibration_1219/comparison_public.csv docs/experiments/lag_masked/external_comparison/baseline_completion/METHOD.md docs/experiments/tf_pool_1218/MECHANISMS.md docs/experiments/tf_adaptive_v11/PROTOCOL.md
~~~

## 私有环境复现

从已经授权的原项目根目录，准备只读 V6 至 V13 模型、数值输入、原实验结果目录及前次 tf_frozen_1220 三格。使用已有的 ATTR_DOC 和同版本依赖。输出为新的 results/tf_w14，复跑时应在独立副本中进行，不覆盖原登记。模型推理使用 Parents(seed)(x)，x 是固定坐标下 B×C×192 的 FP32 CUDA 张量，缺测以非有限值表示。输出顺序见 model.FULL，前 11 个为 Z0，后 11 个为 F。无需编辑元数据。

~~~bash
set -eu
mkdir -p results/tf_w14
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
f=hybrid_tsad.tf_w14
python -m "$f.tests"
python -m "$f.plan"
CUDA_VISIBLE_DEVICES=0 python -m "$f.score" full2025 & a=$!
CUDA_VISIBLE_DEVICES=1 python -m "$f.score" full2026 & b=$!
CUDA_VISIBLE_DEVICES=2 python -m "$f.finish" public & c=$!
CUDA_VISIBLE_DEVICES=3 python -m "$f.score" full2027 & d=$!
wait "$a"
wait "$b"
wait "$c"
wait "$d"
python -m "$f.replay"
python -m "$f.finish" seal
for job in actual weak controls diagnose
do
    python -m "$f.$job"
done
python -m "$f.publish"
~~~

使用 Python 3.12.13、PyTorch 2.12.0+cu130、NumPy 2.4.6、pandas 2.3.3、scikit-learn 1.7.2、SciPy 1.15.3 和 g++。授权用户如需独立 NumPy 交叉核验，可在 tests 后提供已核验的原型解压目录作为唯一参数。公开审计不执行附件代码。

## 登记与工程检查

1. [原登记](lock.json)绑定 aa05afd、父状态、原封存、窗口、编辑计划、生成种子、比较矩阵和模型代码。[使用的标尺](cuts.csv)逐种子列出，源阈为严格大于。首次任务因清理未使用导入而缺少 banks 依赖，在模型评分前退出。恢复显式导入后重新登记，没有改变条件。
2. 初次原函数复核在 sk_44 使用了整段 44 个末点。历史实现按每片 11 个末点补到 256。未对齐时最大差 4.03×10⁻⁵，超过 2×10⁻⁵ 容差。按原历史首片和补齐方式改正核验调用，保留失败日志，复算全部公开轴。无阈值或统计改动。[变更摘要](padding.json)与 audit.py 可还原原代码摘要。正式复跑直接使用已修复版本。原 67 段、含 SMD 末点共 1,256,374 个不重复评分位置的缓存及原函数检查见 [axes](axes.csv)。
3. [独立回放](replay.json)从旧前向总分在双精度扣回旧项并加新项，比较各首片 67×3×2 组，最大差 4.86×10⁻⁷ 以内。覆盖全部单点和关闭对照。另用 1、8、25、31、38 通道检查合法边与掩码同步置换、首段可见性、缺测断点、零支持、反向累加、跨批次与 CUDA 图输出复制。φ=0、创新尺度等于旧尺度时回归普通后缀统计。测试含重复 ID、并列和不可估的小样本。叠加评估旧历史定义时，封存的模型与评分文件始终只读。
4. 作者原型包 SHA-256 为 e4893a8d66d45b78437119330ef4d1b355ec94f2b406d87f3b95d329d5aed102。逐项核验清单，重跑七张表与原始附件数值一致。三个相关条件各六层、每层 64 个窗口的双精度数学核对中，原型共有的新项最大绝对差小于 1.39×10⁻¹⁴。旧函数计算有效数平方根时显式转 FP32，即使用双精度输入也有约 2.19×10⁻⁸ 的差值。该差异先定位再单列检查。原型中的早期方案未接入模型。
5. [评分封存](seal.json)与[完整复核](complete.json)先于所有真实评价。指标有单项和完整系统两个层级。shared 表示独立统计量，2026-27 为两主种子分别评价后的等权值。父版的原权重不在公开包。真实配对表中，前缀 Z0. 或 F. 只标在差值的第一个条件上时，右侧继承同一父版。interaction 为 D01−Tail−D00+Old。
## 结果定位

|研究问题|汇总或摘要|明细与区间|
|---|---|---|
|同轴真实故障、QUERY、两种告警阈值|[整体](real.csv) · [历史及干预](comparison.csv)|[分段](real_records.csv) · [逐文件](real_files.csv.gz) · [区间](real_interval.csv)|
|设备、时间阶段|[升降和留一](units_delta.csv) · [差值](file_delta.csv)|[逐事件](events.csv.gz)|
|真实错序和范围限制|[汇总](fault_margin.csv)|[分段配对](fault_pairs.csv)|
|受控编辑、持续长度和方向|[覆盖](coverage.csv) · [三域及各域](weak_summary.csv.gz) · [增检](target_delta.csv)|[分段](weak_records.csv.gz) · [文件](weak_files.csv.gz) · [区间](weak_interval.csv.gz)|
|同窗和异背景分差|[汇总](weak_margin.csv)|[分段](weak_margin_records.csv)|
|数值精度和组内还原|[平局](precision.csv) · [质量](mass.csv)|[分段](mass_records.csv.gz)|
|历史误差与末段|[方差和相关性](residual.csv) · [分层](layers.csv)|[分段残差](residual_records.csv) · [分段分层](layer_records.csv.gz)|
|理想任务、时滞与输入干预|[条件表](control.csv) · [历史理想参考](ideal_reference.csv)|[各层](control_strata.csv.gz) · [区间](control_interval.csv.gz)|

压缩表为标准 gzip CSV。空值表示不可估或不适用。weak_summary 的 cross 剔除自身原窗，auc 保留自身，win 含半权并列。控制任务中的正类有时是合法台阶，此时 source_tpr 表示该台阶的误报率。主文所有模型均按原条件报告，未拼接最优结果。

## 成本及独立检查

四张 A40。新增神经训练和拟合为 0 步。[进程计时](cost.csv)中三条全量任务为 494.61、703.84、693.11 秒，公开轴复跑 236.79 秒，独立回放 70.66 秒。五个成功 GPU 进程合计 2,199.01 秒，约 0.611 卡时，最大 PyTorch 已分配显存 5.03 GiB。前一次公开轴校验失败的占用未单独完整计时，从登记至重新启动至多另计 296.44 秒。四项评价进程合计约 248.74 秒，实际并行。登记至最后评价完成约 792.40 秒。以上为进程时间，未折算 GPU 利用率、能耗、开发与附件核对成本。诊断时空组两个负无穷相减触发 NumPy 警告，空支持明确返回 0，质量汇总无缺值，重组分数逐项核对通过。

[公开摘要清单](manifest.json)覆盖原始导出和[导出记录](export.json)。原区间生成器同时列出计划对照和全部对 Old 的差值，Tail、D00 的相同差值出现两遍。公开导出只删除字节完全相同的重复行，三个原文件摘要保留，估计与区间均未修改。公开核验重建四张派生表并逐值对照。私有复跑时先创建空的 results/tf_w14，使用修正后的 finish public 记录补齐信息。新运行时间、目录摘要及登记前后代码版本关系会变化。audit.py 的登记重建针对本次交付，私有重跑应比对指标表的数值。

独立只读审阅由同模型家族 Codex 完成，属暂定审阅。来源、分母、结果、接线、评价类型通过。覆盖项提示单类别段和私有数据边界。真实故障及 QUERY 使用原真值，真实背景编辑为代理异常，理想生成、时滞和协调对照均为模拟。审阅者用公开统计重算 73,516 条区间行中的差值，68,568 个有限值最大误差 1.48×10⁻¹⁴，其余缺估一致。SMD、SKAB 的 624 个区间最大差 2.23×10⁻¹⁶。57,564 个事件结果行分段相加的 AP 最大误差 4.45×10⁻¹⁶。未向审阅者开放私有逐窗数据，单序列的时间块区间无法仅靠公开包独立重建。原始权重、传感器窗口和逐窗评分均需授权研究环境。
