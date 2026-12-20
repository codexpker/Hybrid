# 复现与公开材料

## 公开离线包

在提交所在仓库根目录运行以下命令，使用当前提交生成带历史对照的可复建包。在全新目录解包后执行同一校验。仓库中的已压缩 CSV 可直接用 pandas.read_csv 打开。校验只需 Python、NumPy 与 pandas，绘图另需 Matplotlib。正式运行的模型权重、逐窗缓存、标签、私有文献代码和论文未打包。

~~~bash
git -c core.autocrlf=false archive --format=zip -o Hybrid-V11.zip HEAD src/hybrid_tsad docs/experiments/tf_adaptive_v11 docs/experiments/tf_five_1219/overall.csv docs/experiments/tf_five_1219/mechanisms.csv docs/experiments/tf_calibration_1219/comparison_public.csv
PYTHONPATH=src python -m hybrid_tsad.tf_adaptive.audit
PYTHONPATH=src python -m hybrid_tsad.tf_adaptive.figures
~~~

默认校验只读。audit --derive 可在副本中重写派生表。授权环境的原始窗口推理、四卡训练和评价顺序参见[代码说明](../../../src/hybrid_tsad/tf_adaptive/README.md)。独立入口为 [inference.py](../../../src/hybrid_tsad/tf_adaptive/inference.py)，没有数据集切换逻辑。传入的数值须已在归档固定坐标下。完整资产保留在原授权研究环境，相对根目录 results/tf_adaptive_v11。上游 C、Z0、D 与 R1、H1_R1 在 results/tf_five_1219_v9v10 和原依赖目录。新模块按 jobs/{seed}/{name}/final.pt 查找，正常标尺在 cache/{seed}/H0/done.json。weights.csv 区分冻结父状态内容摘要和终点文件摘要。Original 与 Fixed 两行没有新门控权重，off 无头。

## 按问题读取

|问题|文件名，省略 .csv 或 .csv.gz 后缀|
|---|---|
|是否覆盖所有状态|public、query 为逐种子正式行，matrix 为两主种子均值，overall 含所有回放和诊断|
|单位与差距|segment、units、unit_AP、coverage、below、benchmarks。focus 为 SMD 与 SKAB 等权。recover 空值表示参照未超过 C|
|故障阶段|events 的 ap 已按段、文件和域加权。event_groups 是事件等权百分秩、告警率与加总贡献。phases 单列高分正常。contributions 是逐记录、逐阶段的门控与修正分项|
|动态与限幅|distributions 为逐记录分位点。bound 的 protected 是基分差严格大于 2b 的异类对数，同一行基分的四种头共享计数。sat 为有界头修正幅度达到 0.95b 的比例。shuffle 为离线映射摘要|
|受控机制|mechanisms 为逐种子与主均值。strata 为原分层，noise 分噪声，controlled_graph 报告弱变化及四格权重和分量。legal_step 的 tpr 是合法变化被误报的比例。D-J、R-J 的 tpr 是故障检出，1−tpr 是漏检|
|统计|real_interval、control_interval 为绝对值与交换前后配对。real_effect、control_effect 为逐种子及主均值差和交互。value、lo、hi、draws、invalid 分别为原估计、两侧界、有效与无效副本数。主表和诊断分开读。|
|训练与成本|trace_H0、trace_H1 每步梯度为裁剪前范数，task_H0、task_H1 为任务均值，trace 中 penalty 是乘 0.01 前的值。attempts 包含缓存和训练子进程。cost 的 seconds 为任务时长之和，start 与 stop 给出并行时间范围，不能把总和当墙钟时间。processes 记录评价进程退出状态|
|身份与封存|registration.json、precheck.json、statistics.json、receipts.json、thresholds、weights、shards、history_check、independent.json 和 index.json。index 中的 files 仅覆盖研究环境直接导出的底表和核验材料，派生汇总单独重算。|

每个独立重载端点核对 PSM、SWaT、两台 SMD、一个 SKAB 片段以及新增弱变化和时滞的样本批次。完整轴逐点重放的历史参照及分片接缝另有独立记录，不把抽样核验写成第二次全量网络推理。

逐单位 AP 差见 unit_delta.csv，弱异常各方向每千例净检出见 weak_alerts.csv，端点加权阶段均值见 phase_means.csv。图形的 PNG 已归档，运行 figures 同时生成可缩放 PDF。verification.json 和 postcheck.json 分别记录置换与密集事件检查、导出后回读。
