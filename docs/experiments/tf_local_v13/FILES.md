# V13 底表和复算入口

从本提交 Git 根目录打包。解压后从包根运行汇总校验，默认只读。只在独立副本中追加 --derive 生成派生表。

~~~bash
git -c core.autocrlf=false archive --format=zip -o Hybrid-V13.zip HEAD src/hybrid_tsad docs/experiments/tf_local_v13 docs/experiments/tf_choice_v12/overall.csv docs/experiments/tf_choice_v12/event_groups.csv docs/experiments/tf_choice_v12/mechanisms.csv.gz docs/experiments/tf_calibration_1219/comparison_public.csv
PYTHONPATH=src python -m hybrid_tsad.tf_local_v13.audit
~~~

[模型和完整复现说明](../../../src/hybrid_tsad/tf_local_v13/README.md) · [单状态推理](../../../src/hybrid_tsad/tf_local_v13/inference.py) · [登记配置](../../../src/hybrid_tsad/tf_local_v13/plan.json) · [实现自检](../../../src/hybrid_tsad/tf_local_v13/checks.py)。

公开包含代码、配置、汇总、逐事件统计与摘要。原始观测、逐窗分数、真值序列和权重保留原权限。私有目录 results/tf_local_v13 下 jobs/{seed}/{name}/final.pt 对应 weights 的 final。父 C、R1 文件、训练参照 L、冻结 Scale、初值以及正常源中心与阈值均按种子索引。加载旧模型沿用 results/tf_adaptive_v11、results/tf_choice_v12 以及指向原 V9 的依赖。

## 统计表

以下略去 .csv 或 .csv.gz 扩展名，pandas 可直接读取。2026-27 表示两主种子独立评价后的等权均值，2025 为单列开发复核。

|用途|文件与字段|
|---|---|
|预登记与资产|registration.json、cache.json、receipts.json、weights、thresholds、index.json。index 只登记原始发布底表，派生表经 audit 校验|
|源侧执行|exposure 记录两源共 1,920 个槽，duplicate 为精确重复，near_duplicate 容差为绝对 2e−6、相对 1e−6，unchanged 为恢复编辑与原窗相同。原始编辑通道及私有窗口不公开|
|预算与优化|attempts、processes、cost、training、trace。kind 0–4 对应 TEP、HAI、弱变化、时滞、协调变化。eligible 为正间隔，active 为保持损失非零，lower 为不可消除下界，tiny 各列为全部配对中小于等于指定阈值的正间隔占比|
|封存与复核|shards、history_check、real.json、controlled.json、attribution.json、independent.json。后两者包含居中标尺、独立目录抽检和代码身份|
|真实主表|matrix 是五个条件的主均值。public 和 query 分轴列出各种子，overall 同时列出冻结参照与同权干预。benchmarks 的 focus 为 M，recover 只在相对 C 的原差距为正时计算|
|逐设备与文件|segment、units、unit_AP、unit_delta、coverage、below。drop_best 剔除最佳单元。胜负以主均值判断，both 要求两主种子都胜|
|逐事件与阶段|events、phases、event_groups、stage_totals、stage_interval、stage_effect。AP 贡献可加总，百分秩和阶段 TPR 不能直接相加。事件恢复均值与片段内恢复末点均值分别保留。无可评点时留空|
|分数替换|replacement 为逐记录四种混合分数的结果，decomposition 按文件和域汇总，sensitivity 并列原标尺与 FIT 居中后的两侧贡献，flip 标出方向反转。phase_distribution、phase_summary 按 F 的正常高分前 5%、普通正常、故障与恢复等切片。ordinary 剔除高分及恢复，high_F 和恢复可重叠|
|范围和错排|real_pairs 记录抽样或枚举计数，pair_rates 为文件等权条件比例。retained 为 F 正确中仍正确，lost 为 F 正确中严格反转，fixed 为 F 错误中严格纠正。protected、blocked 为两类中绝对间隔超过 2b 的比例。support 的 skip 统计每窗四尺度中不够两个可错排位置的比例|
|受控系统分|mechanisms、strata、noise、controlled_graph、weak_alerts、weak_counts、weak_hits。v138 对应 V13 的八点偏移。actual_tpr 分母为两方向共 2n，actual_fpr 为 n 个未编辑背景。step 的 source_tpr 为合法台阶误报|
|接收端|receiver_mass 给出编辑场景中真实接收端四尺度的系统质量、局部分和移除贡献。receiver_strata、receiver_interval 分别给出层内和汇总指标。proto 为该通道原始局部原型，local 为修正后局部分，lift 为移除该端 d 的系统分差，without 为移除后的完整分。无接收端真值时不使用这些诊断|
|配对统计|real_interval、real_effect、control_interval、control_effect。value、lo、hi、draws、invalid 分别为点估计、95% 区间、有效与无效重采样数。primary 标示登记的主要比较。interaction 不含 Replay。所有其余冻结干预用于解释，不改变模型选择|
## 单事件敏感性和公开处理

criteria 逐项标示判断，开发种子仅供复核。event_sensitivity 按两个主种子的平均事件贡献差选定同一最大增益或最大损失事件，去除其正点后重新计算 AP。before 和 after 都是目标减参照。绝对事件起止只用于授权环境内对齐。公开 events 和 event_sensitivity 以 panel、domain、task、event_id 对齐，event_id 是记录内按时间从 1 开始的编号。阶段恢复指标仅对有恢复观察的片段有定义，SMD 覆盖 28 台，SKAB 覆盖 29 个文件。

公开 index 包含 45 项，其中原始发布 43 项的事件表已替换为去坐标版本，另加单事件敏感性表和回执。保留私有原表摘要。registration 和 independent 中的代码摘要分别对应训练前登记及独立目录重载当时的文件。之后更新的汇总核验入口、事件敏感性脚本和公开导出脚本见审计记录。
