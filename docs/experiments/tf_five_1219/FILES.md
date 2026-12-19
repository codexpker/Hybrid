# 证据索引及复现

## 两种复核方式

在仓库根目录设置 PYTHONPATH 为 src，安装 NumPy 与 pandas。运行下列命令复核公开包。默认只读。原始数值表使用未舍入指标，派生表由 audit.py 重建。带 .csv.gz 的文件可以用 pandas.read_csv 直接读取。索引对三个大表记录解压后的内容摘要，对原生 control_effect.csv.gz 记录压缩文件摘要。

~~~bash
PYTHONPATH=src python -m hybrid_tsad.tf_five.audit
~~~

授权归档环境的完整复现顺序见[包说明](../../../src/hybrid_tsad/tf_five/README.md)。依赖历史的固定预处理、目标时间轴、真实标签访问器、VUS 实现、模型与输入银行。私有文件未纳入公开包。独立推理只需父名、种子、阶段以及窗口和有效位。状态名为 Z0/A/B/C/D，阶段为 Z/S/PSM-U/SMD-U。查询主表将本域 U 简写为 U。模型索引区分参数内容与检查点文件摘要，请勿混比。底表生成后可在本目录用 audit 模块的 --derive 参数重建历史比较、四格与汇总，再用默认模式复核。

## 从问题查到表

|研究问题|文件与读法|
|---|---|
|正式运行是否齐全|[配置](../../../src/hybrid_tsad/tf_five/plan.json)、[登记](registration.json)、[父状态](identity.csv)、[完整父探针](parents.json)、[更新](updates.csv)、[权重](weights.csv)、[V9 回执](v9_receipts.json)、[V10 回执](v10_receipts.json)|
|预算、冻结与影响|[成本](cost.csv)、[尝试](attempts.csv)、[评分评价进程](processes.csv)、[时滞修复](repairs.csv)、[梯度](gradient.csv)、[定权后比值](gradient_ratio.csv)、[参数与图位移](movement.csv)、[同权预检](precheck.json)、[逐机关系](relation.csv)、[逐机冻结梯度](device_gradient.csv)、[冻结成本](device_gradient_cost.csv)|
|隔离边界|[单位时间范围](isolation.csv)、[辅助槽](slots.csv)、[两轴覆盖](banks.csv)、[评分分片](shards.csv)、[历史重载](reload.csv)、[阈值与独立推理](thresholds.csv)、[封存索引](index.json)|
|V9 结果|[正式主表](public.csv)、[历史差距](history.csv)、[开发与真实并列](dev_comparison.csv)、[DEV](dev.csv)、[全部消融](overall.csv)、[通道错配](alignment.csv)|
|V10 结果|[90 行正式表](query.csv)、[同父差值](trials.csv)、[五列四格](factorial.csv)、[同权关闭](switch.csv)、[跨域回放](cross.csv)、[参考线](retention.csv)|
|真实统计|[绝对区间](real_interval.csv)、[配对差与分解](real_effect.csv)、[单位](units.csv)、[逐单位差](unit_delta.csv)、[覆盖](coverage.csv)、[片段](segment.csv)|
|事件与恢复|[逐事件](events.csv.gz)、[事件组](event_groups.csv)、[逐段分期](phases.csv)、[按文件分期](phase_groups.csv)、[SKAB 去全域最长](skab_without.csv)|
|受控机制|[总表](mechanisms.csv)、[噪声](noise.csv)、[分层](strata.csv.gz)、[区间与干预](control_interval.csv.gz)、[四格分解](control_effect.csv.gz)、[图、残差与接收归因](controlled_graph.csv)|

## 字段约定

- real_effect 和 control_effect 中的 panel=public 是 V9，within 的 start、extra、delta、gamma、overall、adapted 依次表示 Z−Z0、S−Z、U−S、U−Z、U−Z0 起点、U−Z0 的 U。panel 为 Z、S、U、U-S、U-Z 时，effect 给四格差，pair 为 BA、DC 或 I 的行按 total、score、trajectory 给同权分解。区间 lo/hi 为分位边界，draws/invalid 为有效和无效次数。
- 固定 Z 阈值用 fixed，低出口共同阈值用 shared，分别对应 calibration=Z 和 low，其余正常源阈值按各状态重算。经验工作点由 fpr5 和 tpr_at 给出。未定义项留空，无正例或无完整正常窗口时不填零。SKAB 按片段去最长均无 AP，单独的 skab_without 是全域仅删除一个事件的敏感性结果。
- 受控表的 n 是每个分层或银行背景数。new8 和 timing_new 分别为新增弱变化与双向。源阈值对合法变化的越线读对应类别列，例如 step 的 legal_step_both 读 source_tpr。这里描述合法变化被报警的比例。both_correct 只在双向配平有定义。图表中的 receiver 是 H1 全位置修正减屏蔽接收位置修正。干预表 reference=raw 表示与未换片段的同权结果配对。
- 事件 ap 是已乘宏权重的贡献。early、mid、late 以事件内索引 32 和 191 分界，after192 单独从偏移 192 起算。rank、onset、sustain 和 recovery 是记录内全体末点百分秩，相应 pct 字段相对同记录正常点。alarms 为恢复越线总点数，initial 和 longest 为起始和最长连续越线长度。跨文件 event_groups 的 longest/others 以每个片段的最长事件为界。分组统计对事件等权，AP 贡献求和。
