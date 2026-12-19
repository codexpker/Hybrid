# 研究定型对比总表

[完整公开指标](comparison_public.csv) · [完整 QUERY 指标](comparison_query.csv) · [系统受控指标](comparison_control.csv) · [可复用外部基准](external.csv) · [输入输出校验](comparison.json)

主表为相同训练种子 2026、2027 等权均值，CSV 另列 2025 和每次结果。检测表均保留 AP、ROC-AUC、VUS-PR、VUS-ROC，下面只摘 AP。公开与 QUERY 部分时间重合，禁止相减后当作适配增量。SMD 每机等权、SKAB 每文件等权。所有实验使用各自归档的输入权限。相同评价轴无法抵消训练和预处理权限差异。

## 原公开全轴

|方法|PSM|SWaT|SMD|SKAB|
|---|---:|---:|---:|---:|
|Time-Generic|.49361|.71657|.49124|.65857|
|DN-Read|.49400|.71883|.49369|.63083|
|原 TF|.43969|.73811|.28049|.52934|
|B0|.48302|.75853|.34760|.54411|
|B2|.47190|.76002|.35823|.53467|
|**最终 B3-Z**|**.47179**|**.75999**|**.35906**|**.53565**|

复用[历史逐文件结果](../lag_masked/range_restoration/innovation_read/preserved_own_read/by_file.csv)与 [V6 面板](../tf_pool_1218/panels.csv)。四域没有新增目标学习。训练使用源数据，保留历史标尺权限。PSM [611,87744)，SWaT [495611,944856)，SMD 合计 688,660 点，SKAB 33 文件按原可评片段。相对原 TF，B3-Z 提高 .03210、.02188、.07857、.00631。以原 TF 至 DN-Read 间差为分母，PSM 追回约 59.1%，SMD 36.9%，SKAB 6.2%，SWaT 原 TF 已更高。B3-Z 对 DN-Read 分别 −.02221、+.04116、−.13462、−.09518。V8 不在含 ADAPT 的全轴报告目标适配成绩。

## 隔离 QUERY

|方法与访问范围|PSM|SMD|
|---|---:|---:|
|Time-Generic 源版本（旧 S）|.50624|.53767|
|Time-G 旧混合 U|.48096|.52861|
|DN-Read-Z|.50351|.54416|
|DN-Read 混合 U|.49671|.53662|
|原 TF|.43064|缺尾点|
|**B3-Z**|**.48387**|**.41392**|
|V7-S / S-extra 源代理|.48269 / .48290|.40257 / .40459|
|V7-U 混合代理|.48259|.39306|
|V8-S-pool / S-local 源统计|.52683 / .52683|.49832 / .49804|
|V8-U-pool / U-local 混合统计|.52169 / .52169|.49841 / .49804|

[Time-G](../lag_masked/range_restoration/innovation_read/time_adapt/by_seed.csv) 旧 S 与 G-M0 对齐，旧 Z 为其前身，二者在机器表中分列。[DN-Read](../lag_masked/range_restoration/innovation_read/dn_read_adapt/by_seed.csv) 旧 Z 与原冻结版本逐种子对齐。旧 U、V7-U、V8 的优化和预算不同，同轮匹配对照承担归因。原 TF 只对 PSM 从 V6 既有 T0.raw 分数完整切片，逐点核对同切片 B3 与 V7 的 Z。SMD 原 TF 未补算 2,652 个尾点。V8-U-local 比 DN-Read-Z 高 .01818、低 .04612，不能据此将 V8 用在某一域。

## 受控系统 AUC

|方法|双向时滞|原始弱 8|独立弱 8|
|---|---:|---:|---:|
|Time-Generic|.55031|.50140|缺|
|DN-Read|.61549|.50202|缺|
|原 TF|.93616|.51506|.51491|
|B2|.92787|.51307|.51273|
|**B3-Z**|**.93054**|**.52151**|**.52116**|
|V7-PSM-U / SMD-U|.93192 / .93275|.52248 / .52303|.52215 / .52276|
|V8-PSM / SMD 均值|.86635 / .86323|.50503 / .50546|.50482 / .50523|

旧系统仅对齐已有历史控制任务，独立确认背景属于 V6，完整方向见 CSV。真实数据表不能用这里的 AUC 补缺。V8 源校准仅按预案用于真实 QUERY 对照，没有其受控结果。

## 外部参照与可比性

|公开方法|已存权限和次数|PSM|SWaT|SMD|
|---|---|---:|---:|---:|
|DADA|官方冻结单份，正常训练标尺|.39664|.50777|.41522|
|TimeRCD|官方冻结单份，FIT 标尺|.30321|.21739|.47404|
|TimeRadar|官方冻结单份，正常标尺|.49407|.73418|.44502|
|LEFT|目标正常训练单份|.57741|.54388|.49928|
|PCA|目标正常 FIT 确定性|.53469|.71441|.37291|
|Anomaly Transformer|目标正常，2025|.28077|.12250|.05152|
|GDN|目标正常，2025|.41555|.12704|.42020|
|TranAD|目标正常，2025|.45920|.11913|.39621|

[外部明细](external.csv)保留时间轴、模型权限、上下文、输出可用时间、种子类型和来源。按[旧登记](../lag_masked/range_restoration/innovation_read/clean_read_ablation/external_registry.csv)逐任务核对首末点及正例数。CATCH 仅在其交集轴单列，SWaT 终点 943512。LEFT 和部分冻结方法有回看或出分延迟。单份与 2025 结果仅供定位。未找到这些外部方法同权限的两主种子全轴、SKAB 或对应受控结果，不作显著性排名。

[旧 QUERY 外部记录](../lag_masked/external_comparison/supplemental_entity.csv)中，LEFT 加项目回放在 PSM 为 .59408，两适配种子共用一个目标正常父权重。TimeRadar 骨干加项目续训仅 2025，Z 为 .49076 / .50868，U 为 .50051 / .52929。另有[正常训练 PCA](../lag_masked/external_comparison/normal_query_reference.csv)在 SMD 为 .43719。各表区分项目续训与原作者方法，未把单次或历史三次平均冒充两种子配对。

复建以 [axis_registry](../lag_masked/external_comparison/axis_registry.csv) 为公共及隔离轴索引，[交集清单](../lag_masked/range_restoration/innovation_read/clean_read_ablation/axes.csv)为 CATCH 索引。未新增外部训练或重新调参。
