# 复算和数据索引

在提交所在项目根目录使用以下命令生成可携带的公开复算包。Python、NumPy、pandas 可完成汇总复核。默认只读，--derive 在独立副本中重建派生表。私有数据、标签、检查点和逐窗评分不随公开包分发，重新训练和原始窗口推理需在授权归档环境中运行。

~~~bash
git -c core.autocrlf=false archive --format=zip -o Hybrid-V12.zip HEAD src/hybrid_tsad docs/experiments/tf_choice_v12 docs/experiments/tf_adaptive_v11/overall.csv docs/experiments/tf_adaptive_v11/mechanisms.csv.gz docs/experiments/tf_calibration_1219/comparison_public.csv
PYTHONPATH=src python -m hybrid_tsad.tf_choice.audit
~~~

[训练及推理说明](../../../src/hybrid_tsad/tf_choice/README.md) · [单状态入口](../../../src/hybrid_tsad/tf_choice/inference.py) · [配置](../../../src/hybrid_tsad/tf_choice/plan.json)。资产根目录为 results/tf_choice_v12，按 jobs/{seed}/{name}/final.pt 和 cache/{seed}/done.json 恢复选择器与中心。同种子模型只读历史 results/tf_adaptive_v11 的 H0 冻结标尺和 Original.11 头，沿依赖加载 V9 C-Z。权重索引列 C 为父状态摘要，R1、L、final 为文件摘要。已归档固定半权、常量化和屏蔽诊断分数。错排仅为需要整条记录的离线对照。

## 表名与读法

下表略去 .csv 或 .csv.gz 扩展名。pandas 可直接读取压缩文件。主均值 seed 为 2026-27，开发复核为 2025。

|内容|表|
|---|---|
|锁定与身份|registration.json、receipts.json、cache.json、weights、thresholds、attempts、cost、processes、index.json|
|逐步和分任务训练|trace、training。kind 0 至 4 分别为 TEP、HAI、弱偏移、双向错位和协调变化。n 是该步偏好配对数。direct 和 pref 为两项损失，active_pref 统计非零辅助梯度|
|封存核验|shards、history_check、shuffle、independent.json、real.json、controlled.json、attribution.json。每条记录已核对切片边界、内容摘要和 V11 顺序|
|正式四格|matrix、public、query、overall。矩阵为两主种子的正式公开均值，public 与 query 分别 48 和 24 行。overall 含所有可用参照与诊断|
|逐单位|segment、units、unit_AP、unit_delta、coverage、below。SKAB 先按文件汇总。drop_best 是剔除最大正向差所在单位后的平均。benchmarks 中 focus 表示 M，recover 为相对 C 的差距追回率，非正分母留空|
|逐事件|events、event_groups、phases。百分秩按所在记录计算，事件贡献加总回域 AP。without 删除最长正例后重算。onset 为首 32 点，after192 为偏移 192 起|
|受控能力|mechanisms、noise、strata、weak_alerts、controlled_graph。v128 为 V12 八点任务。both_correct 为同背景两向都排对。step 的 source_tpr 是合法台阶的误报率|
|配对与交互|real_interval、control_interval、real_effect、control_effect。value、lo、hi、draws、invalid 分别是点估计、95% 区间和有效、无效副本数。交互按同一重采样副本求差。primary 只标记预定对照，解释性对照不用于改选模型|
|分配诊断|allocation、allocation_events、allocation_controls、controlled_graph。q 越大越偏向 F，gap 为中心化两路分差，impact 为 q 乘 gap。各阶段的分位数和离散程度按记录或受控层给出|
|偏好迁移|real_pairs、control_pairs 为逐记录或面板的原计数。对应 _rates 表按组汇总，真实组先等权记录再等权设备或文件。blocked 为严格不可翻正，edge_tie 为可达边界相等，tie 为任一路平局。hit_、direct_ 为对应类型中主候选、Context.Direct 的严格正确率，qsum_、qdirect_ 在原计数表为双方 q 平均值的和，在 _rates 表为条件均值|

生成面板的 J−N 与 legal_step−normal 是合法变化对普通正常的比较。对应 hit 代表前者被排得更高，不能当作故障检出。F、L 分歧时的 q 条件均值仅用于解释模型行为。
