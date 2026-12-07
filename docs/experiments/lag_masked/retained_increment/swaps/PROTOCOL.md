# 固定权重的基础重构／读取增量交换

本项仅解释旧端点的函数变化，不是部署候选、匹配重训消融或逐域选型。公开完整方法比较仍为主表。所有目标及既有机制银行已有开发暴露。

## 对象与信息权限

固定开发种子2025的同一完整源Z和旧全参数目标端点：SWaT N/U、PSM U、全部SMD28 U，共31个诊断任务。沿用原始QUERY、预处理、W192足迹、五组互补遮挡和窗末发布时间；不训练，不使用QUERY决定公式、目标、设备或读出。

对一个合法遮挡视图，令源/目标完整重构为F_Z/F_T，同权旁路读取的重构为B_Z/B_T，重构坐标中的增量为Delta_Z=F_Z−B_Z、Delta_T=F_T−B_T。分别评价：

| 银行标识 | 重构 | 固定的解释 |
|---|---|---|
| source_base_source_delta | B_Z＋Delta_Z | 精确源函数参照（仅浮点重组误差） |
| target_base_target_delta | B_T＋Delta_T | 目标完整重构，改用Z的评分embedding |
| target_base_source_delta | B_T＋Delta_Z | 在旧目标基础路径上换回源增量 |
| source_base_target_delta | B_Z＋Delta_T | 在源基础路径上仅代入旧目标增量 |

**四个诊断一律用Z的共享patch embedding计算余弦项。** 每点正式形式为变量平均的绝对重构误差＋patch余弦偏离，再平均五组预固定遮挡。原始patch只用于完成预测后的损失/评分参照，不进入对应隐藏视图的预测。

额外`target_native_score`只核对旧目标模型采用自身embedding的原银行，明确为第五行历史评分参照，不能混作上述四种固定Z embedding函数。`source_native_score`只核对原Z银行，不另作方法排名。四函数的绝对项、余弦项AP/ROC分别计算；AP不作加法归因。

## 计算和封存

每个模型、每个视图各运行一次masked encoder，分别经同一个eval head计算完整和旁路重构；互补视图的隐藏表示不互相传递。源与目标均eval、全部参数冻结。每次批量推理同时得到四种重构，仅保存末点评分向量，不保存QUERY稠密表示或重构。

实际调用链是`source_view_components`：原坐标先遮挡→该模型的编码→同视图read→完整head及旁路head。源增量始终取源模型自己的encoder/read/head，目标增量取旧目标模型自己的链；没有用学生hidden喂源read。掩码由原`evaluation_masks`生成，位置无新增可见信息。状态哈希前后相同；源及目标原生分数均与已封存银行核对，容差1e−5。

31个`receipt.json`及对应银行全部封存后才导入目标标签进行CPU分析。完整QUERY的四指标、正常足迹/事件分布、全部事件排名、同设备函数差分别报告。事件端点、完整192点正常足迹及端点正常但历史交叠事件分开；正常分位数不是工作点误报率。SMD每台先计算，再等权宏平均全部28台，不用部分设备构成完整汇总。

## 解释边界

- 固定Z embedding排除了交换比较中的评分embedding漂移，但不移除基础函数和增量函数之间的共同适应。
- 同权交换改变函数组合，没有匹配重训，不能将收益归结为某个参数块更新的独立因果效应。
- `B_T+Delta_Z`与本轮新训练规则有相同组合形式，但旧B_T不是按新规则训练所得，不能冒充新U端点。
- 对全记录和完整事件计算，不删SWaT长事件，不提供异常变量身份。源增量无论有益或有害都完整保留，不按域开关。

入口：

```sh
# GPU提取，不导入QUERY评价标签
python -m hybrid_tsad.lag_masked.retained_swap --task SWAT --target-mode N
# 只有全部31个诊断银行封存后才可CPU汇总
python -m hybrid_tsad.lag_masked.retained_swap --collect
```

私有输出为`results/lag_masked_retained_increment_v1/swaps/TASK/MODE/`。仅公开全精度指标、身份回执及必要解释，不发布原观测、权重和整条QUERY分数。
