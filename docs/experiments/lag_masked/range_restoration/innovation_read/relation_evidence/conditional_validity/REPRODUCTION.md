# 复现入口及结果字典

本目录的 [PROTOCOL.md](PROTOCOL.md) 在连接匹配成绩之前单独提交于 [3957263](https://github.com/codexpker/Hybrid/commit/39572634be6067e58b2411de97b142a81969b306)。[父研究记录](../REPRODUCTION.md)和[父索引](../index.json)对应 2ea0758。后续的末点分差恒等式、额外边际平衡诊断和 AP 记账用于解释观察到的结果，未改变事先固定的主匹配、唯一敏感性宽度和评价分母。

## 读表或核对

[离线报告](report.html)可以直接打开。附件内保留本目录、相对路径下的研究源码以及有关的旧记录。无需 GPU 即可从表生成报告。仓库根目录下运行，Windows PowerShell 可先用 `$env:PYTHONPATH="src"` 代替 export。

```bash
export PYTHONPATH=src
M=hybrid_tsad.lag_masked.conditional_validity
CV=docs/experiments/lag_masked/range_restoration/innovation_read/relation_evidence/conditional_validity
python -m "$M.publish" "$CV"
python -m pytest -q tests/test_conditional_validity.py
```

构表使用 NumPy、pandas、mistune 3、BeautifulSoup 4。数值测试另需 SciPy、scikit-learn、PyTorch、torch-frft 和仓库的原统计模块。测试覆盖同距离与足迹排除、因果时间边界与通道排列、并列秩和重复窗口、四格与合并 AUC、事件精确率恒等式、局部记录复建与逆序截断。测试不是新增模型实验。

## 持有原研究数据时重建

从仓库根目录使用完整源码和[原版数据布局](../REPRODUCTION.md)。本研究使用 CPython 3.12.13、PyTorch 2.12.0+cu130、torch-frft 0.8.1、NumPy 2.4.6、pandas 2.3.3、SciPy 1.15.3、scikit-learn 1.7.2。旧输入放在 `results/native_fraction_v1/inputs`，包括各自的 identity 和 numeric。按原数据接口提供评价标签、TEP/HAI 源记录、`results/lag_masked_v1/plans` 和原混合窗口计划。`results/lag_masked_relation_evidence_v1` 下保留原 index.json、模型身份 JSON、源 FIT 和混合代理特征 NPY、test 分片、score 分片、metrics/events CSV 以及 **mechanism/** 下的六读出 controlled 与 syn 文件。根目录的老五读出不含 Uniform，不能替代。各类原始数据、窗口标识、逐窗强度、私有模型和大银行继续按原访问条件保留。

```bash
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=0,1,2,3
M=hybrid_tsad.lag_masked.conditional_validity
# Fresh relative directory for a separate reconstruction
export CONDITIONAL_VALIDITY_OUT=results/lag_masked_conditional_validity_reproduction
python -m "$M" plan
python -m "$M" fields --gpus 4
python -m "$M" summaries
```

三条命令也可合为 `python -m "$M" all --gpus 4`。计划阶段只读取原信号、输入身份、面板边界及事后标签。字段阶段使用 GPU 补取缺项，复算阶段只需要已有私有分析目录与旧银行。默认输出 `results/lag_masked_conditional_validity_v1`。在新的空目录运行，勿将路径设为旧目录。同一运行目录内不改变分片数。保存结果包括 `plans` 的每条原索引与距离、`layers` 的局部视图及未发布的锚点、`bootstrap`/`ranks`/`anchors` 的联合抽样、`tables` 的汇总。只有汇总和摘要进入 Git。输出不包含训练入口。

### 计算顺序

1. `match.py` 在每个记录两轴并集一次计算协变量。正常最近邻用精确最大范数查询，同距依次按欧氏距离和时间打破。任一足迹不重叠的解至多需越过 383 个因重叠不合格的末点。无解记 −1。使用每个病例的同一最邻近对照得到两种宽度。另用穷举法检查 58 个面板中的 1,434 例，包括边界和未配病例。
2. `extract.py` 从以前的 62 个真实 u 分片及 174 份真实分数中复用原值。46,266 个面板内配对涉及 92,532 个窗末请求，跨面板、跨角色和重复使用去重后只需 50,266 份真实 F。三种子共用。另对 510 个 HAI 校准足迹补出原序和逆序分量。受控面板仅按原背景恢复缺失的局部关系量，读取 18 份既有六读出文件。未重新计算神经网络预测。
3. `endpoint.py` 只对相同 50,266 个窗末提取原拟合的共同可见均值。末点恒等式在 `README.md` 中给出。额外平衡诊断用末点一步跳变绝对值和末点偏离前一片均值的绝对值，各取通道 90 分位和最大值，再 log1p，单位沿用原正常分位宽度与 0.05 下限。它们未参与匹配或选权。
4. `proxy.py` 复用三种子正常源 FIT 计划与混合曝光。`mechanism.py` 和 `real.py` 分别取受控与实测对比。`statistics.py` 和 `rank_uncertainty.py` 以同一抽样权重计算分差、胜率和两侧边际合并 AUC，使用精确并列处理。`aggregate.py` 先设备再种子。`audit.py` 与 `checks.py` 核对原身份、量纲、各层得分、逐事件 AP 和表格之间的恒等式。

### 数值与统计复核

- 旧银行索引 SHA-256 为 `f342d2b1e5017aca87de27a322b2fd2a64e83a9c49115538a968b7cf1fc95d11`。核对实际使用的 244 个索引项，另记 18 份受控银行。每个训练种子沿用原 q、κ、w、模型摘要和 HAI 门槛。四张 A40 仅用于张量统计。主提取各工作进程内逐任务合计 8.08、3.52、3.80、4.61 秒，单卡峰值分配不超过 0.995 GB。这些时间不含进程启动、后续末点解释和 CPU 重抽样。
- 局部量重建系统 u 的容差为 2×10⁻⁵。重建受控 E 的最大差低于 2×10⁻⁶。正式组合以旧银行为准。受控原有 864 个 AUC 逐项误差小于 4×10⁻¹⁶，870 个真实逐面板、种子和读出组合核对 AP、ROC 与工作点。VUS 直接取原同轴结果。复算 28 组总体绝对指标与旧 main.csv 的对应行，保留另 22 行历史对照原身份。
- 时间块从记录的第零点起每 1,536 点分组。配对重抽对事件和正常块分别赋共同的指数权重，乘在事件内 1/n 的点权上再归一，两侧边际用同一对权重。给定设备集合先求单机统计，再逐次等权平均。事件或正常块少于两个的设备无单机区间，宏平均区间中固定该机的点估计，见 fixed_sparse。此区间不覆盖设备抽样和匹配规则选择。背景抽样按三批各 96 条记录分开，批内同一编号在 6 个条件中使用同一权重，弱变化按层抽 1,024 个背景。实际以 2,000 次的 2.5 和 97.5 分位报告。无参对比共享抽样，三次模型重复的标准差独立列出。
- 汇总前检查原信号与模型输入摘要、匹配计划摘要、可见性、重组分数、所有旧事件起止和完整阳性分母。实际核对时，重新运行 CPU 分析后首批 46 份 CSV 逐字节一致。`plan_checks.csv` 单列独立抽查记录。不同硬件最后数位可能影响文件摘要，分数核对同时使用数值容差。

## CSV 字典

所有文件在 [tables](tables/) 下。`end / abs / sum / diff` 为四分量。`Time` 为 Time-G + Generic-S，`R0` 为等权关系项，`Relation` 为训练后独立关系项，`Uniform` 和 `E-S` 分别为加入两者的组合。`E-U` 只更新四个 logit。空格表示不适用或共同支持不足。详情见[协议](PROTOCOL.md)。

|文件组|用途|
|---|---|
|[directions](tables/directions.csv)、[proxy](tables/proxy.csv)、[proxy_scale](tables/proxy_scale.csv)、[proxy_stages](tables/proxy_stages.csv)、[head](tables/head.csv)、[holdout_identity](tables/holdout_identity.csv)|三类面板方向、分源/曝光诊断、q 与 κw 分解、HAI 归约、头部初始等权梯度与各阶段权重、截断代数核对。initial_grad 在各阶段行重复列出同一初始源导数|
|[mechanism](tables/mechanism.csv)、[逐层原数](tables/mechanism_strata.csv)、[种子](tables/mechanism_seed.csv)、[分组](tables/mechanism_groups.csv)、[lag](tables/mechanism_lag.csv)、[噪声](tables/mechanism_noise.csv)、[可见性](tables/visibility.csv)|同背景判别。view 先逐掩码算统计再平均，local 先平均掩码再算统计，system 对所有通道作原归约。方向 EL−EE、LE−LL 和弱变化正负分别保留|
|[机制标尺](tables/mechanism_scale.csv)、[配对变化](tables/mechanism_contrasts.csv)、[配对 AUC 区间](tables/mechanism_auc_contrasts.csv)|层间和读出之间的实际差异|
|[coverage](tables/coverage.csv)、[balance](tables/balance.csv)、[event_support](tables/event_support.csv)、[plan_index](tables/plan_index.csv)、[plan_checks](tables/plan_checks.csv)|覆盖率及未配事件、匹配前后协变量、摘要与穷举核对。gap_all 对全部事件，before 对支持点和全正常池，after 对支持点和匹配对照|
|[matched](tables/matched.csv)、[逐种子](tables/matched_seed.csv)、[cluster](tables/cluster.csv)、[contrasts](tables/contrasts.csv)、[contrast_seed](tables/contrast_seed.csv)|win 是同对胜率，auc 是事件等权的两侧边际合并 AUC，event_auc 先在事件内交叉比较再均值，point_win 为匹配点等权。配对差按行名左减右。统计重复的 std 使用 n−1|
|[SMD](tables/SMD.csv)、[分布](tables/device_summary.csv)、[单机种子](tables/device_seed.csv)、[配对](tables/paired_seed.csv)、[单机区间](tables/device_interval.csv)、[AUC 区间](tables/device_auc_interval.csv)|逐机两种宽度。完整 AP 在两种宽度重复列出，仅作定位，不按匹配集重算。胜负与前三正增量集中度按三种子配对均值计算。view、channel 为全部同名通道诊断，未给出虚构局部真值|
|[endpoint](tables/endpoint.csv)、[endpoint_units](tables/endpoint_units.csv)、[event_pairs](tables/event_pairs.csv)、[cases](tables/cases.csv)|原末点分差的锚点与发送偏移贡献、事后边际平衡、匹配事件和预定代表案例。未配事件见 event_support|
|[full](tables/full.csv)、[full_seed](tables/full_seed.csv)、[distribution](tables/distribution.csv)、[source_scale](tables/source_scale.csv)、[readout_adaptation](tables/readout_adaptation.csv)|完整 prevalence 下的原公共与 QUERY 指标、正常分布与源参考、读出 U−S。fpr 和 tpr 使用原冻结阈值，tpr5 通过带标签的经验 ROC 取值。完整正常足迹另报 clean_fpr|
|[逐事件](tables/event_rank.csv)、[逐设备归因](tables/attribution.csv)、[宏平均](tables/full_changes.csv)|事件的百分秩、精确率变化和 AP 加和项，按完整评分面板拆分为有支持和无支持点|
|[引用摘要](tables/reused.csv)、[局部恢复](tables/extraction.csv)、[受控复核](tables/rebuild.csv)|实际使用的冻结文件身份及缺失字段的恢复误差，不含权重和原始信号|
