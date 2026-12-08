# 12月8日核心开发执行记录

状态：**实际运行中，尚未完成，不是整组结果交付。** 接续8598f9e，用户已授权执行12月7日登记的同一定义。没有更换损失、系数、评分或机制强度，也没有N/F、其他种子或坐标搜索。原[外部主表](../external_comparison/README.md)保留，不重训外部方法。

## 复用与固定规模

[实际复用核对](runtime_reuse_audit.json)：M0/R0的源初态与本轮从共同warm建立的对应结构逐张量完全一致；warm SHA为29c4e4fe0d23419b308f3ac84ba1ff539570b3953efbbe695968f93e5fcbf199，扩展计划SHA为a518abb8fc3fdaaf2c6e9d8ca8171a4398d4eba1dc72df77063070c2532b17ba。原正常SELECT规则及实际选权分别为M0的3800、R0的4000步。原30任务U及共享S均完成2000步，保持旧身份。原银行与新银行在最终收集时再逐项核验numeric/计划/评价轴及SHA，只有相容行才进入严格配对。

固定新增：2源训练、90个U和2个共享S，共94训练端点；210份核心评分银行；94份原机制评价（两个Z、92个U/S端点）。四卡队列共398项，不按检测结果跳过。源完成后按依赖自动释放其U/S及评分，不等待另一源的公共AP。推理batch64，训练统计微批次固定4，源有效批量每源16，目标阶段目标16/每源8。

## 真实标尺与检查

[正式标尺](runtime_calibration.json)由共同扩展前模型、两源正常FIT各256窗、固定mask及完整W192足迹得到：a0=0.6304123401641846，固定cap=1.1×a0（浮点运算日志保留原精度）。没有使用设计轮的合成0.05，没有目标重定标。

[真实批次检查](runtime_real_checks.json)覆盖M1/R1的两源正常批次及PSM/SWaT合法U-FIT；记录I/T/J、分项梯度、d/a与饱和比例、峰值显存及相同新建Adam状态下的实际更新差。探针副本被丢弃，未写回正式轨迹。早期目标探针统一使用1e-3作强度检查，并非正式U的lr1e-4；因此另登记了在各自实际选中Z上、lr1e-4且两边完全相同源重放的目标更新探针，自动在源完成后运行，不能把早期探针位移直接当作正式U更新量。

副本在每个逻辑步开始同步一次，跨全部微批次冻结；输入Jacobian保留，收紧第一输出detach，函数约束eval后恢复基础train。Fourier提案用独立CUDA生成器。数据窗口、父预处理和发布时刻沿原程序。设备比对错误和下述目标随机流错误均作为工程修复记录，不改变损失、系数或评分。

## 目标随机流修复及产物隔离

约束前向关闭dropout，因此最初实现没有消耗普通目标前向的dropout随机数，导致同一步内第二个及后续微批次的目标mask与旧普通U不一致。正常源前向仍先执行原L0，故两条源训练、共享S、Z评分和普通自重构U不受这一问题影响。

修复仅重放原MMA的26次dropout随机数消耗：使用丢弃的零张量，不增加真实数据曝光、模型参数或损失；不改变J关闭dropout的定义。[真实PSM/SWaT/SMD批次核验](runtime_rng_replay_check.json)及[连续四个目标微批次核验](runtime_rng_four_microbatch_check.json)覆盖M1/R1，确认所有mask、反向后的CUDA与CPU随机状态和原普通前向一致。该检查不是检测收益证据。

修复前已运行的五个M1约束U（PSM、SWaT、machine-1-1/1-2/1-3）等待完成后整体移入独立尝试归档，保留权重、Adam、曲线及已有评分/机制，不混入正式匹配结果。它们随后从同一Z重跑；没有依据目标结果挑选重跑。其额外成本单列计入，正式94端点不变、实际训练尝试至少99次。[完整路径映射](runtime_rng_archive.json) · [修复后代码哈希与恢复记录](runtime_rng_resume.json) · [当前登记](runtime_registration.json)。

等待所有当时活跃的正式作业完成并封存后，才停止本轮自己的空闲worker并部署修复；其他项目及可复用源/S/Z均保留。四卡于12月8日12:17（上海时间）恢复。修复前后运行文件身份分别留档，不能将其写成从未变化的一次部署。

## 实测进度与时间边界

启动初期实际M1为200步/106.92秒、R1为100步/106.64秒（含正常SELECT及共享卡竞争），分别约.535/1.066秒每源逻辑步；是当前测时而非完整端点用时。源训练总量粗投影约1.8进程小时，两臂并行的尾部约70分钟。U与评分的实际吞吐尚待源完成后测量；当前仍采用原核心57–124 A40进程小时的宽估计，不能用源测时替代U/评分或承诺独占四卡墙钟。四卡同时有其他项目，不停止它们。每项completed/failed回执及训练曲线记录实际时间，整组结束后再汇总，诊断启动/重复开销另列，未测部分不补造。

两条源均完成4000步，正常SELECT均选中0步，固定4000步终点及全部风险曲线保留。0步继承已训练的共同warm，并非全随机网络；不能把未选中的源端学习记为正式Z的收益，也不为4000步终点新增目标评分矩阵。M1共享S已完成2000步，其余目标训练和评分继续；绝不改变选权或取消U。没有新公开检测结论。原定12月11日审阅和12月12日总结保持，实际缺项如实更新。

12月8日13:47起，对GPU2/3增加两个独立worker领取同一登记队列中的不同作业，共六进程使用原四张卡。此前十次SM采样约30–40%，新增并行后约94–97%，显存和主机内存充足；首600步约38秒/100步，与单worker的约37–38秒/100步接近，说明这两张卡的聚合训练吞吐增加。没有改变训练/提案微批次、随机流、参数或端点数。GPU0/1的其他项目不受干预；后续读取模型的实际竞争开销继续按作业回执计入。六进程不等于六张物理卡，进程小时不能直接除以四当作已测墙钟。

约16:00其他项目自行结束后，GPU0/1十次SM采样约35–60%、各约2.1GB显存；随后同样各增加一个独立worker，形成原四卡八进程，SM约97–100%。没有停止其他项目或调整统计批次。18:09已完成全部94个正式训练端点，评分与机制仍在执行，尚未进行新目标指标裁定。

[新增训练资产核验](runtime_training_seal_audit.json)逐个检查94个新端点：预算与种子、固定a0、完整主模型参数均在优化器、初始Adam状态为空、最终权重有限。全部92个U/S的初始模型张量与各自选中Z逐项完全一致，既未继承源Adam状态，也未从另一个目标端点续训。检查为独立CPU副本，不写回模型、不读取QUERY标签，不是检测有效性证据。两源实际选权仍为0，不改选权规则。

## 可复现入口与自动收集

数值工作区沿用原环境/合法资产；部署是带文件哈希的包目录，不冒称它是Git checkout。原训练与模型文件不修改。

```sh
python -m hybrid_tsad.lag_masked.projection_run --audit
python -m hybrid_tsad.lag_masked.projection_run --check
CUDA_VISIBLE_DEVICES=0 python -m hybrid_tsad.lag_masked.projection_run --worker 0
CUDA_VISIBLE_DEVICES=1 python -m hybrid_tsad.lag_masked.projection_run --worker 1
CUDA_VISIBLE_DEVICES=2 python -m hybrid_tsad.lag_masked.projection_run --worker 2
CUDA_VISIBLE_DEVICES=3 python -m hybrid_tsad.lag_masked.projection_run --worker 3
python -m hybrid_tsad.lag_masked.projection_run --status
python -m hybrid_tsad.lag_masked.projection_probe
CUDA_VISIBLE_DEVICES= python -m hybrid_tsad.lag_masked.projection_results --wait
```

后三类已接入本轮运行，不需重复启动。所有398项封存前，最终CPU收集器不读取目标评价标签；之后才计算四指标、全部SMD28宏平均/中位/胜负/集中度和PSM/SWaT全事件。公布的是全精度CSV及对应Markdown/LaTeX；当前没有这些新检测数字，不能以本记录冒充四组实数表或方法成立。

封存后从公开CSV在另一个干净目录重建表格，并将既有外部正常/冻结/混合权限面板与核心四臂并列：

```sh
PYTHONPATH=src python -m hybrid_tsad.lag_masked.projection_results \
  --publish-from <sealed-published-directory> \
  --external docs/experiments/lag_masked/external_comparison \
  --output <new-empty-directory>
```

该入口仅导入公开表格依赖，不要求私有权重或训练模块；校验原封存清单、全部任务评价轴和正例分母，拒绝覆盖输入目录。历史三种子与当前单种子分别显示，CATCH原生尾部交集补表仍独立，不复制其AP到当前原轴。入口已完成导入/语法检查，完整数值复建须等本轮封存后执行；不能提前写成已通过。当前远端收集进程仍使用登记中的原收集代码哈希，新增CSV后处理代码不会热替换活跃训练或收集进程。
