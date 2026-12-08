# 12月8日核心开发执行记录

状态：**12月8日固定核心开发已完成。** 94 个正式训练端点、210 份评分银行及 94 份机制评价全部封存。见[整组判断](core_results/RESULTS.md)和[四组实数表](core_results/TABLES.md)。接续 8598f9e，执行 12 月 7 日登记的同一合同。原[外部主表](../external_comparison/README.md)保留，N/F、其他种子及坐标消融沿既定范围留在本轮之外。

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

两条源均完成 4,000 步，正常 SELECT 均选中第 0 步，固定终点及全部风险曲线保留。第 0 步继承已训练的共同 warm。新公共 Z 评价对应选中点，4,000 步终点只进入源风险诊断。12 月 11 日审阅和 12 月 12 日总结按原日程执行。

12月8日13:47起，对GPU2/3增加两个独立worker领取同一登记队列中的不同作业，共六进程使用原四张卡。此前十次SM采样约30–40%，新增并行后约94–97%，显存和主机内存充足；首600步约38秒/100步，与单worker的约37–38秒/100步接近，说明这两张卡的聚合训练吞吐增加。没有改变训练/提案微批次、随机流、参数或端点数。GPU0/1的其他项目不受干预；后续读取模型的实际竞争开销继续按作业回执计入。六进程不等于六张物理卡，进程小时不能直接除以四当作已测墙钟。

约 16:00 其他项目自行结束后，GPU0/1 十次 SM 采样约 35–60%、各约 2.1 GB 显存。随后各增加一个 worker，形成四卡八进程，SM 约 97–100%。18:09 已完成全部 94 个正式训练端点，18:44:33 封存最后一份评分银行。首次 CPU 汇总因身份记录重复传入 `task` 字段而退出。保留错误和代码身份后，仅修复报告字段合并并重启 CPU 汇总。19:22:52 通过封存检查并生成完整报告清单，权重与评分均复用原封存产物。[CPU 修复回执](runtime_reporting_repair.json)

四卡队列从 10:59:39 到最后封存约 7 小时 45 分。398 项正式 GPU 作业共 42.027785 进程小时，修复前隔离的 5 个训练、3 次评分及 3 次机制评价共 1.558608 进程小时，合计 **43.586393 A40 作业进程小时**。正式成本分为源训练 1.774、U/S 训练 30.911、正式评分 8.802、机制评价 0.541 进程小时。计时包含作业内的 I/O 与共享竞争。修复后的 CPU 汇总另耗约 33 分钟墙钟时间。标定和探针单列在回执，未独立计时的探针不计入该合计。[逐作业成本](core_results/sealed/costs.csv)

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

所有 398 项封存后，CPU 收集器才计算目标标签侧指标。SMD28 保留所有设备，PSM/SWaT 分别保留 50、22 个 QUERY 事件。复核覆盖 510 条同轴结果及 660 条逐任务配对，聚合复算最大差 2.22e−16，独立 AP/ROC 校验最大差 4.44e−16。[复核](core_results/verification.json)

封存后从公开CSV在另一个干净目录重建表格，并将既有外部正常/冻结/混合权限面板与核心四臂并列：

```sh
PYTHONPATH=src python -m hybrid_tsad.lag_masked.projection_results \
  --publish-from <sealed-published-directory> \
  --external docs/experiments/lag_masked/external_comparison \
  --output <new-empty-directory>
```

该入口仅导入公开表格依赖，校验原封存清单中发布所需的 CSV 和 JSON、全部任务评价轴和正例分母。在干净目录已实际重建。历史三种子与当前单种子分别显示，CATCH 原生尾部交集补表独立保留。远端 CPU 封存使用修复回执中的代码哈希，之后的表格格式改动只在本地发布阶段使用。
