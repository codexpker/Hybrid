# 12月8日核心开发执行记录

状态：**实际运行中，尚未完成，不是整组结果交付。** 接续8598f9e，用户已授权执行12月7日登记的同一定义。没有更换损失、系数、评分或机制强度，也没有N/F、其他种子或坐标搜索。原[外部主表](../external_comparison/README.md)保留，不重训外部方法。

## 复用与固定规模

[实际复用核对](runtime_reuse_audit.json)：M0/R0的源初态与本轮从共同warm建立的对应结构逐张量完全一致；warm SHA为29c4e4fe0d23419b308f3ac84ba1ff539570b3953efbbe695968f93e5fcbf199，扩展计划SHA为a518abb8fc3fdaaf2c6e9d8ca8171a4398d4eba1dc72df77063070c2532b17ba。原正常SELECT规则及实际选权分别为M0的3800、R0的4000步。原30任务U及共享S均完成2000步，保持旧身份。原银行与新银行在最终收集时再逐项核验numeric/计划/评价轴及SHA，只有相容行才进入严格配对。

固定新增：2源训练、90个U和2个共享S，共94训练端点；210份核心评分银行；94份原机制评价（两个Z、92个U/S端点）。四卡队列共398项，不按检测结果跳过。源完成后按依赖自动释放其U/S及评分，不等待另一源的公共AP。推理batch64，训练统计微批次固定4，源有效批量每源16，目标阶段目标16/每源8。

## 真实标尺与检查

[正式标尺](runtime_calibration.json)由共同扩展前模型、两源正常FIT各256窗、固定mask及完整W192足迹得到：a0=0.6304123401641846，固定cap=1.1×a0（浮点运算日志保留原精度）。没有使用设计轮的合成0.05，没有目标重定标。

[真实批次检查](runtime_real_checks.json)覆盖M1/R1的两源正常批次及PSM/SWaT合法U-FIT；记录I/T/J、分项梯度、d/a与饱和比例、峰值显存及相同新建Adam状态下的实际更新差。探针副本被丢弃，未写回正式轨迹。早期目标探针统一使用1e-3作强度检查，并非正式U的lr1e-4；因此另登记了在各自实际选中Z上、lr1e-4且两边完全相同源重放的目标更新探针，自动在源完成后运行，不能把早期探针位移直接当作正式U更新量。

实现检查只修复了资产比对中CPU/CUDA张量比较的设备错误，没有训练或评分定义变化。副本在每个逻辑步开始同步一次，跨全部微批次冻结；输入Jacobian保留，收紧第一输出detach，函数约束eval后恢复基础train。Fourier提案用独立CUDA生成器，不消耗原mask/dropout随机流。数据窗口、父预处理和发布时刻沿原程序。

## 实测进度与时间边界

启动初期实际M1为200步/106.92秒、R1为100步/106.64秒（含正常SELECT及共享卡竞争），分别约.535/1.066秒每源逻辑步；是当前测时而非完整端点用时。源训练总量粗投影约1.8进程小时，两臂并行的尾部约70分钟。U与评分的实际吞吐尚待源完成后测量；当前仍采用原核心57–124 A40进程小时的宽估计，不能用源测时替代U/评分或承诺独占四卡墙钟。四卡同时有其他项目，不停止它们。每项completed/failed回执及训练曲线记录实际时间，整组结束后再汇总，诊断启动/重复开销另列，未测部分不补造。

目前两源仍在训练，正常SELECT暂时选中0步也合法；绝不改变选权或取消后续U。没有新公开检测结论。原定12月11日审阅和12月12日总结保持，实际缺项如实更新。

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
