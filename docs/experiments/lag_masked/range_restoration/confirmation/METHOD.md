# 固定 C 的匹配源重复与 SMD 适配确认

[整组结果、三组表与裁定](RESULTS.md)。

范围恢复保留同视图读取的方向，并限制重构头输入的幅度绕过。单种子 A/B/C 已显示 PSM、SMD 的公开增量和 SWaT 的指标取舍。本包检验增量在独立训练重复中的可再现性，并补齐同一 C 的 SMD 混合目标学习及少事件支持。前向、损失、选权、窗末评分和数据预处理继续使用[固定方法定义](../METHOD.md)，原单种子[结果与资产](../RESULTS.md)独立保留。

## 固定任务与权限

- seed2026、2027 各复用对应的原 MMA 正常 warm 第 4,000 步选中权重。从各自 warm 匹配续训 A/B/C/D/E/F/G，每臂 4,000 步。真实核验 B/C 初始张量逐值一致，也与相应旧加法读取初态一致。所有臂使用相同确定性 eval 前向、原生 patch 项、全参数权限、正常 SOURCE SELECT 和源计划。第 0 步参与选权。
- seed2025 的七源臂、双域 Z/S/U/N/F 与历史外部银行直接复用。SMD28 新增 A/C 普通 U 共 56 个，沿合法 U-FIT、完整 2,000 步和原普通重放。共享 A-S/C-S 的独立核对覆盖初态、空 AdamW、步数、源计划、分域 RNG 和实际微批遮挡。S 的权重复用，SMD 评分新增。
- 原合格 SMD10 新增 A/C 事件 F 与正常支持各一臂，另做 C 随机初始化事件 F，合计 50 个。正常重构只使用原 512 点正常支持内的 321 个合法末点、正常源重放。事件通过原五组窗末分数的排序项进入训练。随机初始化 F 仍使用合法源正常重放及其自身源 FIT 标尺。SMD18 沿原资格标成 NA。F 面板上的 Z/S/U 使用同一组 10 台。
- 六条新增 A/B/C 源权重运行原机制银行。C2025 的全 QUERY 诊断沿用之前的合法候选内一步轮转。每种 lag、每种完整可见性位型独立编译，单元素组保持原值。置换只作用于 value。编译版与原逐窗规则在 PSM、SWaT、SMD 的固定真实批次上逐值一致，沿同五组遮挡计算窗末分数。

评分对每个新源 Z 的公共轴和 QUERY 取一次边界并集。原轴与 CATCH 作者覆盖交集从同一银行复算。SMD 先在每个种子上逐设备计算并等权平均，再跨三个训练种子计算均值、样本标准差与种子内配对差。设备分布和训练种子离散程度分别报告。适配表使用 seed2025。所有目标与原机制均已有开发暴露。

## 执行、复现与名称

固定登记 14 条源续训、106 个目标训练、582 个正式评分、30 个置换诊断和 6 个机制评价。两份对应 warm 均已核对，无恢复作业。共享 S 通过匹配核对。原工作版本和本轮 C 的结构身份保持各自登记。

```sh
export PYTHONPATH=src
python -m hybrid_tsad.lag_masked.range_confirmation preflight
# 各物理 A40 使用独立 worker，标出相应可见设备。
CUDA_VISIBLE_DEVICES=0 python -m hybrid_tsad.lag_masked.range_confirmation worker 0
# 部署完整 QUERY 置换入口后开放对应诊断。
touch results/lag_masked_range_confirmation_v1/analysis.ready
python -m hybrid_tsad.lag_masked.range_confirmation_results collect --wait
python -m hybrid_tsad.lag_masked.range_confirmation_results publish
```

训练及评分使用私有资产，公开全精度 CSV 可单独重建投稿式 Markdown 和 LaTeX。目标标签只用于评分封存后的评价。
