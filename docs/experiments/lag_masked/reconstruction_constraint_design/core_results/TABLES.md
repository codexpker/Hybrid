# 固定核心开发实数表

## 表一与表二

| 表 | 结果与数据 |
| --- | --- |
| 1. 公共外部位置及同轴四臂 | [主表](table1_external_and_core.md) · [CSV](table1_external_and_core.csv) · [LaTeX](table1_external_and_core.tex) · [训练与评分权限](table1_external_and_core_permissions.md) · [同种子四臂](table1_public.md) |
| 2. 隔离 QUERY | [主表及外部参照](table2_external_and_core.md) · [CSV](table2_external_and_core.csv) · [LaTeX](table2_external_and_core.tex) · [训练与评分权限](table2_external_and_core_permissions.md) · [严格配对差](table2_query_differences.md) |

公共与 QUERY 分开。主表保留外部模型各自的训练、归一化和可用时间。CATCH 的尾部交集仍在[专门的共同轴补表](../../external_comparison/catch_common/README.md)。全部当前及相容旧参照的单种子四指标见[逐任务结果](sealed/entity.csv)和[配对差](sealed/paired_device.csv)，SMD 平均、中位差、胜平负与正差集中度见[严格配对汇总](sealed/paired_summary.csv)。PSM、SWaT 的所有 QUERY 事件见[逐事件结果](sealed/events.csv)，另保留[完整正常足迹及事件分布](sealed/normal_event_distributions.csv)。

## 表三与表四

| 表 | 结果与数据 |
| --- | --- |
| 3. 源目标与读取 | [两因素比较](table3_source_reading.md) · [CSV](table3_source_reading.csv) · [LaTeX](table3_source_reading.tex) |
| 4a. 原机制 | [分层宏平均](table4_mechanism_summary.md) · [CSV](table4_mechanism_summary.csv) · [LaTeX](table4_mechanism_summary.tex) · [全分层结果](sealed/mechanisms.csv) |
| 4b. 正常风险及约束作用 | [SELECT 风险](normal_source_risks.md) · [CSV](normal_source_risks.csv) · [LaTeX](normal_source_risks.tex) · [独立固定面板](source_fixed_panel_diagnostics.md) · [该面板 CSV](source_fixed_panel_diagnostics.csv) · [该面板 LaTeX](source_fixed_panel_diagnostics.tex) · [训练项轨迹](sealed/training_parts.csv) |

表三的交互量为 `(R1−R0)−(M1−M0)`，只描述选权后指标差的变化。表四按三套既有银行保留 lag 4/8/16、噪声 0.04/0.4 及原平台、弱变化条件。已知接收变量的评分属于局部诊断，系统评分使用全部变量。兼容旧机制覆盖见[登记](sealed/archived_mechanism_coverage.json)。两源正式 SELECT 使用固定 GPU L0，另列 CPU 固定 FIT/SELECT 面板的源风险、J、残差尺度和饱和率。正常 P99 表示分数分位点。

## 身份与复建

[封存清单](sealed/publication_ready.json) · [训练与评分身份](sealed/identities.json) · [逐作业成本](sealed/costs.csv) · [独立复核](verification.json)

```powershell
$env:PYTHONPATH='src'
python -m hybrid_tsad.lag_masked.projection_results --publish-from docs/experiments/lag_masked/reconstruction_constraint_design/core_results/sealed --external docs/experiments/lag_masked/external_comparison --output tmp/projection_tables_rebuilt
```

CSV 及 JSON 保留远端封存字节。封存清单也记录远端生成的展示文件，仓库保留其中可从 CSV 再生的紧凑版本。命令核对封存哈希与外部评价轴后重建展示表，训练和评分仍需合法数据、原计划和私有权重。
