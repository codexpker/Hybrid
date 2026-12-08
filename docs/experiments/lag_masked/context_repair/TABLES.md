# 固定开发包三组结果

实验范围及整组判断见[唯一执行记录](EXECUTION.md)。新结果全部为网络 seed2025。既有三种子外部结果显示样本标准差，旧单次结果及新单种子不填种子标准差。SMD 等权平均全部 28 台，逐机值保留在封存 CSV。新旧目标及旧机制银行均有开发暴露。

| 组别 | 主表 | 配对与原始数据 |
| --- | --- | --- |
| 1. 公共完整方法比较 | [Markdown](table1_public.md) · [CSV](table1_public.csv) · [LaTeX](table1_public.tex) · [训练权限](table1_public_permissions.md) | 原 R0、同权 P 的 raw/repair 和各自选中的 raw/repair Z。旧外部方法有各自训练权限与可用时间。[外部主表](../external_comparison/README.md) · [逐设备四指标与轴](sealed/entity.csv) |
| 2. 同版目标学习 | [Markdown](table2_target.md) · [CSV](table2_target.csv) · [LaTeX](table2_target.tex) · [训练权限](table2_target_permissions.md) | [同轴配对差](table2_pairs.md) · [配对 CSV](table2_pairs.csv) · [配对 LaTeX](table2_pairs.tex) · [逐设备配对](sealed/paired_device.csv) · [SWaT 正常 FIT/SELECT 风险](normal_target.md) |
| 3. 因子与机制 | [raw/repair × quadratic/Huber](table3_factorial.md) · [CSV](table3_factorial.csv) · [LaTeX](table3_factorial.tex) | [原机制](table3_mechanisms.md) · [四指标以外的机制 CSV](table3_mechanisms.csv) · [机制 LaTeX](table3_mechanisms.tex) · [修正与隐藏预测](table3_corrections.csv) · [原 R0 机制参照](R0_mechanism.csv) |

表二包含全部 SMD 的 Z 和 P 同轴结果，新增 U/S 只覆盖 PSM、SWaT，新增 N 只覆盖 SWaT。QUERY 差按同设备、种子和轴计算。表三同时记录系统评分和已知接收变量诊断，修正表区分合法变化、弱变化、附加延迟及持续违规，保留改动坐标与全窗分母。正常源的[选权曲线](source_curves.csv)和[同权旁路风险](normal_source.csv)用于解释学习及前向行为。

[权重与评分银行身份](sealed/identity.json) · [封存清单](sealed/completion.json) · [逐作业用时](sealed/costs.csv) · [逐项复核](verification.json)

```powershell
$env:PYTHONPATH='src'
$root='docs/experiments/lag_masked/context_repair'
python -m hybrid_tsad.lag_masked.context_repair_results --publish-from "$root/sealed" --external docs/experiments/lag_masked/external_comparison --output tmp/context_repair_rebuilt
```

该入口只读取已封存的结果和外部参考，不需要权重、原始观测或 GPU。训练与评分入口见执行记录。
