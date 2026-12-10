# 固定 C 的三种子混合学习与组内 value 对照

[实测、三组表与整组裁定](RESULTS.md)。

C 为当前研发主体，定义见[完整模型](../METHOD.md)。原 R0、完整 MMA A、加法读取 B 和全部历史资产保留各自身份。固定 C 的范围恢复、可见性、分数阶读取、训练目标、优化权限、预处理和五组遮挡窗末评分。研发身份与部署及论文主张独立。

## 混合目标学习

复用封存的 seed2026、2027 各自 A/C 的正常 TEP＋HAI 选中权重。每个种子各运行 PSM、固定 SWaT31 和全部 28 台 SMD，共 120 个普通 U。每个种子和模型另训练一份共享 S，共四份，评分覆盖每个对应目标。U 的目标项为原重构 MSE 与 0.005 倍原生 patch 目标。两者都以 0.5 倍 TEP、0.5 倍 HAI 普通源损失重放。S 省去目标项并保留原源系数与曝光。

所有适配从各自 Z 独立新建 AdamW，同原 2,000 步、全参数、学习率、裁剪及微批。分域 RNG 固定到种子、步和源域，源窗口计划和可见性与匹配 S 一致。目标沿既有 U-FIT 数值窗口计划和独立 RNG。seed2025 的 A/C Z/S/U、F、N 及支持结果直接复用。适配面板按同设备、同种子和同一隔离 QUERY 比较四种效应，SMD 先逐设备计算后在种子内等权宏平均。原 SMD F 合格组仍为 10 台，表中维持 seed2025。

## 组内 value 对照

对每个接收查询、视图、patch 和频带，按物理 lag 与时间切片完整可见性把合法候选分组。保留原 Q/K、合法掩码和组注意力总质量。组内 value 全部替换为该组均值，读取值为

\[
\bar v_g=|g|^{-1}\sum_{k\in g}v_k,\qquad
m_{qg}=\sum_{k\in g} a_{qk},\qquad
r_q=\sum_g m_{qg}\bar v_g.
\]

同组候选的模型读取系数为 \(m_{qg}/|g|\)。单元素组原样保留。空候选仍由原掩码返回零。代码在被遮挡原时间块上先切片，长度 16 的窗口至多跨两个整块，固定 patch、lag 的两端可见位等价于完整可见位型。按完整位型的参考计算校验了实现及 value 梯度。Q/K 通过组总质量学习，value 通过组均值学习。模型仍能学习组间选择和多变量集合表示。匹配训练使用每种子原 MMA warm 和原 C 零输出读取初态，4,000 步、每 200 步正常 SOURCE SELECT、含第 0 步。对照只参加公共评分和原机制。其作用与先前单次置换诊断分开解释。

机制沿 192 点原窗末与五组遮挡。已知 sender/receiver 和真实 lag 仅在评分完成后的诊断中用于索引。记录接收端实际隐藏视图内发送变量的 \(t-\ell\) 是否可见、16 点可见数、正确候选是否在合法集合，以及频带加权的原注意力质量、组质量、有效 value 质量和是否在任一频带居首。部分可见的合法候选可以缺少对应末点。局部诊断和未知位置的系统分数分列。保留原弱变化、传播、延迟及平台银行的开发暴露身份。

## 复现

```sh
export PYTHONPATH=src
CUDA_VISIBLE_DEVICES=0 python -m hybrid_tsad.lag_masked.range_u_repeat preflight
# 为每张可用卡运行一个 worker，各自设置 CUDA_VISIBLE_DEVICES 和物理索引。
CUDA_VISIBLE_DEVICES=0 python -m hybrid_tsad.lag_masked.range_u_repeat worker 0
python -m hybrid_tsad.lag_masked.range_u_repeat_results collect --wait
python -m hybrid_tsad.lag_masked.range_u_repeat_results publish
```

固定 127 个训练、330 份评分银行和 6 个含可见性观测的机制任务。公共和 QUERY 的合法端点并集只做一次模型前向，CATCH 覆盖交集从同一银行复算。全部评分封存后统一打开目标评价标签，独立复算 AP/ROC-AUC。源和目标的训练与权重需使用封存私有资产，投稿表可基于同一目录的全精度 CSV 重建。
