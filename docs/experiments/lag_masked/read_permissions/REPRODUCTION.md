# 冻结read权限对照的运行入口

本项复用b17f78d的同一完整候选、seed2025选中Z及原始数据角色。不改变model.py、data.py、正式loss或score；原隐藏真值隔离、原五组遮挡和窗末可用时间检查继续有效。默认`--update-rule all`保留原路径与行为；新规则独立写入`results/lag_masked_read_frozen_v1`。

```sh
# 独立worker的CUDA_VISIBLE_DEVICES必须分别绑定已核对显存的GPU。
python -m hybrid_tsad.lag_masked.permission_queue --worker 0
# 单个端点的恢复仍使用共享API：
python -m hybrid_tsad.lag_masked adapt --seed 2025 --arm full --mode U --task PSM --update-rule freeze_read
python -m hybrid_tsad.lag_masked score --seed 2025 --arm full --stage U --task PSM --update-rule freeze_read --batch 64
```

队列固定5个训练、6份目标评分、5份机制评价。三个独立worker通过互斥claim执行同一manifest；没有按检测成绩启动U的分支。训练包含与原N/U/S相同的2000步、数据曝光和末端政策。只在read上设置requires_grad=False并从AdamW排除，未在该分支使用no_grad/detach；训练仍通过它反传encoder。父网络状态、原source计划和normal plan逐项核验；S不实例化Target。

每个模型的`permission_initial.json`/`permission_final.json`记录零步state/score等价、fresh Adam、read参数/缓冲状态SHA、优化器排除、对read输出求hidden梯度及实际训练回传。`parameter_change_*.json`记录encoder/head变化。独立固定小面板在0/1/1000/2000步保存五组遮挡均值下的b、Delta及正式score；只作诊断，不选权。这些私有NPZ不是QUERY分布定标，更不改变部署模型。

read权重固定不代表Delta固定：encoder输出、共同阶次的输入以及重构头仍可变化。结果只能解释本次参数权限，不能直接证明某组参数独自造成原退化。旧全参数模型和同权旁路都保持其原身份，旁路不进入正式排名。

全部六份目标银行和五份机制银行封存后，CPU统一评价：

```sh
python -m hybrid_tsad.lag_masked.permission_results
```

该步骤才读取事件标签；四指标使用原实现，AP/ROC独立复核，目标公共轴/QUERY分别保留。全部事件的分数与排名、完整192点正常足迹、正常端点但历史交叠事件分开报告。事件标签不是变量故障真值，高分尾部不是工作点误报率。N保持已知正常FIT权限，不参与U选权。旧F不与本次新权限U拼接。

环境沿用既有PyTorch/CUDA与torch-frft，不安装新的模型包。directory CODE_SHA在进程导入时捕获，新增外部队列或分析模块也会改变目录总hash；应按实际进程回执及输入/权重/模型源码身份解释，不能仅凭目录hash变化推断forward改动。正式旧银行不覆盖、不重标。当前作业与其他项目共享GPU，进程时长不等于独占GPU耗时，实际计时单列。
