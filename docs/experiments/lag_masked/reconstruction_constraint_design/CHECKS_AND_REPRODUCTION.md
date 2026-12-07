# 设计检查及复现边界

本轮只核对定义和小批次可微图，没有正式训练或目标评分。CPU使用本地Python3.12.12/PyTorch2.9.1+cu130，与原A40数值环境PyTorch2.12不同；未改动原环境或作业。

## 已实际运行

```powershell
$env:PYTHONPATH='src'
python -m hybrid_tsad.lag_masked.projection_contract_checks --output tmp/projection_contract_checks.json
```

入口只构造新的随机初始化完整lag_masked，输入是2×192×3固定合成正弦/噪声批次；不读取TEP/HAI真实数据、目标观测/标签、旧检查点或机制银行。两次Adam更新仅在内存用于图可达性检查，随后丢弃；没有保存模型、创建正规训练端点或注册CLI/队列。

| 核验 | 实测与解释 |
|---|---|
| 原重构合并 | 新辅助reconstruct与原完整前向误差0；没有修改父forward |
| 仅计算新损失、零更新 | 原五mask正式分数误差0，参数未变 |
| 隐藏视图隔离 | 该视图隐藏原值加100，预测、alpha、attention变化均0；互补视图合法可见，不宣称整个合并函数不变 |
| 冻结副本的输入梯度 | 范数约1.65e-4，副本参数无梯度，说明freeze不等于no_grad |
| 独立标量解析核对 | f(z)=.7z+.2,z=1.8；幂等项对(a,b)梯度(.54,.30)，未饱和负距离项(1.46,1)，与autograd一致 |
| 新增路径后续学习 | 首步order梯度0符合原Wo零初始化；第二步encoder/order/read/head均有非零有限梯度 |
| 混合输入范围项 | encoder/order/read/head均有梯度；目标原观测不作MSE或patch正例 |
| 实际函数变化 | 两次丢弃更新后重构最大变化约.0770、五mask分数最大变化约.0231；只作功能核验，不是检测收益 |
| 固定标尺 | 源尺度参数无导数；零标尺落入1e-6下限；收紧负项在界内 |
| 退化反例 | 恒等与常数映射的幂等/收紧项均0；常数对多样正常合成样本的MSE为正。范围约束不提供正常性定理 |

完整精度及本轮代码SHA见[checks.json](checks.json)。小批次标尺.05是明确的测试常数，**未拟合源FIT的a0，也未决定未来实际a0**。它不能用于正式数据评分或说明正常覆盖。

## 已核验与仍未完成

定义级：完整前向、符号、当前副本生命周期、冻结参数与输入Jacobian、source/target/支持数据语义、固定cap、评分及失败解释均写入[合同](CONTRACT.md)。单次同系列新上下文[审查](review-1.md)只判为可证伪假设，不作独立效力/新颖性背书；未达到某个评分不触发模块搜索。

尚未完成：真实源a0登记、真实多源梯度累计吞吐/峰值、四臂源训练/正常SELECT、目标U−Z/S、同Z普通U、同版F、坐标与关系贡献、异常固定点及真实目标尾部的检测验证。本轮禁止执行这些正规实验；[未来清单及粗成本](EXPERIMENT_PLAN.md)不是已完成数字。

checks.json的CPU_process_wall_seconds仅为最新核验函数的内部墙钟，含一次性模型初始化和两步内存检查，不是整个文献阅读/SSH/Git时间。新A40源训练/U/F/目标评分成本为0；没有把CPU小形状时延伪装成A40正式吞吐。

工程新增仅projection_contract.py和projection_contract_checks.py，不修改model.py、engine.py、__main__.py、数据接口、评分或原训练队列；其父文件SHA见[sources.json](sources.json)。不新增正式命令行训练选项，防止文档计划自动启动。第三方论文PDF/代码仅本地阅读，不重新分发。
