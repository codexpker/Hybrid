# 原论文、作者代码与旧路线的差异

这是设计依据与归属核对，不是新综述或性能排名。正式外部主表见[原入口](../external_comparison/README.md)，旧模型及负项均保留。

## IGAD：已取得的证据及可复现范围

正式论文：Sun, Zhou, Li，*Multivariate Time Series Anomaly Detection with Idempotent Reconstruction*，NeurIPS 2025。[正式出版页](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ebba26f4dbcfe7318e4a263c54e9cf42-Abstract-Conference.html) · [正式59页PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/ebba26f4dbcfe7318e4a263c54e9cf42-Paper-Conference.pdf)。本次通过HTTP取得PDF并阅读第4–6页公式1–11；PDF只在本地临时阅读，不随Git重新分发。浏览工具的PDF入口报错/OpenReview要求验证，不冒称两者读取成功；正式站点直接下载成功，SHA见sources.json。

作者实现固定[3ea3abe94e8a5e498108a9e00e6f79b0f901b884](https://github.com/ProEcho1/Idempotent-Generation-for-Anomaly-Detection-IGAD/tree/3ea3abe94e8a5e498108a9e00e6f79b0f901b884)。该版本递归树只有README集成实现、许可证、图片与空目录占位；models没有正式训练模块，README仍注明示例待上传。**可核验README中的实际代码，不能声称完整复现了作者训练程序。**

核对[README代码](https://github.com/ProEcho1/Idempotent-Generation-for-Anomaly-Detection-IGAD/blob/3ea3abe94e8a5e498108a9e00e6f79b0f901b884/README.md#1-the-igad-module)：

| 项目 | 论文/代码的实际操作 | 梯度与本项目处理 |
|---|---|---|
| 正常重构 | 正常输入与其重构的MSE，另保留原模型辅助项 | 本项目保留完整MMA的MSE与.005原生patch项；没有新增异常标签 |
| 幂等项 | f(z)与冻结当前副本f′(f(z))的L1 | 副本参数冻结，输入导数必须保留；u本身也有直接梯度，不能detach两端或整体no_grad |
| 收紧项 | 负L1：f′(z)与f(f′(z))；README复用f(z).detach()作当前第一输出 | 第一输出stop-gradient，只训练第二次映射；与幂等项不是同一反向图 |
| 副本生命周期 | forward先load_state_dict同步当前网络 | 不是旧源教师，不是EMA；本项目每逻辑步同步，跨微批次保持直到该步反向完成 |
| 收紧界 | README使用逐窗1.1×当前MSE、下限1e-6，并用tanh饱和 | 尽管注释说用于定界，代码未detach MSE，故实际存在通向重构误差的梯度；本候选明确改为扩展前正常源FIT固定标尺，不称官方原式 |
| 提案 | FFT实/虚高斯重采样后IFFT实部 | README在batch轴求统计；正文按时间窗叙述，不能当成数值已等价。本项目明确用README的批轴，并不把破坏相位/耦合的提案认证为正常 |
| 随机算子 | 集成代码未明确固定副本和主网络的dropout匹配 | 本项目函数约束三次调用均eval且保留autograd、同一互补mask；正常基础项仍train dropout.2，是掩码工程适配 |
| 混合训练 | 论文以训练样本正常为重构建模前提，并讨论污染/过度泛化 | 不提供“混合每窗都正常”的权限。候选U目标分支只约束函数范围，不对目标原观测作正常重构目标；这是一项待证的项目假设 |

原论文的目标集合以重构固定点表述，不等于证明任意网络的固定点全是正常。本次解析反例保留恒等/常数两类；本项目不继承未经其假设核对的投影、流形或污染保证。

## MEMTO与CAROTS：仅作替代/重合检查

MEMTO：Song等，NeurIPS 2023，[正式论文](https://proceedings.neurips.cc/paper_files/paper/2023/file/b4c898eb1fb556b8d871fbe9ead92256-Paper-Conference.pdf)。正常记忆、门控更新、K-means初始化的两阶段及输入/潜在双偏离是既有设计，不是本候选新颖性来源。核对[作者仓库内存模块](https://github.com/gunny97/MEMTO/blob/5a3287103021c5c7e7cac9377c626cf18bdea50c/model/ours_memory_module.py)：update使用detach的query、门控更新mem，read从detach记忆读取并与query拼接；其状态与本项目“每步同步、无持久正常记忆”的副本不同。该方法训练正常的假设不能自动迁移为未知混合窗口的可信正常标签。**本候选不加入其记忆模块。**

CAROTS：Kim等，ICML 2025，[正式出版页及论文](https://proceedings.mlr.press/v267/kim25aa.html)。核对[作者损失](https://github.com/kimanki/CAROTS/blob/63a41f45a2ae680d5cdbb2d5739e7a11264867cb/models/carots/loss.py)和[破坏增强实现](https://github.com/kimanki/CAROTS/blob/63a41f45a2ae680d5cdbb2d5739e7a11264867cb/models/carots/modeling_negative_augmentor.py)：关系图参与增强子集选择，归一化表示的相似度阈值参与对比损失。它与本仓库关系保持/破坏代理路线有明确主题重合，不应把“关系增强＋对比＋适配”整体称原创。本候选不采样这种代理正负类、不追加关系排序项；其已有公式与本项目正常函数范围约束不同。

## 一张实际差异表

| 参照 | 被约束的对象与正常依据 | 与本候选保留/改变的操作 | 需要验证的差异；不成立时的结论 |
|---|---|---|---|
| 完整MMA原目标 | 真实正常源的遮挡重构与patch匹配 | 基础编码/头/遮挡/评分原样保留 | 同约束的MMA若同样有效，不能归因为新增关系读取 |
| lag_masked原目标 | 同上，加可见输入的FRFT/lag/peer读取 | 不修改读取结构，新增函数范围训练 | 读取是否改变可检测正常集合仍待配对证据，不由attention或MSE证明 |
| retained_increment | 固定源完整函数差，只学学生基础路径 | 不保留其源Delta；所有主参数学习；复制的是当前迭代模型 | 若只挽回旧退化、仍不超过自身Z/S，不能称有效U |
| 冻结read权限对照 | 参数不更新，但encoder/head仍改变增量 | 不进行冻结组合；直接约束完整重构算子 | 需要最终检测/机制收益，不用参数不变代替函数意义 |
| receiver/4c及response_gap | 受保护正常参照、条件响应/联合NLL或受限响应 | 仅保留历史能力参照，不混用权重或分数 | 不把本候选重构约束改称其联合正常密度 |
| source_discrimination、R/G、C880 | 正常与人工编辑的源判别/排序 | 本候选无代理类别、无新分类头，不复用旧剂量 | 不能把新的范围损失下降与旧源代理胜率相互代替 |
| IGAD | 正常重构＋当前复制算子的幂等与收紧 | 直接借鉴；补确定的掩码复合、固定源cap及不自重构的混合U合同 | 至少与MMA+同一约束比较；不是对IGAD原论文成绩的精确复现或新公式主张 |
| MEMTO | 正常记忆条目限制重构 | 只作替代参照，不引入记忆/码本 | 无新增正常记忆原创主张 |
| CAROTS | 因果保持/破坏增强和对比区分 | 只核对与旧代理路线重合，不引入其增强/图或损失 | 本候选不能声称已胜过同结构代理监督，未做该比较 |

当前可辩护的新增**待检验操作**只有：同一遮挡时频—关系重构算子的正常稳定范围约束，及目标分支不把混合观测直接当正常重构标签。已有公式、两阶段本身、参数复制、mask或FRFT名称不单独构成贡献。效力和新颖性目前都没有成立证据。
