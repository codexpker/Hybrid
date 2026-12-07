# 滞后对齐的分数阶时频掩码检测：冻结首版定义

本轮解决的问题是：在原时间轴遮挡后，能否通过对齐滞后候选与共同分数阶坐标，让共享重构任务保留对弱变化和响应破坏有用的信息。正常源拟合改善不是检测收益。工作参照仍为4c907711；所有旧模型独立保留。本候选不继承其评分、密度或预测参数。

完整符号、原生对比项的实际class轴与最终窗末评分见[公式合同](EQUATIONS.md)。[架构图](architecture.svg)与此定义一致。

既有 receiver_response_gap 在SMD有独立peer检测正项，继续作为能力参照；本轮不概括成关系信息没有价值。已有后置判别/可读性和创新相关开发尚未建立稳定综合增量。本轮检验完整遮挡重构中可训练的对齐读取，原有失败不被用作新设计已经有效的证据。

## 工程基础及实际新增位置

固定 MMA 上游01ab3687f620e04fd47dba2b8d2d6a345d237c47，MIT许可。使用完整 PatchMixerContrastEncoder：共享16→64 patch投影、三层完整patch/feature Mixer、原门控与归一化；每层按官方方式归一化嵌入。完整头为Dropout(.2)+Linear(64,16)。common_channel不实例化跨传感器Linear；没有传感器ID或数据集头。

W=192，12个不重叠patch，每patch16点。每个变量每次恰好六个patch隐藏，互补视图独立运行。关闭RevIN、位置编码、动态异常过滤及额外增强，保留官方默认门控、LayerNorm与扩张率6。零填充首先发生在原始时间坐标。

新增操作位于完整编码器与共享重构头之间。预测视图的编码记作e(b,c,p)。共同阶次为
alpha(b,p)=sigmoid(MLP(mean_c e(b,c,p)))，MLP宽32。每个patch/视图共享一个阶次。

对lag集合{0,1,2,4,8,16,32}，候选时间为16p+j-lag，j=0..15。片段越出窗口左界则整个候选无效；全部不可见也无效。其余候选的隐藏值为0，16位可见性随输入保留。禁止环绕、插值补历史或读取另一视图。

离散FRFT使用torch-frft0.8.1的16点正交特征基E与固定频率序号n：
F_alpha=E diag(exp(-i*pi*alpha*n/2)) E^T。
每候选先在原时间轴切片，再乘F_alpha；不把分数阶坐标当作物理时间。四个连续系数组，每组保留4个实部及4个虚部。变换参与重构表示，不作为输入概率变换或额外异常分数，因而不声明密度Jacobian。

每频带token由8个系数、16个可见位、lag/32与同视图sender的64维编码构成，共89维。共享Linear(89,16)分别产生key/value，共享Linear(64,16)产生receiver query，四个16维频带偏置。每频带对变量×lag候选执行标准缩放点积注意力。四带权重由receiver编码Linear(64,4)+softmax确定，四个加权16维读取拼成64维，经无偏置Wo后残差加入e。Wo全零初始化。无合法候选时读取严格为0。所有参数与变量数无关。

## 学习对象与唯一评分

预测先完成，之后才计算原始patch的共享嵌入。两个视图只在loss及各位置的masked-only重构拼接处会合；原始隐藏值、另一视图表示均不能进入对应预测、阶次与权重。

L_rec=mean_{b,c,p,j}(x-xhat)^2。每个位置仅取该位置被遮挡的视图，互补覆盖等同有效点数归一。

L_patch直接调用上游contrastive_loss，无增强、无mask_pos；温度0.1，重构与原始归一化patch嵌入组成12×12相似矩阵。保留官方软标签CrossEntropyLoss的实际维度及mean归约，未改写为另外的InfoNCE定义。总目标L=L_rec+.005 L_patch。

每组评价遮挡的逐点证据：
d(c,t)=|x(c,t)-xhat(c,t)|+1-cos(embed(x_patch),embed(xhat_patch))。
cos使用相同完整编码器的共享patch_embedding。系统评分为变量平均，最后对五个固定互补遮挡对的评分取平均。只发布窗口末点；不把窗口内部重构追认为当时可用的在线结果。不同模式、目标和种子不更换评分。最终score后的单调定标没有被用于改变排序。

## Z / U / S / N / F

Z为正常源选中端点。每源模型先训练base4000步，再从该base选中点分叉独立训练4000步；新增分支Wo=0，基础继续臂无新增路径。每臂新建AdamW，lr1e-3、wd1e-4、clip1，固定学习率，无新增warmup。有效每源16窗，两源等权；微批4累积。全部网络训练。每200步及0步用相同固定SOURCE SELECT面板、固定遮挡和两源平均总目标选权，严格较低才替换，保留初态、终点与选中点。SELECT每条原记录均有时间跨度分层采样，不用关系教师资格子集。

U/S/N使用lr1e-4，其余优化规则相同，均2000步固定终点。U每步目标混合16窗、每源8窗，目标项+.5TEP+.5HAI；S同一源计划与系数，仅删除目标项。两者独立从Z开始。N使用已知正常目标FIT，保留同量源重放；正常SELECT只作单列诊断，不给U选权。N同时有同结构源初始化及随机初始化参照。

F/正常支持续训/随机初始化F均独立开始，沿原240步支持计划；正常支持与源重放使用同一基础目标。F额外使用softplus(1+(S_normal-S_event)/a)，不把事件作为正常重构目标。a为各自初始化模型正常SOURCE FIT评分的MAD，下限1e-6，训练前冻结；事件分层权重沿原支持计划归一。排序使用eval模式下完整五组遮挡部署score，可微反传全部网络。正常支持臂仅移除此项。随机F不继承项目源网络学习，但保留合法预处理、正常源重放和其自身源FIT排序尺度；不是完全无源信息。不同臂不通过QUERY选权。

## 权限与可证伪比较

正常源TEP+HAI；目标PSM、固定SWaT及SMD28。原合法全局预处理不扩权限；SWaT沿用既定31列资产，不另外换列。旧数据绑定最早公共端点已大于191，所有输入plan会逐项核验192点完整可用；公共/QUERY分别保留，QUERY公共尾外部分额外评分。F只沿原资格组，192点不足则NA，不补选事件。

结构臂alpha0/alpha1/仅自身变量/仅lag0从同一base选中点匹配训练。动态alpha固定SOURCE SELECT均值、破坏key/value对应只作同权干预。共同变量重编号用于等变检查，不作关系打乱。2025首轮完整开发，base/full补2026和2027；结构臂首轮2025。不按目标选择配置或种子。

本轮不主张新FRFT、attention、掩码或对比公式本身原创。实际需要验证的是：滞后对齐与共同坐标读取是否改变最终系统检测及其目标学习。所有目标和旧机制银行已有开发暴露；新抽样仍是同生成假设的复验。

Self control detail: only self-variable candidates are permitted, and its alpha context uses that variable's own visible encoder state rather than the cross-variable mean. Thus peer information cannot return through order selection. Within a self read all candidates still use the same coordinate. The zero-lag control removes only explicit lag candidates; the original complete temporal Mixer is retained.

W192 support qualification: see [SUPPORT_W192.md](SUPPORT_W192.md). Normal-copy sampling is adjusted within the SAME512 labeled points so the entire reconstructed192-point window is normal. Ranking event/negative endpoints and weights are preserved. Numeric history availability alone is not a normal label.


## 学习阶段与数据权限速查

| 使用方式 | 初始化 | 实际输入与训练目标 | 更新范围 | 停止/选权 |
|---|---|---|---|---|
| 源学习 | 基础网络随机初态；匹配扩展来自同一源选中基础 | 真实正常TEP+HAI，重构+原生patch对比 | 完整网络 | 两源正常SELECT总目标最低，平局最早 |
| Z | 对应源选中点 | 仅前向评价 | 无 | 固定源端选权 |
| U | 独立从自身Z | 混合无标签U-FIT+等系数正常源重放 | 完整网络 | 固定2000步末点 |
| S | 独立从自身Z | 同U的源索引、随机流和系数，删除目标项 | 完整网络 | 固定2000步末点 |
| N | 自身Z或同结构随机初态 | 已知正常目标FIT+正常源重放 | 完整网络 | 固定2000步末点；正常SELECT只诊断 |
| 正常支持续训 | 独立从自身Z | 原正常支持与源重放 | 完整网络 | 固定240步末点 |
| F | 独立从自身Z | 相同正常目标+事件的最终部署分数排序 | 完整网络 | 固定240步末点 |
| 去项目源初始化F | 同结构随机网络 | 相同支持、源重放及自身正常源FIT排序尺度 | 完整网络 | 固定240步末点 |

所有使用方式都按同一五组遮挡及窗末score评价，QUERY不进行先更新后评分。Z仍继承原有合法目标正常scaler统计，不能称为不含任何目标正常信息。随机F保留源正常统计和重放权限，并非完全无源信息；其排序尺度与源初始化F使用同一128/域的正常FIT面板。早期面板数不匹配的随机F单独归档，正式对照重新训练。

内部“基础4000步→匹配扩展4000步”是源阶段的工程与对照安排；论文的两阶段指源学习→目标U或F，不把二者混为新的两阶段贡献。

## 思想、代码与待验证作用

| 来源 | 本版实际操作 | 需要本版证据支持的作用 |
|---|---|---|
| MMA固定官方实现 | 完整common_channel编码器、共享重构头、互补遮挡及原生patch对比 | 新操作相对完整基础是否增加实际检测能力 |
| 自适应分数阶坐标思想；torch-frft数值实现 | 可见编码决定共同alpha；原时间lag切片后做dFRFT | 相对真实训练的时域/Fourier，以及同权源均值alpha是否有增量 |
| 项目的历史/变量交互经验 | 同视图receiver查询在频带内读取sender×lag候选 | 相对仅自身、仅零lag和K/V错配是否有可归因的系统证据 |

本版没有调用官方TimesFM、完整LEFT或TimeRadar编解码器、CDL、十副本及V。先前权重和结果保留原身份。坐标旋转本身不增加信息；正常源学习、梯度可达、代码完整和源拟合下降均不能代替检测贡献。

## 冻结版本的证据状态（2026-12-07）

本合同在完整固定矩阵中保持不变。[RESULTS](RESULTS.md)显示PSM源检测及事件F有可重复局部收益，SMD存在指标与设备取舍；尚未建立动态坐标、正确对应、显式lag各自的稳定独立作用，原弱变化和跨域U/F也未形成完整证据。目标正常N的正常MSE优越仍可伴随较差检测。实现完成与方法贡献分别判断，不按域选择替代读出，不自动替换4c或追加候选。
