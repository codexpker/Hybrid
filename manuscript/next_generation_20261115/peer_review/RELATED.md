# 近邻工作与可主张的技术差异

核验截至 2026 年 12 月 13 日。围绕 masked reconstruction、channel dependence、lead–lag、trainable fractional Fourier、multi-source、test-time adaptation 和方法名交叉检索出版页面、作者全文与官方仓库。下列章节按所链全文编号。代码只作静态比对，未重新运行。未检得可核验 DOI 的论文给出正式会议入口。检索不构成首创性证明。

## 操作逐项对照

|工作和核验位置|输入与变量交互|对齐及变换|训练信号|部署依据与本文的关键区别|
|---|---|---|---|---|
|[MMA，PVLDB](https://doi.org/10.14778/3712221.3712243) [§2.2、§§3.1–3.6](https://www.vldb.org/pvldb/vol18/p798-qideng.pdf)|分块互补遮挡，共用 Mixer 的通道独立路径|按块和特征混合|重构与块对比，另讨论动态过滤|误差和表示差异。论文统一流程有训练均值校正、均方根聚合及平滑。本文的匹配 MMA 与扩展方法都用共同标准化和窗末评分，不是原论文成绩复刻|
|[TimeRadar，KDD 2026](https://doi.org/10.1145/3770855.3818062) [§§3.3–3.5，式20](https://arxiv.org/pdf/2602.19068)|把通道展开，序列信息决定阶次|整段旋转后分块并在变换域遮挡|重构和上下文间隔损失|多次重构的方差及均值平方误差。其预测对象与先隐藏原始读数不同，不能据此指认原论文泄漏|
|[CATCH，ICLR 2025](https://openreview.net/pdf?id=m08aK3xxdJ) [§3 方法及 Anomaly Scoring](https://arxiv.org/pdf/2410.12261)|频率块内学习通道掩码与通道注意力|先对完整序列作 Fourier 变换|时频重构、结构学习与双层优化|时域偏差加频率块偏差。频带内变量交互已有明确先例，本文额外定义每个发送片段的可见样本集合|
|[GDN，AAAI 2021](https://ojs.aaai.org/index.php/AAAI/article/download/16523/16330) [§§3.3–3.6](https://arxiv.org/pdf/2106.06947)|传感器嵌入学习邻域，图注意力预测|过去窗口预测下一点|平方预报误差|中位数及四分位距标准化偏差并聚合。本文无固定节点表，候选由当前视图重新确定|
|[Autoformer，NeurIPS 2021，§3.2](https://proceedings.neurips.cc/paper/2021/file/bcc0d400288793e8bdcd7c19a8ac0c2b-Paper.pdf)|序列子段自相关|FFT 相关，按选中延迟滚动聚合|未来序列预测|不是异常分数。本文在窗内取有界原始片段，保留完整可见性向量，排除越界候选|
|[TFCAD，IP&M](https://doi.org/10.1016/j.ipm.2026.105120) [§§4.1–4.4，式17](https://dumingjing.github.io/files/paper-27_TFCAD/2027-IPM-TFCAD.pdf)|多变量序列与 Granger 关系|提升小波与时序预测|图关系、预测与重构|重构平方偏差。本文读权不能视作 Granger 关系。卷期标 2027，已有线上论文|
|[LEFT，KDD 2026](https://doi.org/10.1145/3770855.3818044) [§§3.1–3.7，式28](https://arxiv.org/pdf/2602.08638)|时间、频率和多尺度 token 交互|分析合成循环及多尺度解码|多尺度重构、循环与路径一致性|循环差异与多尺度误差。本文的 LEFT 对照按 192 点块回看，交集同点不代表同刻可用|
|[CANDI，AAAI 2026](https://doi.org/10.1609/aaai.v40i17.38524) [图2及方法节](https://arxiv.org/pdf/2604.01845)|正常验证参照、到达样本与潜在距离|兼容不同底层检测器|以分数与潜在空间关系筛入适配集|底层检测器评分与在线适配。本文 U 在隔离前缀离线学习，不选择伪正常样本|
|[DACAD，TKDE](https://doi.org/10.1109/TKDE.2025.3569909) [§III-A 至 G，式6](https://arxiv.org/html/2404.11269v2)|源异常标签、目标无标签窗口及注入样本|共享表示与域判别|源监督对比、目标三元组、对抗与中心分类|相对中心的平方距离。本文多源阶段不需要源异常标注，U 不改变重构判据|
|[CARMA，预印本](https://arxiv.org/pdf/2610.15250) §§3.2–3.3，式11|多通道相关表示和时间表示|对跨变量相关结构另施监督|重构、相关矩阵监督与 KL|推理仍用重构误差。相关性受到监督和系统分数识别关系破坏是两个问题。未核实正式出版版本|
|[TimeRCD，ICML 2026](https://proceedings.mlr.press/v306/lan26b.html) [§2、§3.5及附录](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lan26b/lan26b.pdf) [作者代码](https://github.com/thu-sail-lab/Time-RCD)|合成上下文异常和跨变量 Transformer|分块遮挡，依赖周围上下文|异常标签分类和辅助重构|异常头评分，遮挡重构只承担训练信号。冻结权重不保证预训练信息等价|
|本文式1–8|每视图先遮挡，按接收变量、块和频带查询全部合法发送变量与候选|先取不回绕原时轴片段，再用同视图同块公共阶次，显式输入可见性和偏移|等源重构与原生块对比，U 加前缀损失，F 用实际分数排序|仅采纳隐藏视图输出，末点绝对偏差加末块余弦距离，等通道、等五组遮挡平均|

## 代码证据与优先权风险

- [MMA 作者代码](https://github.com/richard-tang199/MMA/tree/01ab3687f620e04fd47dba2b8d2d6a345d237c47) 的 patch_detector.py 与 PatchContrastLayer.py，以及[本地归属说明](../../../src/hybrid_tsad/lag_masked/vendor/NOTICE.md)确认遮挡、编码和对比路径。原编码器已经近单位化。尺度约束采用常规思路，普通 L2 的匹配训练将每域平均 AP 的差距压到 0.000023 以内，不能据公式差异主张独立贡献。
- [TimeRadar 前向](https://github.com/mala-lab/TimeRadar/blob/4e06d0ad2bbe4c7e349c5a230fa5787d186e1eb2/models/TimeRadar.py#L55-L122)可核对展开通道、汇总输入、旋转和遮挡顺序。[可训练分数阶变换](https://doi.org/10.1109/LSP.2024.3372779)及[离散基实现](https://github.com/tunakasif/torch-frft/blob/main/torch_frft/dfrft_module.py)是已有技术。与本文的差别落在候选取样和阶次共享范围。
- [CATCH 作者实现](https://github.com/decisionintelligence/CATCH/tree/3647c69be5eb56649b072596cf89098e689e20c3/ts_benchmark/baselines/catch) 的 models/CATCH_model.py 与 CATCH.py 分别显示变换、通道交互与时频误差合成。[Autoformer](https://github.com/thuml/Autoformer/blob/51c7d416ae120b805fd5beef2f4ccf7de496a6ff/layers/AutoCorrelation.py#L40)可查滚动聚合。[TFCAD](https://github.com/Du-Team/TFCAD/tree/10f4d18d820720c19617cbda190e54135cd30373)可查 TFCAD/model.py 的预测与重构。[CANDI](https://github.com/kimanki/CANDI/blob/28c9679e503832f59e351208cde63657fcb51cad/tta/candi/adapter_candi.py#L166-L196)可查在线选择及下游更新。LEFT 的[作者仓库](https://github.com/DezhengWang/Left)与论文名称有异，细节按论文及本项目实际可用时间解释，未以仓库标题推定版本等价。

## 分数阶与领先滞后近邻的补核

[CIKM 2026，A149](https://cikm2026.diag.uniroma1.it/cikm-program/program.html)和[出版记录](https://doi.org/10.1145/3799682.3840774)用于确认 DCFAD 身份。以下操作逐一来自作者提交 `69df7cf` 的内层 DCFAD 目录。没有取得可逐式复核的出版全文。这里区分实现与论文描述，尤其不按路径名称推测变换轴。

|问题|DCFAD 作者实现|本文完整模型|
|---|---|---|
|阶次|[构造与前向](https://github.com/Jia-xw1/DCFAD/blob/69df7cf59dd4fcabbfdc46b3b5d491068c8a6c2a/DCFAD/model/DCFAD.py#L61-L119)有两个形状为标量的参数 t_alpha、c_alpha，各自以 0 初始化，经过 sigmoid。每条路径内，样本、通道和位置共享一个阶次，训练后输入不会改变阶次。|对每个样本、每个视图、每个片段，用可见编码的通道平均经 MLP 产生一个阶次。该位置所有接收变量、发送端和滞后共享。新增单标量对照只改变这一生成规则。|
|轴和顺序|输入为批次 × 时间 × 变量。可选 RevIN 后，逐通道多核卷积、BN、GELU。时间注意力分支先沿**变量**轴做 DFRFT，变量注意力分支先沿**时间**轴做 DFRFT。变换后分别在对应轴拼接实虚部。|先隔离原始观测，按物理偏移切取可见片段，再沿 16 点时间轴变换，四组系数保留实虚部。|
|可见信息|[注意力模块](https://github.com/Jia-xw1/DCFAD/blob/69df7cf59dd4fcabbfdc46b3b5d491068c8a6c2a/DCFAD/model/crossattn.py)接受可选 mask，主前向没有传入。整窗观测参与卷积和重构。|各视图从输入到阶次及 K/V 均隔离隐藏值。位置可以读取同一窗内其他已到达的可见位置。|
|时间对齐|卷积与注意力利用上下文，代码未枚举物理偏移片段。|以 0、1、2、4、8、16、32 个采样为偏移，排除越界或完全不可见片段。|
|交互|[嵌入](https://github.com/Jia-xw1/DCFAD/blob/69df7cf59dd4fcabbfdc46b3b5d491068c8a6c2a/DCFAD/model/embed.py)及[调用](https://github.com/Jia-xw1/DCFAD/blob/69df7cf59dd4fcabbfdc46b3b5d491068c8a6c2a/DCFAD/model/DCFAD.py#L89-L119)显示，沿时间注意时 Q 来自卷积输出，K/V 来自跨通道变换。沿变量注意时 Q 来自时间变换，K/V 来自未变换的卷积序列。两路投影后按固定系数相加。|同一片段、同一频带内，接收端编码发出 Q，发送者的系数、可见性、偏移及同视图编码产生 K/V。读出经幅度控制后重构。|
|学习与评分|[学习](https://github.com/Jia-xw1/DCFAD/blob/69df7cf59dd4fcabbfdc46b3b5d491068c8a6c2a/DCFAD/solver.py#L72-L148)优化完整重构 MSE，以验证 MSE 早停。[推理](https://github.com/Jia-xw1/DCFAD/blob/69df7cf59dd4fcabbfdc46b3b5d491068c8a6c2a/DCFAD/solver.py#L150-L231)按点对通道平方误差取均值，将完整不重叠测试块铺平。连续分数与二值评价不同，后者使用训练和测试能量合并分位与预设异常比例。|隐藏重构 MSE 和原生 patch 对比项。用原始观测的绝对偏差及共享嵌入余弦偏离，五组互补遮挡平均，窗末发布。|
|维度与训练权限|卷积、时间嵌入及输出层依赖通道数，通道嵌入依赖窗口长度。按数据集拟合和标准化。|共享正常源模型跨变量数，零更新转移使用目标正常缩放。|

**外部比较资格。** [入口分派](https://github.com/Jia-xw1/DCFAD/blob/69df7cf59dd4fcabbfdc46b3b5d491068c8a6c2a/DCFAD/data_factory/data_loader.py#L996)包括 MSL、SMAP、PSM、SMD、SWaT 等。[唯一配置](https://github.com/Jia-xw1/DCFAD/blob/69df7cf59dd4fcabbfdc46b3b5d491068c8a6c2a/DCFAD/config/MSL.conf)为 MSL 的 55 变量、窗长 100、宽度 256、两层、批量 256、8 轮及融合系数 0.5。未提供本研究三域的逐数据集配置、SMD 分机映射或固定 SWaT 通道映射。[PSM 验证输入](https://github.com/Jia-xw1/DCFAD/blob/69df7cf59dd4fcabbfdc46b3b5d491068c8a6c2a/DCFAD/data_factory/data_loader.py#L16-L60)使用测试序列，验证损失未使用测试标签。[SMD 和 SWaT](https://github.com/Jia-xw1/DCFAD/blob/69df7cf59dd4fcabbfdc46b3b5d491068c8a6c2a/DCFAD/data_factory/data_loader.py#L154-L238)以训练尾段作验证，梯度训练仍可见该段。完整块中的前部得分在块末才可用，末尾不足整块也无法直接覆盖。可比复现还需要确定验证权限、配置与逐设备训练、评分时间戳及末段交集。自行改为逐点滑窗与独立选权会得到项目移植版本。三域主表不新增 DCFAD 数字。本文的单标量对照同样不能代表 DCFAD。

**CoLDM 的证据层级。** [IEEE 条目](https://ieeexplore.ieee.org/document/11435994/)与[注册元数据](https://api.crossref.org/works/10.1109/JIOT.2026.3674919)确认身份。[公开摘要](https://www.researchgate.net/publication/402636386_CoLDM_Component-Wise_Lead-Lag-Aware_Dependency_Modeling_for_Multivariate_Time-Series_Anomaly_Detection_in_IoT)说明无监督重构、由统计领先滞后信息形成的软结构先验、结构偏好调制、组件双分支及自适应潜在融合。本文将偏移直接用于构造可见原始片段，保留掩码和物理位置供条件读取。未取得 CoLDM 可核验的正式全文或作者代码，无法判断其隐藏规则、阶次、逐层交互、是否也有显式切片、损失细节及异常评分。没有据此排除技术重叠。

## 独立贡献的限度

1. 可辩护的算法对象是接收变量在同一可见集合上比较延迟片段的条件重构。它限定原始样本进入路径，保留物理偏移和缺失模式，统一候选间的分数阶基。键的公共频带偏置对组内 softmax 消去，发送者编码对同发送者的 lag 排序也消去。剩余的滞后和可见性特征可能影响排名。没有证明注意力恢复真实关系。
2. 匹配 MMA 证明整体增量。同步时域、时域多滞后、自适应同步、自适应多滞后构成四格，只能解释开放这些操作的效果。SMD 同步以外的增量可重复，PSM 不稳，SWaT 及独立测试台均值有代价。分数阶坐标在全部场景必要、正确物理滞后被识别、两者存在稳定协同的表述均应删除。
3. [单个全局阶次对照](../../../docs/experiments/lag_masked/range_restoration/global_order/README.md)显示动态阶次在三个基准的 AP 均值增量均小于 0.002，每域都有反向重复。共享坐标使同一次注意力内各候选的频带定义一致，现有比较不足以证明阶次必须逐片段变化。同步对照与全局阶次对照回答不同问题。
4. 源重放、正常重构和事件排序属于学习条件。SMD 的额外目标数据效应小于最终系统差异。不同数据集方向不同，不主张混合抗污染。正式论文只保留完成核对且用于论证的来源。额外案例如 CARMA 和 DACAD 仅用于此次优先权审查。其余文献与使用处见[引文核查](CITATION_AUDIT.md)。
