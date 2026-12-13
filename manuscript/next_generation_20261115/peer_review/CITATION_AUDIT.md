# 引用核查报告

## 2026-12-13 定向补核

本节更新下方历史记录中 DCFAD 的证据状态，另增加 CoLDM。旧稿行号、数量与旧建议保留作历史参照。

|引文|正文依据|使用边界|
|---|---|---|
|dcfad2026|[A149 摘要](https://cikm2026.diag.uniroma1.it/cikm-program/program.html)、[DOI](https://doi.org/10.1145/3799682.3840774)、[作者固定实现](https://github.com/Jia-xw1/DCFAD/blob/69df7cf59dd4fcabbfdc46b3b5d491068c8a6c2a/DCFAD/model/DCFAD.py#L83-L115)|两条路径各用可训练标量且输入无关，轴顺序与 Q/K/V 来自代码。出版全文未逐式核对。见[详细核对](RELATED.md)。|
|coldm2026|[Crossref](https://api.crossref.org/works/10.1109/JIOT.2026.3674919)、[公开摘要](https://www.researchgate.net/publication/402636386_CoLDM_Component-Wise_Lead-Lag-Aware_Dependency_Modeling_for_Multivariate_Time-Series_Anomaly_Detection_in_IoT)|仅用于统计先验、分支及融合的描述。作者姓名与题名采用出版注册信息。|

按 DOI、准确题名、作者和代码名检索出版方、预印本、GitHub 及作者资料。[CoLDM 开放状态](https://api.openalex.org/works/https://doi.org/10.1109/JIOT.2026.3674919)为 closed，未找到可验证的开放全文或作者实现。检索无结果不能证明不存在。未从摘要补写公式。

## 原始核查记录

内部模拟评审 · 同系列单一审阅者 · 暂定 WARN · 2026-12-13 · 版本 bc8f5116

27 条均有对应来源，31 处引用中 2 处缺具体数据版本证据。建议更新 3 条记录。

**优先核对数据署名和来源。** SWaT 的官方说明未给出本文 31 通道的选择规则。请核对[数据使用条款](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/terms-of-usage/)中的完整署名。TEP 的过程论文未标识实际使用的模拟数据包。HAI 21.03 请补引[仓库指定的 Shin 等论文](https://doi.org/10.1145/3474718.3474719)。MOSAD 的预印本年份可核，建议改用[正式会议版本](https://doi.org/10.3233/FAIA240716)。

**核查范围。** 对照提交版 references.bib、main.tex 的作者年份正文与文末条目。Abstract-and-contributions.tex 无显式引文。通过 Crossref、DataCite、出版方、论文及项目仓库核对。未检查原始数据或逐篇复现代码。DCFAD 仅核到题名层面的技术描述。正文和文末列表已直接写入 main.tex，更新时需与 BibTeX 同步。

KEEP 24 条，FIX 3 条，无需整体替换或删除。WEAK 表示仅能支持数据集或过程的身份，需补充版本证据。行号均指 main.tex。

| 键 | 行号 | 记录 | 语境 | 核实结果和来源 |
|---|---|---|---|---|
| timeradar2026 | 136 | KEEP | SUPPORTS | 先按输入旋转，再在分数域分块、互补遮蔽，顺序准确。 [来源1](https://doi.org/10.1145/3770855.3818062) [来源2](https://ink.library.smu.edu.sg/sis_research/11305/) [来源3](https://arxiv.org/abs/2602.19068) |
| left2026 | 138 | KEEP | SUPPORTS | 时间、频率、多尺度三视图与时频循环一致性有依据。宜用 cycle consistency 明确约束。 [来源1](https://doi.org/10.1145/3770855.3818044) [来源2](https://ink.library.smu.edu.sg/sis_research/11302/) [来源3](https://arxiv.org/abs/2602.08638) |
| catch2025 | 136 | KEEP | SUPPORTS | 频域分块内学习通道关系。ICLR 2025 论文与预印本对应。 [来源1](https://arxiv.org/abs/2410.12261) [来源2](https://openreview.net/pdf?id=m08aK3xxdJ) |
| candi2026 | 140 | KEEP | SUPPORTS | 依据异常分数和隐空间相似性筛选适配样本。 [来源1](https://doi.org/10.1609/aaai.v40i17.38524) |
| lan2026timercd | 140 | KEEP | SUPPORTS | PMLR 306 卷收录。合成数据使用依赖上下文的异常标签。 [来源1](https://proceedings.mlr.press/v306/lan26b.html) |
| mma2024 | 134, 513 | KEEP | SUPPORTS | 作者、题名、期卷相符。采用 2024 年印本年，Crossref 另列 2025 年在线日期。原文及代码支持互补掩码、共享头、补丁对比损失和 common_channel 配置。请注明实际复用的代码版本。 [来源1](https://doi.org/10.14778/3712221.3712243) [来源2](https://www.vldb.org/pvldb/vol18/p798-qideng.pdf) [来源3](https://github.com/richard-tang199/MMA/blob/main/model/patch_detector.py) [来源4](https://github.com/richard-tang199/MMA/blob/main/config/patchDetectorConfig.py) |
| tfmae2024 | 138 | KEEP | SUPPORTS | 时域窗口与频域振幅两种掩码。ICDE 论文页 1228–1241。 [来源1](https://ieeexplore.ieee.org/document/10597757) [来源2](https://doi.org/10.1109/ICDE60146.2024.00099) |
| trainablefrft2024 | 136, 513 | KEEP | SUPPORTS | 可训练阶数有依据。离散基与索引另见 torch-frft 的 dfrftmtx，宜注明实际软件版本。 [来源1](https://doi.org/10.1109/LSP.2024.3372779) [来源2](https://github.com/tunakasif/torch-frft/blob/main/torch_frft/dfrft_module.py) |
| dada2025 | 140 | KEEP | SUPPORTS | ICLR 定稿明确自适应瓶颈和双对抗解码器。 [来源1](https://arxiv.org/abs/2405.15273) [来源2](https://openreview.net/pdf/113417bc58e0051c55d98a9bb060a55e38ce47c9.pdf) |
| tfcad2027 | 138 | KEEP | SUPPORTS | 出版方摘要支持提升小波和 Granger 有向图。卷期 64(2)，2027 年 2 月，文章号 105120，保留 2027。 [来源1](https://doi.org/10.1016/j.ipm.2026.105120) [来源2](https://www.sciencedirect.com/science/article/pii/S0306457326005108) |
| dcfad2026 | 138 | KEEP | SUPPORTS | CIKM 2026 题名足以核实正文所说的可学习分数阶变换与交叉注意力。未核实全文，不能据此排除更细的方法重叠。 [来源1](https://doi.org/10.1145/3799682.3840774) [来源2](https://api.crossref.org/works/10.1145/3799682.3840774) |
| vus2022 | 240, 552 | KEEP | SUPPORTS | 论文支持 VUS 范围评价。100 和 250 属于实现参数，另见 TSB-AD 代码。 [来源1](https://doi.org/10.14778/3551793.3551830) [来源2](https://www.vldb.org/pvldb/vol15/p2774-paparrizos.pdf) |
| tsbad2024 | 240, 552 | KEEP | SUPPORTS | 基准及代码支持 VUS，默认最大窗口 100、排序抽样 250。稿件单列 AP 定义，避免混同梯形 PR 面积。 [来源1](https://doi.org/10.52202/079017-3437) [来源2](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/evaluation/metrics.py) [来源3](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/evaluation/basic_metrics.py) |
| psm2021 | 240 | KEEP | SUPPORTS | eBay 仓库提供 Pooled Server Metrics 数据。文内切分为本研究设计。 [来源1](https://doi.org/10.1145/3447548.3467174) [来源2](https://github.com/eBay/RANSynCoders) |
| swatdata | 240 | FIX | WEAK | 机构及页面可核，n.d. 可用。若适用，按官网补全 iTrust, Centre for Research in Cyber Security, Singapore University of Technology and Design。官方 A1 描述 51 个传感器和执行器。请说明本文 31 通道衍生版本的来源、列名、删除规则及数据版本，核对适用的署名要求。 [来源1](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat/) [来源2](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/terms-of-usage/) |
| smd2019 | 240 | KEEP | SUPPORTS | 作者仓库说明 SMD 含 28 台设备，符合正文。 [来源1](https://doi.org/10.1145/3292500.3330672) [来源2](https://github.com/NetManAIOps/OmniAnomaly/blob/master/README.md) |
| tranad2022 | 134 | KEEP | SUPPORTS | 利用第一阶段重构误差生成后续输入中的聚焦分数。 [来源1](https://doi.org/10.14778/3514061.3514067) [来源2](https://www.vldb.org/pvldb/vol15/p1201-tuli.pdf) |
| anomalytransformer2022 | 134 | KEEP | SUPPORTS | 时间关联差异与 ICLR 论文相符。 [来源1](https://arxiv.org/abs/2110.02642) [来源2](https://openreview.net/pdf/b3974b079de39a5b7e379db64e3fe6b27d3bc07f.pdf) |
| gdn2021 | 134 | KEEP | SUPPORTS | 图结构学习、传感器嵌入与预测均有依据。 [来源1](https://bhooi.github.io/papers/gdn_aaai2021.pdf) [来源2](https://doi.org/10.1609/aaai.v35i5.16523) |
| autoformer2021 | 136 | KEEP | SUPPORTS | 自相关模块按时延滚动并聚合序列，用于预测。 [来源1](https://proceedings.neurips.cc/paper/2021/file/bcc0d400288793e8bdcd7c19a8ac0c2b-Paper.pdf) |
| ba2016 | 140 | KEEP | SUPPORTS | 层归一化为特征尺度控制提供背景。 [来源1](https://arxiv.org/abs/1607.06450) |
| scalenorm2019 | 140 | KEEP | SUPPORTS | ScaleNorm 使用单一尺度参数与 L2 归一化。 [来源1](https://aclanthology.org/2019.iwslt-1.17/) |
| edm2024 | 140 | KEEP | SUPPORTS | CVPR 论文明确控制激活、权重和更新幅值。 [来源1](https://arxiv.org/abs/2312.02696) [来源2](https://openaccess.thecvf.com/content/CVPR2024/papers/Karras_Analyzing_and_Improving_the_Training_Dynamics_of_Diffusion_Models_CVPR_2024_paper.pdf) |
| mosad2024 | 140 | FIX | SUPPORTS | 作者和题名相符，arXiv v3 日期为 2024-08-07。已有 ECAI 2024 版本，建议更新载体。少量异常标签和不同检测头有依据。优先采用 ECAI 2024 正式记录。 [来源1](https://arxiv.org/abs/2310.12294) [来源2](https://doi.org/10.3233/FAIA240716) |
| tep1993 | 207 | KEEP | WEAK | 支持 TEP 过程本身。第 548 行的 52 通道、训练及验证运行编号还需给出模拟数据来源或生成配置。Rieth 等数据集仅供核对，不能直接认定。 [来源1](https://doi.org/10.1016/0098-1354%2893%2980018-I) [来源2](https://doi.org/10.7910/DVN/6C3JR1) |
| hai2021 | 207 | FIX | SUPPORTS | 题名和版本相符，未确认 ICS Dataset Team 为正式署名。21.03 版与年份可核。按仓库 Citation 节给 21.03 的指定文献补引 Shin 等 2021，保留版本链接。 [来源1](https://github.com/icsdataset/hai) [来源2](https://github.com/icsdataset/hai#citation) [来源3](https://doi.org/10.1145/3474718.3474719) |
| skab | 260 | KEEP | SUPPORTS | DataCite 的作者、年份与发布方一致，题名采用仓库提供的引文写法。仓库支持 v0.9 和八个测量变量。注明实际清单和排除记录以解释第 668 行的 33 次实验。 [来源1](https://doi.org/10.34740/KAGGLE/DSV/1693952) [来源2](https://github.com/waico/SKAB) [来源3](https://api.datacite.org/dois/10.34740/KAGGLE/DSV/1693952) |
