# 冻结归因复现与身份

使用父提交c842616的正式lag_masked模型，不修改model.py、engine.py、源权重、正式银行、评价轴或训练定义。两个新增模块只做冻结前向、输入组分解和标签侧分析。

私有产物在results/lag_masked_attribution_v1。正式checkpoint路径通过原model_path/load取得；Z为seed2025 full/source/selected.pt，N/U为同seed同full的N_SWAT/U_SWAT/final.pt。source embedding明确来自同Z。完整基础N只复用原银行。

重建（在具有原合法数据、依赖和封存权重的GPU环境）：

~~~sh
python -m hybrid_tsad.lag_masked.attribution run --mode Z
python -m hybrid_tsad.lag_masked.attribution run --mode N
python -m hybrid_tsad.lag_masked.attribution run --mode U
python -m hybrid_tsad.lag_masked.attribution collect
~~~

三个run可在独立GPU并行。已有诊断receipt会复用；不同输入、权重或诊断定义应使用新版本目录，不能覆盖旧身份。没有构造优化器、backward或保存新模型。每份查询/面板权重state_hash前后相同、requires_grad=False、eval/inference_mode。

query/components.npz仅含标量分项与端点，不保存QUERY稠密变量对矩阵。冻结编码器每视图只执行一次，旁路复用其hidden再经同一头；仅首批64窗额外用原模型直接置零读取核验。完整逐点正式bank复现最大差Z/U9.54e-7、N4.77e-7；同批直接评分、分项合成恒等式及缓存旁路/zero-hook误差为0。FP32批次位置可有微小数值差，本次没有将近似复现分数回填正式银行。

标签仅在全部query及panel提取receipt存在、银行hash验证后由collect读取。完整正常足迹按公开标注W192判定，不额外认证未标注状态。分项仅计算AP/ROC；VUS与全部正式矩阵保留原结果，不重跑。严格正常足迹子面板不是正式轴替代。

源SELECT固定30个TEP和32个HAI窗。两份已有机制银行各固定原索引0..7，共432个既有机制窗口；每个模型共494个小面板窗口。原生成器参数、原强度、全变量系统均值及真实窗末发布时间不变。小面板不等于旧96条全银行，新置换没有扩到真实全目标。原full/roll的首8条已用其旧bank逐项核对，最大差见archived_panel_replay.csv。

K/V组分解用实际q、key、value与合法掩码；logit先在合法集合中心化，共同key偏置不决定softmax。输出统计只覆盖该视图真正隐藏的receiver；主解释使用末patch，全部隐藏patch另列。协方差矩阵保留组间相关/抵消，不能将RMS强行归一成可加比例。输入组的key/value删除是局部函数干预；删lag标量没有删原时间切片。

实际三个QUERY提取和三个小面板过程合计2995.46秒（约0.8321 A40进程小时），初始化/IO在各run计时内；标签侧collect到scope封存前约50.23 CPU墙钟秒（随后绘图未单列计时），早期两源smoke的启动时间未完整独立计量，不补造成本，不重复计入正式矩阵。checks.json、scope.json及私有原receipt给出checkpoint/input/诊断银行与输出SHA。原正式模型、分数和c842616整组结论保持。

本次只生成这份归因报告和必要表图，没有重训源模型、N/U/F或重建整套论文/PDF。

线性分解定义：每组key logit为qᵀWk,g token_g/4，在同一合法候选集合减其均值；组间协方差按实际receiver频带权重和隐藏query汇总。各value组经实际attention、频带权重、Wo和重构头W_head投影，value bias另列；其向量之和复原实际增量，但向量RMS和非线性score/AP不具有可加贡献解释。所有组函数干预均固定其余计算。

“原始绝对/余弦项”表示未经额外融合或校准的正式分项，仍在继承的预处理量纲；不是原传感器物理单位。prediction_last_patch_change_rms的full基线为0，相关相对RMS为NA，不能用人为小分母制造比例。
