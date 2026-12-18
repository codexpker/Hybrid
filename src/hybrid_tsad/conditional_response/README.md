# 同边局部响应比较 v1

固定父提交 8e8dd6a280117688086ad6225232f2fde4a130c0。P 直接使用 2025 Z，T 和事前主候选 TF 都由父构造顺序和原始 own 初始化。版本配置见 train.py。唯一新增参数为 92→64 的无偏置零初始化投影。统计选择复用原合法性与展开顺序，rho 和比例保持原值，无界项 asinh。T 的 16 个新增谱槽为零。无历史边时新增输入全零，当前缺失则用配对位置且清空谱槽。统计边只表明预测关联。

执行前约定：固定接收的干预双向交换 EE↔LE、LL↔EL 的发送片段，只改变新增比较中的 X；报告交换两端以及单独替换错位格的结果。原始波形按 32 点检查是否改变，四尺度为其右对齐子集。历史层内重复位置跨 lag 和噪声共享抽样，三批背景独立。真实 SMD 按设备、SKAB 按文件、PSM 和 SWaT 按连续 1024 点块配对自助抽样；报告百分位区间，单种子不含训练随机性。大幅损失在表中标出 ΔAP≤−0.05，列全体设备。SWaT 去最长事件时只去对应正例，不删除其他区间。

## 实现与来源

- conditional_local.detector.graph 的可选返回值复用共同有效统计与合法边，不改变学习图。conditional_local_events.detector 的默认模式仍是 P，原 state_dict 严格加载。新增路径先从 32…159 的共同区域取得 Fisher 最大边，再在 raw 上按成对有效位置估计含截距 OLS。预测片段只读取已到达的非自身变量。四个尺度共享统计。训练和部署都保留父版 fixed_features、own、两种独立预测、局部原型和系统归约，目标接口不变。
- 92 个槽依次为 8 个历史量、当前有效比例、32 个左补零有符号偏离、32 个掩码、3 个汇总量和 4×4 个频带量。谱特征依次为 E、Q、R、有效位。只在成对完整且总能量超过 1e−6 的非空频带使用。频带求和采用原 bands 的非零成员，不能把其平均池化权重直接用于能量和。response.weight 在线性层后、GELU 前参与一次相加。无任何后置关系分数。
- 参考 [CATCH 3647c69](https://github.com/decisionintelligence/CATCH/blob/3647c69be5eb56649b072596cf89098e689e20c3/ts_benchmark/baselines/catch/models/CATCH_model.py#L59-L115) 的频率区域通道交互、[LEFT 3fadb48](https://github.com/DezhengWang/Left/blob/3fadb4811797075e233076b9faceb0d8ec59b697/models/Left/LEFT.py#L350-L365) 的双解码与一致性、[CAROTS 63a41f4](https://github.com/kimanki/CAROTS/blob/63a41f45a2ae680d5cdbb2d5739e7a11264867cb/models/carots/modeling_positive_augmentor.py) 的协调控制。核对上述固定版本，仅作概念参考。此处先物理切片再变换，协调标签只在已知机制下构造。继承项目的前缀回归、DN-Read 的独立自身参照和开放同伴经验，避免 Uniform 与 Excess 的独立定标和单侧截断。统计边不是物理因果边。

## 复现方式

在原归档工作根目录设置 PYTHONPATH 指向本版 src，ATTR_DOC 指向含 balanced_interaction/plan.json 的 innovation_read 目录。使用原 timeradar 环境和归档数据。配置固定在 train.CONFIG，父目录由 conditional_local_events.train 解析。结果独立写入 results/conditional_response_1218_v1，复跑请使用新工作根并只读挂载历史资产。以下每行是 python -m hybrid_tsad.conditional_response. 后的模块与参数，各进程通过 CUDA_VISIBLE_DEVICES 绑定一张卡。

1. checks 先验证归档 Z、严格加载、零投影、时序权限、数值与梯度。无噪声平移例子只核验可见性。训练前检查不更新权重。
2. train T 与 train TF 分别在 GPU 1、3 并行。另在 GPU 0、2 运行 diagnostics P mechanism 和 diagnostics P holdout。各臂独立从原始初始化构造，原每步种子计算不变。每臂只保存第 2000 步。T 仍含原始频域分支。
3. campaign 0 到 campaign 3 四个进程分别在对应 GPU 运行。等权重写完后执行两臂的机制与源留出检查，并调用父版评分器完成四分片评分。每段检查 67 份文件与范围。
4. 三版诊断齐全后运行 mechanism_report；所有公开分片封存后运行 report，才加载公开标签。设置 OPENBLAS_NUM_THREADS=1 与 OMP_NUM_THREADS=1。输出汇总至 release。P 的公开轴逐文件按旧版 identity.json 核验，复用历史指标。机制银行使用相同原生前向重新评价 P、T、TF 以便干预与逐格配对。
5. 自助抽样 1000 次，按对应版本、条件与单元使用同一组权重。真实域 AP 排序保留并列分数的组末精度；SWaT、PSM 使用连续不重叠块，末块可短。四格保留同一背景下的全部分数，三批分别有 96 个独立背景，六层同位置同步抽。报告百分位 95% 区间，不表示多种子稳定性。
6. 两份 Z 完成后、report 前运行 checks --replay，验证严格加载的最终权重、父比较器实际输入、16 点下限、同分顺序和多批 CUDA Graph 数值误差。
