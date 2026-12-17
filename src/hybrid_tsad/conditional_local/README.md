# 局部条件检测 v1
决策记录（规格未定部分，工程默认，目标评价前固定）

- 在 ac87a75 上复用 lag_masked/vendor 的 MMA 01ab3687、Source、Pool 和评价切分。外部方法仅概念参考，不移植。每个种子从对应 DN-Read 的共享编码器及 head 初始化，新增 valid 投影从零开始。只用 H160 已观测均值与标准差（下限 0.05，输入为原归档量纲），空前缀默认零均值，掩码缺失补零。历史谱按 8 个 16 点块比较。无合法边时读取零，显式支持标志。
- 默认种子 2025/26/27。AdamW，own 500 步、联合 2000 步，学习率 0.0003，S、PSM-U、SMD-U 各 2000 步，学习率 0.0001。固定末步，不搜索。每步轮换真实两源及合成，正常与编辑成对，源 B8，目标沿用每步16。源回放独立随机流。主模型后进行均匀历史权重、时间坐标替代谱、去局部损失、联合更新 own 的对照。
- 合成使用带已知噪声的延迟驱动，合法及错位使用相同驱动和边缘窗。真实代理强度按历史差分尺度。恢复只按末点监督，不做预测。缺失值不作为正常预测目标。预估 B8 C52 单层边隐藏 148 MiB，训练保留多层激活，需实测。

## 运行
从历史工作根目录执行，PYTHONPATH 指向本版本 src，ATTR_DOC 指向含 balanced_interaction/plan.json 的历史 innovation_read 目录。沿用原生研究环境，以及归档的源、目标数据和三份 DN-Read。每个 GPU 进程固定一张卡。

1. 执行 python -m hybrid_tsad.conditional_local.checks，然后用 python -m hybrid_tsad.conditional_local.train 2025 full --probe 验证真实数据。probe 目录独立，正式训练禁用该参数。
2. 对 2025、2026、2027 各执行 python -m hybrid_tsad.conditional_local.train SEED full。
3. 四个进程各执行 python -m hybrid_tsad.conditional_local.campaign LANE，LANE 从 0 到 3。按各阶段完成标志衔接，等待齐全再接入标签。每个记录保存一次评分。Z 覆盖 public 与 QUERY 并集，S/U 只评隔离 QUERY。所有阶段延用原有已缩放输入，不对测试序列新拟合。输出根为 results/conditional_local_1217_v1。更改配置或数据须另用新版本目录。
4. 执行 python -m hybrid_tsad.conditional_local.report。summary 下 main 按种子等权，设备或文件在每个域内等权，SKAB 同文件先平均片段。paired 为同设备同种子配对。适配梯度为每 100 步及末步的分类别目标梯度范数，计数为全部局部位置。事件长度达到 W192 视为长事件，tail_rank 取末 32 点的平均百分位。

机制银行沿用 DN-Read 的六个 lag/noise 层、三个时间银行和每层 1024 个弱变化背景。gEL 是延后，gLE 是提前，both 为配平合并。已知位置按四尺度 logmeanexp，未知位置用单一部署系统出口。仅源 Z 运行 36 组强度与时长，S/U 运行原始弱变化与时滞。消融限种子 2025 源端，uniform 仅去除学习选边，仍保留合法性与难度，time 使用时间点对代替复数坐标并保留双头和参数量，global 去局部监督，joint 允许自身函数继续学习。每个消融均独立从相同初始化训练。

适用边界包括合成白噪声驱动、真实正常代理编辑与真实异常的差别。提前与延后从等概率分布采样，标签含义依赖所设机制。不同长度历史不能保证未受污染。系统 logmeanexp 仍可能稀释单个弱通道。旧公共数据和 QUERY 均已有历史开发曝光。无独立盲测或跨模型家族审查。
