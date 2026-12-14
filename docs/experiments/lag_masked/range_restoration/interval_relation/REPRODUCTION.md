# 关系续训与区间融合复现

固定基线 c6f45845b4ad9b72badeabec3608c0c3e548ad7e。输入为同一线性高斯机制下的独立模拟，均无真实工业数据。附带的三个 selected.pt 和逐窗口分数位于本地交付目录，不随代码仓库发布。详细设计见 [PROTOCOL.md](PROTOCOL.md)。

## 1　直接使用候选

在含本次代码的 Hybrid 项目根目录设置 PYTHONPATH=src。用原 PyTorch 环境和 torch-frft，输入为 NumPy 数组 [窗口数,192,8]。通道与生成单位同训练，不能将这套合成阈值直接用于真实设备。以下示例假定交付目录为当前目录，环境已包含 src 及模型依赖。

```bash
python -m hybrid_tsad.lag_masked.interval_relation_predict windows.npy interval/2025/selected.pt trained2025.json scores.npz
```

输出 interval 是双侧系统统计量，interval_channels 是每通道扫描值，interval_alarm 严格比较正常校准阈值。official 为原评分公式，absolute 为纯残差末点对照。阈值与权重 SHA-256 一一绑定。推理入口不需要真实通道、方向、滞后、噪声或持续长度。对任意数量的输入按 128 窗分批，无新增观测等待。

## 2　从保存的评分表重建

使用 NumPy、pandas、SciPy、scikit-learn、Matplotlib。无需 GPU 或权重。运行目录需有上轮历史校验 CSV。完整结果包已经含有该文件。

```bash
export PYTHONPATH=src
python -m hybrid_tsad.lag_masked.interval_relation_results --root interval --out rebuilt
python -m hybrid_tsad.lag_masked.interval_relation_figures --out rebuilt
```

PowerShell 下第一行使用 `$env:PYTHONPATH='src'`。可单独查看三份训练曲线、独立选点和推理校准 JSON。

## 3　从原工程重建训练与评分

仅供复现。保留原结果与本次产物，以下所有重建作业写入全新路径。原工程 results 中的三份 C 源检查点必须与 weak_readout.SHA 一致。三个训练种子可分别分配 GPU。每份训练独立，参照只需跑一次。下列命令按依赖写成串行，实际各 GPU 可用 --ks 指定互斥层号并行。最终端点和选中点均保留。

```bash
export PYTHONPATH=src
pkg=hybrid_tsad.lag_masked.interval_relation
python -m ${pkg}_checks
for s in 2025 2026 2027
do
  python -m $pkg $s --out rerun
  python -m ${pkg}_bank frozen $s --out rerun
  python -m ${pkg}_bank trained $s --out rerun
done
python -m ${pkg}_bank regression 0 --out rerun
python -m ${pkg}_bank oracle 0 --out rerun
python -m ${pkg}_results --root rerun --out rebuilt
python -m ${pkg}_figures --out rebuilt
```

## 4　数据索引与计算顺序

- 每个评分目录为 interval/scores/预测器与种子。参照的 0 只标明无训练随机性。每层 k 的 JSON 记录检查点、时间和每个 NPZ 的散列。每个 k_role.npz 包含 ids（重排后真实驱动和接收列，仅用于生成和解释）、cases（有符号强度与长度）、values（条件×背景×读出）。test 附带干净可见性分解 stats。生成种子从 [manifest.csv](manifest.csv) 的 first 到 last，按整数递增。按原始随机数顺序先生成 384×4 驱动，再生成等形状创新，最后随机重排，截取末 192。历史与确认绝不合并。
- values 的前 48 列按通道展开，通道内是六个长度的五视图平均有符号残差和。随后 8 列为各通道末点五组平均绝对残差。网络另有 8 列原生局部末点和末列原生系统末点。所有模型使用相同时间位置，存储量足以直接复算整个四格。
- stats 对干净接收变量的窗内可对齐位置保存可见和不可见两组充分统计，每组依次为样本数、驱动和、驱动平方和、预测和、驱动与预测乘积和、残差和、残差平方和。不可见驱动不参与预测，回归只用可见组。简单参照另存激活数、正确配对及滞后数、正确时的估计系数和。按位置计数。误差分层不含时间窗左侧找不到驱动的前 lag 个位置，正式评分未删任何窗口。
- 有效斜率由正确时点的可见驱动与预测协方差除以驱动方差求得。窗口回归先独立在每个视图的每个接收通道寻找单条关系，其斜率与截距只用同视图可见值，且估计用的所有位置均已在窗末到达。它与跨样本测量的有效斜率是两个量。Oracle 只用已知生成方程和可见的过去驱动，白噪声驱动自身预测为零。
- 校准不按通道、真实滞后或噪声分别拟合。先用 scale 估计长度相关中心与 SD，再用 cal 对完整扫描最大值确定阈值。system 与 receiver 各自校准。局部接收身份仅用于诊断。正常比例均按窗口计，不能推断实厂运行中的日误报。顶位通道命中仅表示该窗口的扫描最大值是否落在编辑通道。该值在 scales.csv 随长度行重复，只统计一次。
- 正负合并时每个背景有一个正常值、两个编辑值，每个编辑权重 0.5。非插值 AP 通过复制正常值等效实现，重复样本不进入独立样本分母。分层先计算后等权，配对区间使用一阶正态近似，背景为单位。AUC 影响量为编辑对正常的并列半分胜率与正常被编辑超过的比例之和减两倍 AUC。TPR−FPR 用同背景越阈指示量差。方向及训练种子在背景内平均，再配对做差。六层独立方差除以 36 后相加。区间条件于本次固定标尺、校准集和权重，不含重估阈值的不确定性。参考法只测一次，SD 留空。
- history 重算分数与排名，误报和检出率使用本轮独立的 cal 阈值，不把旧工作点混作新结果。公开表及论文无任何替换。

## 5　复核与成本

计算环境为 4 张 NVIDIA A40，训练每个种子各用一张卡。PyTorch 2.12.0、torch-frft 0.8.1、NumPy 2.4.6。三份训练含定期验证的计时分别为 196.88、200.14、194.23 秒。分层推理及写盘累计 1,756.63 进程秒。两阶段记录合计约 0.652 进程小时，有并发、同卡重叠及输入生成开销，不等同于独占 GPU 计费或实际墙钟。未计入环境装载、本地表图构建与文件传输。原始身份见 [checkpoints.csv](checkpoints.csv)、[banks.csv](banks.csv)、[curve.csv](curve.csv)。

窗口回归在正常验证样本的末点独立使用 NumPy 逐对拟合核对，隐藏值干预和 Oracle 对齐检查通过。2025 历史样本用第二轮保存的逐视图有符号残差独立复算区间分数。原三种子的历史末点评分、有符号残差和绝对残差均与上一轮逐值一致。三个选中权重分别用校准集首批 128 窗验证独立预测入口，三种系统评分和报警状态均与对应银行一致。确认集主条件 AUC 和 AP 另用 scikit-learn 复核。全部重建产物中的 32 份 CSV、图和校准 JSON 与交付版逐文件一致。

附带 src 中包含原模型和上游 MMA 所需源文件及 MIT 许可。独立包只需依赖安装和 PYTHONPATH 设置即可推理。若重做训练，还需仓库内部的原始冻结 C 权重。完整结果包附所有分层分数、三份选中及末端模型、正常标尺和阈值。候选小包省去评分银行，所有模型及标尺不变。原权重与新权重均不进入 Git。
