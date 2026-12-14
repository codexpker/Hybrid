# 复核与重建

基点 `7489a36fd48073b9fed32a9998cd489ab8897de6`，完整仓库根目录执行。复用[前轮模型及生成数据说明](../README.md)、[模型和银行散列](../banks.csv)、[原始正式指标](../absolute.csv)。文件名中的 BZ、DZ、DS、DU 分别对应模型和阶段。所有目标和机制数据均为既有开发记录。没有合成到真实的权重迁移。

仅复核已发布配对数据需要 Python、NumPy、pandas 和 SciPy。下列命令不访问真实原始数据，不启动推理。

```bash
python src/hybrid_tsad/lag_masked/innovation_gain_report.py
```

完整复建使用原计算环境、合法私有数据与 results/lag_masked_innovation_v1，含 real、syn、normal、mechanism、tables 和 banks 子目录及原 SKAB 记录。原数据源和第三方权限沿用前轮。输出到新的 results/lag_masked_gain_v1。两条 synthetic 可在不同 GPU 并行，probe 与 prefix 是小面板和已存正常窗口的检查。后续 real、rank、audit 只读已有端点或轨迹。评估代码不调用任何优化器。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module=hybrid_tsad.lag_masked.innovation_gain
CUDA_VISIBLE_DEVICES=0 python -m "$module" synthetic B
CUDA_VISIBLE_DEVICES=1 python -m "$module" synthetic D
python -m "$module" probe
python -m "$module" prefix
python -m "$module" real
python -m "$module" rank
python -m "$module" audit
python src/hybrid_tsad/lag_masked/innovation_gain_report.py results/lag_masked_gain_v1
```

- 输入核对覆盖 136 份真实银行，核验文件与模型 SHA256。PSM、SWaT 和 SMD 保留公共与 QUERY，S/U 只用 PSM QUERY。SKAB 沿用原合格标志，37 个片段中 34 个有两类，文件内平均后 33 份。汇总的 190 个实体面板和 1620 个事件配对含模型、阶段及轴重复，不能作为独立样本数。
- 对真实端点直接使用存档 joint 残差，own 残差取 joint 残差加 joint 与 own 预测之差，升双精度后相减。以每个实体自己的原始时序计算四指标。AP/ROC-AUC 保持原复算检查，再用事件长度加权百分秩复算 AUC。原正式阈值的逐事件超阈比例与历史表逐项相符。高分与漏检分组结果只解释条件分布，有选择效应。
- 诊断高分阈值采用每个模型每条路径自身的正常分数第 ⌈.95(n+1)⌉ 个升序值，严格大于算命中。PSM、SWaT、SMD 用 128 个既有目标正常 SELECT 窗口，SKAB 用原正常记录最后一组 512 个。仅阈值分组增加了目标正常权限，不改变任何评分或排序。不同窗口可能重叠，且存在跨段漂移，无独立同分布误报保证。PSM、SWaT 与正常训练段共享预处理统计。TEP、HAI 只列正常诊断，曾用于源端选权。
- 目标正常前后段按 SELECT 本地索引。块对起点相对面板 origin，两个起点差 703，步幅 1406，末尾不足整对不用。区间均左闭右开。每个末点使用 [t−191,t]，晚段首窗最早样本严格晚于早段最后末点。早段至少 64 个完整正常窗。晚段有完整正常窗才计正常增益，另在晚段两类均有时计 AP。blocks.csv 的 ap、roc 是 joint 减 own。混合块、时间轴及设备间的相关只作描述。衡量的是模型在新窗口重新读取的能力，未锁死前段注意力边。
- 合成来源为 trace 与 timing0/1/2。原样读取弱变化轨迹，时序只补原银行缺失的路径输出。复算 joint 各通道末点逐视图绝对误差均值与原银行比较，容差 atol = rtol = 2e−5。合成 own 的 A2 只在旧 scale 流上按原规则拟合，joint 复用原 A2。末点和 A2 均先按层比较，正负总权重各一半，末点系统取通道均值，A2 取最大值。cells.csv 的 view_g 为逐视图平方后平均，g8 为先平均预测、再取末八点 G 均值。配对区间是固定模型下 1000 次背景重采样的 2.5% 与 97.5% 分位，随机种子 748936。时序同银行跨层共享抽样索引，弱变化每层独立。每个背景的方向、视图、配平格和预测路径共同重采样。区间不含重新拟合尺度或模型训练的不确定性。
- 逐点临时数据、模型和真实轨迹不入库。分组无支持时 n=0，数值留空。channels.csv.gz 和 events.csv.gz 是逐通道与逐事件统计，无原始传感器读数。
