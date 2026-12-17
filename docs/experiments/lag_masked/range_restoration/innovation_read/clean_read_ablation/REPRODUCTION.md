# Clean-Read 复算与独立推理

[决定](METHOD_DECISION.md) · [完整报告](report.html) · [英文草案](PAPER_UPDATE.md) · [固定协议](PROTOCOL.md) · [代码](../../../../../../src/hybrid_tsad/lag_masked/clean_read_ablation/)

## 离线复算

在仓库或解压包根目录的副本中使用 Python 3.12、NumPy、pandas，保留目录层级。统计和 HTML 不要求接触原信号。训练、重载与评分另需项目授权环境及 PyTorch。

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ATTR_DOC=docs/experiments/lag_masked/range_restoration/innovation_read
export TV_OUT=results/lag_masked_time_visibility_v1
d=$ATTR_DOC/clean_read_ablation
rr=hybrid_tsad.lag_masked.clean_read_ablation
python -m "$rr.tables" "$d"
python -m "$rr.external" "$d"
python -m "$rr.report" "$d"
```

[三份权重索引](reload.csv)每行包含 seed、path 和 checkpoint。路径相对于原授权研究根目录。独立推理输入为沿用原记录缩放、形状为 B×192×C 的有限浮点 NumPy 数组。输出按列为正式分、own 和 joint 纯绝对偏差、对应的两个通道均方误差、逐视图绝对项及余弦项。只有第一列用于正式报警。使用 [normal.csv](normal.csv) 中本种子 Clean-Read 的 threshold，严格大于才报警。示例需要设置同一行的 path 与 checkpoint。

```bash
python -m "$rr.run" infer "$path" "$checkpoint" windows.npy output.npy cpu
```

## 训练与银行重建

研究基点 5b52f2af804a37a139260b89be3c854f266f6020。训练快照 755597d950eadc080a865cf7d22d1b69aa2e2de0。其 lag_masked 下 293 份 Python 文件的合成摘要为 6f34b90122b5fa5ecd3afa872cf00b62963825fbdc839d573ef24c7d900255b2。按 Linux 路径分量排序，逐份输入相对名、NUL 和 LF 规范化的文件内容。代码快照中尚无结果构表器。原八步梯度校准摘要来自 1f103a1，配置保持原值。参考[原父权重](../preserved_own_read/parents.csv)、[λ](../preserved_own_read/lambdas.csv)及[历史运行说明](../preserved_own_read/REPRODUCTION.md)。三个父模型的 weight 是更早的 Gaussian 排序系数。只读取原校准 JSON 的 weight 用作本次辅助 MSE 系数。

需授权存储上的原记录、分割、七列评分银行、旧共同遮挡原生银行、原训练计划、swap 的 real/fit 与 select、合成背景和原校准文件。在独立空白输出位置重建，勿覆盖已交付资产。若要复现原代码摘要，将上述训练提交的 src 从 git archive 解至 snapshot。正式轨迹独立重载父权重和空 AdamW。smoke 是额外单步临时权重，正式加载器拒绝它。训练前的摘要和曲线不构成中途选权。

```bash
set -e
r=results/lag_masked_clean_read_ablation_v1
test ! -e "$r"
export CUDA_VISIBLE_DEVICES=3
PYTHONPATH=snapshot/src python -m "$rr.training" smoke 2025
PYTHONPATH=snapshot/src python -m "$rr.training" reload
for i in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$i PYTHONPATH=snapshot/src python -m "$rr.training" train $((2025+i)) &
done
wait
python -m "$rr.run" controls
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python -m "$rr.run" score "$i" &
done
wait
python -m "$rr.run" evaluate 7
python -m "$rr.audit" controls select catch
```

实际调度在权重保存后流水衔接。评分按设备领取分片，SWaT 分六段，公共与 QUERY 取时间并集，按区间切回原轴。跨设备无窗口拼接。[scores.csv](scores.csv)保存旧、新分片身份。旧 G-M0 公共分片仅有正式、own 和 joint 三列，QUERY 补充银行是七列，缺失分项留空。各指标从保存的分数按同一实现复算，AP 和 ROC-AUC 另用 sklearn 校验。将结果根目录下 release 和 evidence 的聚合 CSV 放入 d 的副本后执行离线复算。训练摘要、步数、父状态、权重、冻结函数、受控顺序、控制分差与总 AP 的事件贡献均有检查。辅助生成流 stream 包含干净与编辑记录，clean_stream 只对实际使用的原始干净块按产生顺序求摘要。两者均按两源依次更新 SHA-256。读取参数清单见[沿用权限](../preserved_own_read/parameters.csv)的 read 列。

## 评价单位与数值解释

- 两源留出按原 select0、select1 重建 256 对每源，每批八对，各取两方向原窗与同一高斯编辑。每次从被评输入重新建立同伴缓存。既有源工作点另用原 510 个正常窗口，第 486 个顺序统计量。经验 TPR₅ 是标签参与的 ROC 插值。实际工作点与经验 ROC 分列。
- 时间区间左闭右开。PSM、SWaT 和每台 SMD 独立排名。SKAB 保留全部 78 段的资格与排除记录，37 段能构窗，34 段可排名，先段内再文件内、最后 33 文件等权。AP 贡献是事件内正点精确率之和除以同记录总正点数，再按设备或分段权重汇总。百分秩相对本记录正常分布，平局半分。纯残差先对五个视图的预测取均值再取绝对误差，正式读出按视图分别计算末点绝对误差及末片余弦偏离后平均。
- 真实配对区间沿用 2,000 组事件和 1,536 点正常时间块的共享指数权重，稀疏段固定。若所有段固定则不提供区间。设备与种子不重抽。三种子报告样本标准差。SMD 的 top3 为前三台正差占全部正差之和，先在各机配对。MSE 的正差计数只表方向，负值才是误差下降。
- 动态迁移只生成三个新端点的定长八点正负 0.35σ 与三批原配平四格。背景为重抽单位，复用 visibility_generic.controls.weights 及 time_visibility.ledger 的配对定义。EL 对 EE、LE 对 LL 固定发送波形；EL 对 LL、LE 对 EE 固定接收波形。同一背景的编辑方向与视图共同处理。合并 AUC 是错位两格对协调两格的比较。局部列已知接收端，系统列无此信息。
- [外部表](external.csv)沿用 paper_completion 和 factorial 的 table1_long。V2.1 的 data/benchmark.csv 与两份历史表在统一换行后内容一致。外部原始行按设备、种子、起止索引、正点数和分数银行摘要复核，见 [external_registry.csv](external_registry.csv)，source 从 docs/experiments/lag_masked 起算。历史账本仅有 bank SHA 时不补造权重哈希。Time-G 对应 G-M0。SKAB 用原正常文件测试前片段缩放，剔除重叠尾部。受限轴重用 CATCH 原生窗口覆盖区间，SWaT 从 [495611,944856) 缩至 [495611,943512)，五状态仅从原银行切片重算。没有对未覆盖的方法或 SKAB 外部基线作插补。