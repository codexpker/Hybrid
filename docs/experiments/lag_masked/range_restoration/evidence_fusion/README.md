# 时频与关系证据的互补性

[完整 HTML 报告](report.html) · [固定方案](PROTOCOL.md) · [发现与建议](FINDINGS.md) · [第四轮结果](../guided_relation/report.html)

## 独立推理

使用标准化好的连续窗口，形状为 样本数 × 192 × 变量数，末点发布。原输入的目标正常缩放权限保持不变。仅加载受信任的项目权重。下面给出源正常冻结 B1 组合的完整示例，依赖 NumPy、PyTorch、torch-frft。环境中的工作目录须包含原来的 results 和 src。独立包的短路径见包内说明。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1
g=results/lag_masked_guided_v1
f=results/lag_masked_fusion_v1
c=results/lag_masked_range_restoration_v1/models/C/source/selected.pt
python -m hybrid_tsad.lag_masked.fusion_predict windows.npy "$c" "$g/real/B1/source/selected.pt" "$g/banks/B1/2025/Z/shared/source.pt" "$f/ref/source.npz" output.npz --tag B1
```

输出中 B1_H3_tail 是固定主比较，B1_H2_tail 固定权重，raw 后缀表示直接使用 A2 标尺而非条件尾部。C 是原始未变换的端点评分，融合内部使用其严格单调变换。*_a2 是最大区间绝对标准化残差。OLS 单独一行只报告其原始末点绝对残差，没有 embedding。CPU 可用 --device cpu。目标标尺需同时更换 A2 标尺与 ref/TASK.npz，不能只换阈值。适配时必须替换对应的 C、B2、A2 及其分段正常分数。评估代码 fusion_evaluate.reference 按阶段组装，固定 B1 则仍用 Z 的 A2 与尾部。若单独推断 S 或 U，先按该函数合并同一源时间点的正常参照，再保存供命令行使用。

## 从已有工程重建

基础环境和原始输入准备沿用[前轮入口](../guided_relation/README.md)，还需 pandas、SciPy、scikit-learn 以及项目已有指标实现。使用原始 C、第二个同类种子、第三个核对种子和原 Z/S/U，不用提交到 Git 的私有权重替代物。SKAB 读取 range_skab 的 files、segments、scaling 及本地原始文件并核对哈希。原始约束保留，不跨文件、不跨分段拼接、不丢弃不利片段。已暴露的 SKAB 没有额外适配轴。所有新增结果均在独立的 results/lag_masked_fusion_v1 下。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
lm=hybrid_tsad.lag_masked
export CUDA_VISIBLE_DEVICES=0
python -m $lm.fusion_train
# OLS 的两个参数是分片编号和总数。下列顺序复现也可以按分片并行
python -m $lm.fusion_bank OLS 0 1
python -m $lm.fusion_normal base
python -m $lm.fusion_normal adapt
python -m $lm.fusion_normal sk
python -m $lm.fusion_synthetic 2025 2026 2027
python -m $lm.fusion_background 0 1
python -m $lm.fusion_evaluate all
python -m $lm.fusion_verify check
python -m $lm.fusion_verify bench
# 需要四卡。也可单卡依次执行 time 0 1、normal time、time merge、evaluate time
python -m $lm.fusion_queue
python -m $lm.fusion_collect final
d=docs/experiments/lag_masked/range_restoration/evidence_fusion
cp results/lag_masked_fusion_v1/tables/* "$d/"
python src/hybrid_tsad/lag_masked/fusion_summary.py "$d"
python src/hybrid_tsad/lag_masked/fusion_report.py "$d"
```

fusion_queue 仅调度已选纯时域模型的评分与汇总，检查点不存在时等待训练生成。实际执行时，训练与前三轮归档读出并行，OLS 和背景各分三片，适配阶段只需补正常面板前向。fusion_time 保留完整编码和统计偏置，仅裁剪与末 32 点评分无依赖的前十个 patch 的读取输出，按批核对未裁剪实现。OLS 直接采用第三轮函数的原生 PyTorch 计算，未使用会在捕获期间构造 CPU 常量的 CUDA Graph。各模块在无原始数据时不应重建空银行。

## 结果索引

- domains 与 metrics.csv.gz 为同轴绝对值，SKAB 先对每个文件内符合条件的分段等权，再对文件等权。paired 是逐设备或逐文件差，effects 给出差值分布和前三项占正增量之比。AP、ROC-AUC、VUS-PR、VUS-ROC 越大越好。tpr5 取经验 ROC 横坐标 0.05 的插值。fpr 与 tpr 用事前独立正常阈值，属于端点比例。
- events、event_changes、cases、duration、rescues、overlap、complement 记录轴内事件统计。时间范围左闭右开。SKAB 的 start 和 end 为原文件行号，其余为原始评价轴。仅单个事件的段无法定义事件相关或有意义的四分位对照，保留原记录但不据此解释低分事件。事件分数与持续时间分析以事件等权，设备主结果仍按设备等权。
- synthetic 保留两批弱变化、正负编辑、三批配平、方向对照和六层条件。seeds、gaussian 依次先分层平均再按训练种子汇总。回归本身没有训练随机性。history、links、background 分别是逐背景任务对比、正常窗口关系记录、分域结果。逗号分隔压缩表可用 pandas.read_csv 直接读取。
- weights、assets、inference、time.json、selection、speed、verify、replay 包含网络、片段、正常参照、计时与对齐复查。旧训练身份在第四轮 models.csv、banks.csv、scales.csv。独立核验采用原 AP/ROC 两套实现，四指标另与旧表逐行核对。无需重复训练已有 Z、S、U 或 F。

## 实际执行与代价

唯一新增训练为 B1time。与 B1 逐张量比较初始化一致，源计划哈希一致，均 4000 步。正常等源验证选择第 4000 步，损失 0.4190484。曲线见 selection.csv。A40 上本次源训练 1179.14 秒。三域两轴并集共 1,227,690 个时间点，回归窗口推理累计 1076.00 进程秒，时域对照窗口推理累计 3504.15 进程秒。后两项不含各任务的校准、模型加载和图预热，不含 SKAB 及机制评价。四卡多进程且与其他作业共享，累计进程秒不等于独占卡时。任务开始至主体评价完成约 39 分钟。计时入口另提供实际批量推理比较。

初次 OLS 图捕获因常量需要从 CPU 复制而在首份测试分数前停止，改用完全相同的原生回归，无旧结果进入对比。纯时域正常参考进程先于共享标尺就绪，已改为自行原子创建或读取同一标尺，恢复该进程；评分工作者未重启。时域 59 个分片逐一核对网络、范围、可用时间及原生前向，按原始端点顺序拼接。四卡负载不等时可将未开始的分片交由空闲卡处理。所有 32 份正常参照、37 份 SKAB 片段到齐后独立执行 merge、evaluate time、collect final。原评分与新增融合的 7292 行指标通过逐轴检查，独立 AP/ROC 最大差小于 6×10⁻¹⁶。verify.csv 记录 18 组独立推理入口的正常面板对照。历史 900 组四指标复算差为零。公开目录不含私有权重、原始观测与逐点银行。
