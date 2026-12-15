# 复现与交付

## 离线查阅

report.html 内嵌方法图、综述及结果，无外部脚本。METHOD.md 给出数学定义，MATRIX.md 给出文献定位。本轮基于 74a32ba6419bafd13099d278f4e2d248a7606f3e 的训练和评分资产。新读出的文件名用种子和状态标识，PSM、SMD 对应各自混合读出，S 为共享源续训。JSON 中的 model 是冻结 Time-G 完整检查点 SHA-256。每次读出训练取末端，不把中间曲线用作选权。

## 独立推理

本地私有包包含 engine、weights 和材料。对照编码沿用原标准化输入。仅使用可信来源的匹配检查点，原文件包含优化器元数据。命令在私有包解压目录执行，使用 Python、NumPy、PyTorch 与 torch-frft 0.8.1。输入为 float32 的 [B,192,C] NPY，原尺度见各目标 identity，窗内不能跨记录。输出 [B,3] 三列依次为原 Time-G 分、R 单读、E 组合。CPU 和 CUDA 均可，部署取第一列的排序。不同浮点环境可产生末位差异，接近零的 U−S 差没有可解释意义。

```bash
python -m engine.relation_evidence_train infer weights/2025_S.json weights/2025.pt input.npy scores.npy
```

仓库中对应入口为 hybrid_tsad.lag_masked.relation_evidence_train。三个预测器沿用 results/lag_masked_generic_structure_v1/real/Time/{seed}/GenericS/final.pt。配置与模型哈希不一致会拒绝加载。原始记录、检查点和逐点银行保留在内部，未写入 Git。

## 从原有银行复建

仓库根目录、完整研究数据环境和既有训练资产，CUDA A40，PyTorch 2.12.0+cu130。用全新结果目录执行下列命令。代码路径为 src/hybrid_tsad/lag_masked/relation_evidence*.py。已有结果可直接走离线构表，不在原封存目录重复运行训练。共享特征按 16000 个端点分片并以独占文件认领。中断时只处理缺少 JSON 回执的分片。生成的训练、校准和评价数据各有独立用途。模型代码不读取标签，测试标签只在封存后用于评价与描述性统计。

```bash
set -e
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
m=hybrid_tsad.lag_masked.relation_evidence
run_batch() {
  module=$1
  shift
  pids=()
  for i in "$@"; do
    CUDA_VISIBLE_DEVICES=$((i%4)) python -m "$module" "$i" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
}
run_batch "$m" 0 1 2 3
run_batch "${m}_train" 0 1 2
python -m "${m}_eval"
run_batch "${m}_syn" 0 1 2
python -m "${m}_check"
run_batch "${m}_attribute" 0 1 2 3
python -m "${m}_attribute" 4
r=results/lag_masked_relation_evidence_v1
d=docs/experiments/lag_masked/range_restoration/innovation_read/relation_evidence
cp "$r"/*.csv "$r"/202*.json "$r"/index.json "$r"/mechanism/*.csv "$d"/
python "$d/build.py"
```

离线构表另需 pandas、NumPy 和 mistune 3，读取同仓库 generic_structure/units.csv、generic_structure/normal_summary.csv、time_selective/all_tasks.csv。build.py 逐项核对 3 种子 Time 的全部公开单元及 87 个 QUERY 单元的四指标和经验 TPR，绝对容差 1e-10。原评价实现对 AP 和 ROC 双算，VUS 原 250 个秩阈值、0–100 范围。公共与 QUERY 使用各自原始银行，位置从零开始，事件右端不包含。SKAB 只在单个连续片段内构窗。各层宏平均顺序见报告。样本标准差只跨三个训练种子。

## 数据与证据索引

- index.json 核验 136 份特征及 279 份真实分数分片，含输入、模型、范围和文件摘要。训练特征维度为 [曝光数,原序或逆序,4]。PSM 与 SMD 每域 32,000 次，严格早于 QUERY 的第一完整足迹。TEP 和 HAI 各 16,000 次，三种子独立使用原计划。分数银行中 E-Z、E-S、E-U 共用同一冻结主干。
- 机制银行在结果目录 mechanism/controlled{seed}_{层号}.npz，层号顺序沿用 weak_readout.STRATA。最后两维为 Time、Own、FrFT、独立关系、E-S、Uniform 以及局部、系统。校准种子为 57000000 加层号乘 100000，弱变化与正控背景为 65000000 加同一偏移。时滞复用 propagation_timing 的两批及 2026135000 确认批，EE、LL、EL、LE。复核等权对照时，18 份原有五读出与原回放逐值相同。
- syn*.csv 逐条件含正负方向，prediction*.csv 是正常响应，views*.csv 是接收端前缀选边、注意力和读取增量。统计候选用前缀，不保证末片可见。legal_true 以真实对应末片至少一个发送值可见为条件。注意力为真实读取的四组软权重算术平均首选，不代表价值向量贡献，也不用于系统选边。视图间一致性按十个两两组合直接统计，五个遮挡不是独立训练样本。
- metrics.csv、events.csv 为真实逐项结果。composition.csv 用端点标签，coord.csv 限完整正常足迹。drift.csv 比较目标学习前后同点输出，受控机制并未换成适配权重。真实事件没有已核验的物理关系故障类别。event_changes.csv 的 min 与 max 是三个种子中最小和最大变化。相同设备或事件绝无择优剔除。SMD 排名统计先按设备再跨种子，事件统计的单独分母见表。
- runtime.csv 取第三个真实种子的前三类通道宽度检查，端到端复算与原组合银行最大绝对误差小于 6e-8。curve*.csv 为更新前的抽样损失、梯度及权重。正常 TEP/HAI 代理区分与混合曝光的代理区分分开，后者是训练数据表现。
- 校准面板只提供参考工作点。真实源 510 个 HAI 足迹与选权点隔开。合成阈值按六个条件的独立正常样本混合估计。末片机理评价复用既有生成规则，未把生成关系提供给预测器。
