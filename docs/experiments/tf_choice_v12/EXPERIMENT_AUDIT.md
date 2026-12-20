# V12 实验核验与失败记录

结论为 WARN。review_independence 为 same-family，acceptance_status 为 provisional。独立上下文的只读复核覆盖代码、结果和一页判断，未复审成稿文字。复算一致不等于外部独立验证。另有授权环境内的独立目录重载。

## 证据与限制

|核查|结论|定位及结果|
|---|---|---|
|真值|WARN|real.py 145–169、454–485 校验分片后读取真实标签。SKAB 用 anomaly，其他轴沿用 trajectory_evaluation.py 29–36 和 timeradar_history_smd.py 181–189。未发现用预测生成真值。公开材料无法核实私有标签文件内容及完整历史访问记录|
|分数|PASS|cache.py 46–73，score.py 83–102。FIT 正常槽定中心，正常 SELECT 定 Q95。真实 AP 按原值排序。受控弱变化双向合并的 AP 沿用 tf_pool/paired.cpp 7、24–37 的类别等重口径|
|结果|PASS|index.json 14–53 的 38 份原表摘要通过。attempts.csv 及 processes.csv 的正式缓存、训练和最终分析均成功。12 条训练、14,400 步，48 行正式公开结果、24 行正式 QUERY 结果，每种子每状态 462 个事件|
|接线|WARN|train.py 95–116，panel.py 36–77、83–120，real.py 287–347，controlled.py 146–198、262–310。实际调用偏好损失、干预和指标。两份 SELECT 来自较早代码，已用最终版本逐值复验，详见下文|
|范围|PASS|ledger.py 163–185。每种子公开评分 67 条共 1,253,722 点，双类排序 64 条共 1,253,269 点，QUERY 29 条共 504,575 点。两轴重叠。主报告 2026–27，开发 2025|
|评价类型|PASS|公开与 QUERY 是 real_gt。banks.py 9–41 和 controlled.py 146–196 是 simulation_only。train.py 16–34 的相对胜负仅用于代理训练|

独立审阅从 segment.csv 按文件、域和种子复算两轴 14 项指标，从 strata.csv.gz 复算 5,814 行各 13 项，后者最大差为零。SMD、SKAB、M 共 572 项 AP 差与 1,000 次配对区间的最大差为 2.17×10⁻¹⁶。公开审阅不能替代原窗口重放。

## 执行环境和独立重载

原始源树基准 a7122cfab8bc7dafd8c2dfcde8c6f7d2ae1e49f3。Linux、四张 A40、Python 3.12.13、Torch 2.12.0+cu130、NumPy 2.4.6、pandas 2.3.3、scikit-learn 1.7.2、SciPy 1.15.3、GCC 13.3。登记 SHA-256 为 2827b08f35704e46be567f4bbbe262a837ef32295b4b9d8fc679630c2d1b4429。统一封印为 87af4bc85cba474a5e9d432e643d99ec45298b5cd77c4697cefa81e5c0b6a295。原始分片及权重摘要见 [索引](index.json)、[分片](shards.csv) 和 [权重](weights.csv)。

- 978 份分片含 972 份真实数值分片、3 份 SELECT 和 3 份受控银行。开标签前重新读取预测、轴、训练与缓存回执并校验。历史可复用对照的摘要和指标一致。真实分片首批完整路径与简化路径、边界重算误差均为零。
- [独立目录重放](independent.json)覆盖三种子四格及半权，逐一抽检五个真实记录和弱变化、整批时滞，共 105 次，最大绝对差为零。另核对空掩码、单通道、缺失值以及连同历史掩码的通道置换。密集相邻事件、分块接缝、并列分的 VUS 对照共 8 组，容差 1e−10。端点平移、全无效、权重和缓存检查见 cache.py、ledger.py、reproduce.py 和 release.py。
- 公开包只含研究代码、配置、统计和摘要。独立版本中 __init__.py 为 CRLF 单行模块说明，统一转 LF 会改变字节摘要，特在 Git 属性中保留原始字节。其余 19 个 Python 文件为 LF。

## 故障与恢复

1. 预评分冻结检查误用上轮 registration 字段。本轮改读 lock，首次失败发生在正式评分前。未改动模型与计划。
2. 受控同权替换缓存 q 时，Python 列表索引在 CUDA Graph 捕获中触发主机张量操作。改用连续切片，只影响辅助返回值的取法。此前完成的 2025、2026 SELECT 沿用原 panel.py 摘要 3535337a1c4fefc1e39b9d328b86eff5b0c10e90169b537277449f3c75e2e784。ledger.py 112–119 只对 SELECT 兼容这个摘要。reproduce.py 94–104 用最终代码逐值比对三个种子全部 511 个源窗口的每一列和各自阈值，通过后才发布。
3. 首次汇总调度因 ledger 未显式导出 base 失败。改为显式绑定后沿用封存分片重跑调度与分析。训练、分数和统计口径均未变。失败进程不计为额外成功任务。初轮评分日志覆盖约 34 卡秒，其中含已计入成本的两份 SELECT，额外占用估计约 16 卡秒。第一次调度约 124 秒，含并行等待，不可直接作为 GPU 时长。cost.csv 为完成任务统计，不代表含故障在内的全部物理耗时。
