# CATCH / PCA 必要补齐：权限、真实入口与执行状态

本项接续 b17f78d，仅补外部完整方法，不能由内部read权限对照替代。旧PSM评分直接复用；新增配置在目标评分前封存于 [registration.json](registration.json)。不使用QUERY标签拟合、选权或调参。所有目标已有开发暴露。

## PCA：已完成

SWaT和完整SMD28均已完成真实PCA拟合与评分，public/QUERY四指标见 [entity.csv](entity.csv)。这是`sklearn.decomposition.PCA(svd_solver="full")`的正交残差，不是其他预测器的代称。沿用原PSM PCA的95%正常方差规则、最多C−1个主成分、最多50000个等距正常FIT点及平均平方残差；不做阈值搜索。

预处理另用同一正常FIT原观测拟合StandardScaler。SWaT FIT是正常记录[0,396000)，SMD沿既定scaler_fit为正常记录前60%。仅使用许可正常数据，未用SELECT或QUERY选主成分。PCA按单时间点发布，不能将其与W192模型称完全相同上下文。确定性拟合只有一份，无跨训练种子标准差。原PSM存档保留原规则/身份。

## CATCH：真实作者入口与固定执行合同

作者源码在私有`repos/CATCH`，固定revision `3647c69be5eb56649b072596cf89098e689e20c3`。入口为`ts_benchmark.baselines.catch.CATCH.CATCH.detect_fit/detect_score`；直接导入完整真实数据模型，未使用旧双通道边界脚本，也未重写CATCH网络。作者源码/数据不进入Git。这是作者完整实现接入本项目固定数据协议，不声称精确复现CATCH论文的数据和全部成绩。适配器只保留既有NumPy `Inf`拼写兼容和无关包`__init__`导入规避；实际CATCH和所需utils逐文件核对固定作者tree。

SWaT与SMD分别读取作者正式`SWAT_script/CATCH.sh`和`SMD_script/CATCH.sh`：SWaT W2048、patch256、stride64、batch32、3 epoch；SMD W192、patch8、stride8、batch64、5 epoch，其余原默认或脚本值均在登记文件。正常数据按作者原生80/20时间切分；Scaler仅拟合原生80% FIT，验证重构MSE早停选择权重。不把目标正常训练权限与源冻结Z混为严格匹配。

本次新增CATCH固定seed2025，一种子结果不报跨种子SD。SWaT使用固定正常495000×31和测试449919×31；SMD每台38维，全部28台，不拼接设备、不用固定C=2输入。旧PSM三种子单列其存档种子数。

作者原生detect_score对不重叠完整窗口展平评分，分数在包含它的整窗结束时才可用。SWaT覆盖全局[495000,943512)，较稳定W192公共轴有尾部裁剪；必须另列“含CATCH共同端点”重新从银行算指标，不能复制原AP。SMD同理按每台实际完整192窗尾部求交。保留原公共主表及其范围。

SWaT 12步profile仅用于测时，使用单独进程/模型/优化器，与正式训练目录分离；正式训练重新设置seed2025、重新实例化模型和Adam。实测386716992参数，额外峰值7.533 GB，主步中位0.503716秒，12312批/epoch；3 epoch纯主更新约5.17小时，计验证与IO预计5.7–6.3小时，共享GPU负载使预计有误差。这不是省略训练的理由。启动时GPU3与既有其他项目作业共享，随后按内部队列退出/空闲的实际核验接入其余卡，不停止其他项目；实际完成状态及成本以独立claim/receipt为准。SMD旧正式测时约567秒/台只能作排程参照，不能冒称本次成本。

## 可运行入口

```sh
python -m hybrid_tsad.lag_masked.external_baselines register
python -m hybrid_tsad.lag_masked.external_baselines pca --task all
CUDA_VISIBLE_DEVICES=3 python -m hybrid_tsad.lag_masked.external_queue --worker 3
# 有可用GPU时可加入不同worker；同一队列原子领任务，不重复训练。
python -m hybrid_tsad.lag_masked.external_baselines measure
```

私有产物为`results/lag_masked_external_v1/`，包括输入/源码/权重/评分身份与计时；公开表仅发布全精度指标、配置和必要回执，不发布原观测或权重。采分后才由独立measure导入目标标签；AP/ROC用独立实现交叉核对，VUS沿用原固定实现。断点/失败产物保留并按具体问题处理，不将缺训练、缺评分、轴不兼容或实现错误笼统合并为NA。

旧CATCH单台machine-1-7的实际复用核对见[reuse_checks.json](reuse_checks.json)：其原生80/20正常角色一致，不能笼统说角色不同；但未保存2025端点（仅seed0有完整权重），旧pickle与当前绑定txt存在最多2.98e−8数值差，不能冒充本次固定2025、同数值身份的全SMD结果。旧单台结果独立保留。

### 日期索引的数据流核验

适配器的虚拟1秒日期索引仅满足作者DataFrame接口：`detect_hyper_param_tune`通过`pd.infer_freq`设置`config.freq`，但该CATCHModel构造/forward及频率损失均不读取此字段。真正的异常检测入口走SegLoader，数值转换丢弃DataFrame索引，返回观测块；不走同文件另一个带time_mark的DatasetForTransformer。对4096×31真实正常观测，只将索引从1秒改为1分钟后，实际2×2048×31输入batch逐位相同，配置仅freq字段改变。见[index_metadata_check.json](index_metadata_check.json)。没有新增真实日历、控制或外生时间信息，也不能把虚拟1秒称作已核验物理采样间隔。正在训练的配置未更改。

作者SegLoader的第二个输出是观测占位数组，detect_score返回的第二个对象也是分数副本；本适配器都不把它们当真实异常标签，只保存第一份分数及原始索引。真实评测标签仅由封存后的独立measure入口读取。
