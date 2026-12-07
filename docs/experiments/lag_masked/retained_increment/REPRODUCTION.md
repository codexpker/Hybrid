# 固定源增量适配的复现层次

外部位置先引用[已封存三权限主表](../external_comparison/README.md)，固定定义见[PROTOCOL](PROTOCOL.md)。不新增公共Z、不覆盖旧正式结果，不将本轮U和旧F改写成完整新版本Z/U/F。

## 公开CSV到表格

全精度发布CSV生成Markdown与LaTeX，不读取原数据或权重：

```powershell
$env:PYTHONPATH='src'
python -m hybrid_tsad.lag_masked.retained_results render --input docs/experiments/lag_masked/retained_increment --output tmp/retained_csv_rebuild
```

该命令只重排版已有数字，不重新计算AP或重新训练。外部表沿原external_comparison入口；交换诊断固定Z评分embedding，与正式学生embedding分开。

## 权重评分与指标

数值工作区仍需合法目标原观测、相同预处理绑定、原计划及权重；未公开原数据、权重或完整残差。QUERY沿原五组mask和评分，在完整W192窗末发布。

```sh
python -m hybrid_tsad.lag_masked score --seed 2025 --arm full --stage U --task PSM --batch 64 --update-rule retain_increment
python -m hybrid_tsad.lag_masked score --seed 2025 --arm full --stage S --task PSM --batch 64 --update-rule retain_increment
python -m hybrid_tsad.lag_masked.retained_results collect --workers 6
```

最后一条先核对全部31个2000步端点、60份QUERY银行及31份机制回执，才加载目标评价标签。检查source SHA、源计划、参数更新、教师不变及固定输入Delta，再按既有独立AP/ROC与固定VUS实现计算。SMD先逐设备再等权平均28台，单种子不报跨种子SD。

## 固定训练与队列

使用旧完整full源selected，SHA及步号见[checks](checks.json)和[registration](registration.json)。环境沿用PyTorch2.12.0/CUDA13.0/torch-frft0.8.1，未安装或重建；真实批次路径检查已经执行。这不是从公开CSV冷启动复现。

```sh
python -m hybrid_tsad.lag_masked.retained_checks
CUDA_VISIBLE_DEVICES=0 python -m hybrid_tsad.lag_masked.retained_queue --worker 0
CUDA_VISIBLE_DEVICES=1 python -m hybrid_tsad.lag_masked.retained_queue --worker 1
CUDA_VISIBLE_DEVICES=2 python -m hybrid_tsad.lag_masked.retained_queue --worker 2
CUDA_VISIBLE_DEVICES=3 python -m hybrid_tsad.lag_masked.retained_queue --worker 3
python -m hybrid_tsad.lag_masked.retained_queue --status
```

队列固定31次训练、60份评分、31次机制与31次交换，独占声明、不按成绩跳过任务。实际工程错误发生时保留失败，修复对应路径并从合法latest状态继续；不重置已完成端点。没有以可训练特征缓存替代真实学生前向。

S只删除目标项，不实例化Target，不改变两源系数或抽样。教师eval无随机数消耗，学生dropout保留0.2；每个源微批次按旧种子重置，S不因少目标前向而改变源随机流。

## 运行身份与成本

本轮全部固定作业已经完成。[资产与实际成本](ASSETS_AND_COST.md)区分成功作业、保留的失败尝试、额外只读核验和未完整计量的启动开销；[最终核验](final_verification.json)记录同轴配对、全部设备/事件及干净目录CSV重建的实际范围。

队列启动时对应提交`c9b22e5ccd0853c503697cf71f3d5a0ab131c6b1`的训练/提取实现；registration固定新增运行模块内容SHA，检查点保存实际导入包的CODE_SHA。活跃进程的文件保持不变，后续CPU收集/CSV排版入口另记。

函数交换在SMD的大数值窗口触发原绝对重组容差：约127.85的分数处误差2.29e−5，仅3个float32 ULP；源原生分数仍与直接前向及旧银行吻合。见[数值见证](swaps/recomposition_numeric_check.json)和[代码等价范围](swaps/numeric_guard_code_witness.json)。只把代数重组验证改为atol1e−5加rtol1e−6，原生银行复现仍用绝对1e−5；分数、公式、输入及模型均未改变。未启动诊断先用同一队列flock暂缓，允许活跃诊断及训练/评分自然完成后重新加载校验，不发停止信号、不丢弃训练状态。保留所有失败成本，修复后仅重算未完成诊断，已完成权重和评分不重跑。运行期CODE_SHA的分段身份如实保留，不能把仅辅助校验改动当作另一模型的收益。

每个端点保存完整教师和学生、学生Adam状态、实际步号、curve、固定面板及retained_witness。评分及机制回执绑定各自权重和银行SHA。教师的额外前向计入实测作业墙钟；wrapper内计数不包含单独等价检查的前向，后者另列。共享GPU进程小时不等于独占有效训练小时。旧SOURCE SELECT、预处理和F资格均不变。

[固定推理开销核验](inference_overhead.json)在HAI正常SELECT与SWaT U-FIT各四窗、原五组mask下，预热3轮并固定交替计时10轮；没有QUERY或参数更新。源完整模型→保留增量模型的批次中位墙钟分别为0.154945→0.183899秒、0.087582→0.093553秒（约1.187/1.068倍）。这是共享卡上的batch4测量，不能当作QUERY batch64或独占部署吞吐保证。模型状态字节734056→1414376；分别只驻留一个模型核对峰值分配，输入仍驻留。额外核验脚本14.491秒另计，Python启动前部分未单独计时；[复建脚本](reproduction/inference_overhead.py)与实际执行SHA一致，未修改正式运行包。

31份交换银行封存后才运行其CPU收集：

```sh
python -m hybrid_tsad.lag_masked.retained_swap --collect
```

所有目标和旧机制已有开发暴露，功能核验不构成独立检测确认。正文仅更新实数证据支持的结论，不生成新PDF。
