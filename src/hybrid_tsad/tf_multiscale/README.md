# 完整 TF 的多尺度自身预测和读取复现

基准为 0506b869a6884d805a0f2bf2b1c6ed113e1e27b2。仅在授权环境使用。执行目录为仓库根目录，环境与 [TF](../conditional_response/README.md) 相同。保留历史 results 树与指标依赖。将 ATTR_DOC 指向 [innovation_read](../../../docs/experiments/lag_masked/range_restoration/innovation_read)，默认即此目录。读入 balanced_interaction、visibility_generic、conditional_denoising、generic_structure 的既有登记与 preserved_own_read 四张汇总表。需要完整的 TF、P、DN-Read、上一轮发送端实验、TEP / HAI FIT 与 SELECT、公共数据及历史数值轴。原始材料和权重均不随 Git 发布。

## 仅推理

使用已有的 results/tf_multiscale_1218_v3，保留 plan.json、own16.pt、frozen.json、A-MS 与 AR-MS 各自的 final.pt 和 final.json，以及原始 TF/Z.pt 和加载器依赖。单独推理不读取完整 DN、旧跨变量模块、旧分数或标签。输入为归档坐标 FP32 的 B × C × 192 数组，缺测写 NaN。运行以下命令，得到一维系统 logit，值大更异常。此处只部署主候选。

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m hybrid_tsad.tf_multiscale.inference input.npy output.npy
```

## 整轮重放

仅在**全新的结果目录**执行。重新训练前保持历史权重及分数只读。严禁将其他运行残留的完成标记混入此次任务。以下为 bash 调度示例，使用四张独立 GPU，环境变量与上文相同。每个进程必须正常退出。有依赖的进程等待上一步的封存文件。若某步中断，先排查日志，避免把队列等待误判为通过。首轮过程包含运行中编写统计及复核程序的时间间隔，计时不要求与脚本一致。

```bash
set -eu
run() {
  card=$1
  stage=$2
  shift 2
  CUDA_VISIBLE_DEVICES="$card" python -u -m "hybrid_tsad.tf_multiscale.$stage" "$@"
}
run 0 checks
run 0 train R16 & a=$!
run 1 train AR16 & b=$!
run 3 train A-MS & c=$!  # 此进程固定接续 AR-MS，不另起第五次训练
run 2 readout T0 A16 & d=$!
run 0 readout R16 AR16 & e=$!
run 1 readout A-MS & f=$!
run 3 readout AR-MS & h=$!
for pid in "$a" "$b" "$c" "$d" "$e" "$f" "$h"; do wait "$pid"; done
run 0 evaluate
run 0 public 0 & a=$!
run 1 public 1 & b=$!
run 2 public 2 & c=$!
run 3 public 3 & d=$!
run 1 controlled & e=$!
run 2 verify & f=$!
wait "$e"
run 0 mechanisms & g=$!
for pid in "$a" "$b" "$c" "$d" "$f"; do wait "$pid"; done
run 0 public seal
run 3 inference & h=$!
run 0 measure
run 0 recheck
wait "$g"
wait "$h"
run 3 inference cost
run 0 release
```

- checks 独立抽取 DN 自身函数并检查遮挡和权限。train 仅保存学习过的差异模块。readout 的 14 组系数来自同一源编辑流，不能按域选择。evaluate 生成 frozen.json。verify 检验微批与整批梯度、独立遮挡、原读出、整窗平移与缺测。
- public 按原四段的整数批边界自动领取小片。合并与重新加载后才允许 measure 读标签。controlled 在独立背景上冻结运行，mechanisms 对同一背景的所有格子和模型配对。CPU 并行使用 Linux fork，单进程限制 BLAS 线程。
- release 在私有目录生成 release/ 汇总。提交前检查无权重、逐窗值、机器配置或个人路径。用结果目录中的 checksums.json 核验 CSV 与 JSON。哈希用于核对一轮的对象身份，时钟、GPU 和 PyTorch 序列化会影响重新执行后的文件哈希。

[结论和评价](../../../docs/experiments/tf_multiscale_1218/README.md)
