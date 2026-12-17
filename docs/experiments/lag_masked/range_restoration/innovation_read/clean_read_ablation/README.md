# 辅助预测看干净窗口还是受扰窗口？

[方法决定](METHOD_DECISION.md) · [完整报告](report.html) · [外部总表](BENCHMARK.md) · [英文稿件更新](PAPER_UPDATE.md) · [复现入口](REPRODUCTION.md)

以 5b52f2a 为研究基点，三个新增 Clean-Read 端点各 2,000 步。比较方向为 DN-Read 减 Clean-Read。保留 DN-Read，去噪输入的独立检测贡献仅在部分任务成立。

- [预登记](PROTOCOL.md) · [训练身份](training.csv) · [权重与重载](reload.csv) · [自身保持](preservation.csv)
- [绝对值](main.csv) · [种子配对](primary.csv) · [设备](device_seed.csv) · [事件](events.csv) · [正常留出](holdout_delta.csv) · [动态](mechanism_paired.csv)
- [证据链](chain.csv) · [外部方法权限和结果](external.csv) · [历史银行](external_registry.csv) · [文献矩阵](../relation_evidence/MATRIX.md)