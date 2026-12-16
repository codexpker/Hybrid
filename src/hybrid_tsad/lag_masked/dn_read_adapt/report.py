"""Static report with no private data dependencies."""

import sys
from html import escape
from pathlib import Path
from ..time_visibility.report import STYLE, table, links
from ..visibility_generic.tables import read


def render(root):
    def f(name):
        return read(root, name)

    def tab(x, cols, labels, signed="", digits=5):
        return table(x, cols.split(), labels, signed.split(), digits)

    copy = (root / "ANALYSIS.md").read_text(encoding="utf8")

    def note(key):
        _, sep, lines = copy.partition("<!-- " + key + " -->")
        assert sep
        return "".join(
            "<p>" + escape(x) + "</p>"
            for x in lines.split("<!--")[0].strip().split("\n\n")
        )

    m = (
        f("main")
        .set_index(["domain", "arm"])
        .reindex([(domain, state) for domain in ("PSM", "SMD") for state in "ZSU"])
        .reset_index()
    )
    p = f("paired").sort_values(["domain", "comparison"], ascending=[True, False])
    seeds = f("effects").query("comparison=='U-S'")
    devices = f("devices").query("comparison=='U-S'").sort_values("AP")
    es = f("event_summary").query("comparison=='U-S' and duration=='all'")
    ev = f("events").query("comparison=='U-S'")
    r = f("risk").query("group!='negative'")
    control = f("mechanism")

    def wide(frame):
        return frame.pivot(
            index=["level", "role"], columns="direction", values="auc"
        ).reset_index()

    timing = wide(control[control.task == "timing"])
    weak = wide(control[control.task == "weak"])
    dt = f("mechanism_paired").query("direction=='both' and level=='system'")
    g = f("curve")
    c = f("training")
    cal = f("normal")
    metrics = "AP ROC_AUC VUS_PR VUS_ROC tpr5"
    heads = "AP ROC-AUC VUS-PR VUS-ROC TPR₅"
    s = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DN-Read ｜ 混合目标数据带来多少检测增量？</title>
<style>{STYLE}
p,a,summary{{overflow-wrap:anywhere}}details{{margin:1rem 0}}summary{{cursor:pointer;color:#075e59}}
thead th{{position:sticky;top:0}}.x{{max-height:44rem}}
@media print{{.x{{max-height:none}} table{{font-size:9pt}}}}
</style><main><header><div class="eyebrow">DN-READ　/　混合无标签学习　·　固定 QUERY</div>
<h1>只更新跨变量读取，目标数据能否改善检测？</h1>
{note("lead")}
<nav><a href="#query">配对结果</a><a href="#devices">设备分布</a><a href="#events">读取与事件</a><a href="#controls">动态保持</a><a href="#train">训练与复现</a></nav></header>
<section id="query"><h2>01　同一初态与源曝光下的比较</h2>
<p>Z 为已完成源侧条件去噪的 DN-Read。S 从 Z 再做 2,000 步正常源及去噪学习。两个 U 也从 Z 启动，分别增加 PSM 或 SMD 的混合观测重构。S 在两域间共享。U−S 衡量目标项的增量，U−Z 衡量使用最终端点的总收益。</p>
{tab(m, "domain arm " + metrics + " AP_std", "域 状态 " + heads + " AP种子SD")}
{tab(p, "domain comparison " + metrics, "域 差值 " + heads, metrics)}
<h3>三次配对和固定评价样本的不确定性</h3>
{tab(p, "domain comparison AP_2025 AP_2026 AP_2027 AP_std lo hi", "域 差值 2025 2026 2027 种子SD 95%下端 95%上端", "AP_2025 AP_2026 AP_2027")}
<p>每个种子先在相同 QUERY 末点比较，SMD 先逐机再等权平均。种子 SD 衡量训练差异。区间来自 2,000 次共享的事件和正常时间块配对重加权，保持设备集合固定。QUERY 与 ADAPT 按完整窗口隔离，已经用于多轮开发。</p>
{note("results")}
<details><summary>每次训练的目标项增量</summary>{tab(seeds, "domain seed " + metrics + " fpr tpr", "域 种子 " + heads + " 实际FPR 实际TPR", metrics + " fpr tpr")}</details>
<h3>源正常阈值迁移</h3>
{tab(m, "domain arm tpr5 fpr tpr", "域 状态 经验TPR₅ 实际FPR 实际TPR")}
<p>经验 TPR₅ 由 QUERY 标签参与的 ROC 插值得到。实际两列使用各端点在同一组 510 个源正常窗口上确定的阈值。两者评估的问题不同。</p>{note("cut")}
{links("main.csv", "by_seed.csv", "effects.csv", "paired.csv", "ap_intervals.csv", "blocks.csv", "normal.csv")}</section>
<section id="devices"><h2>02　SMD 的设备分布</h2>
{tab(f("device_summary").query("metric=='AP'"), "comparison mean median wins ties losses all_up all_down top3", "AP差 均值 中位数 胜 平 负 三次胜 三次负 前三占比", "mean median")}
<p>胜负按每台设备三种子平均差计算。前三占比以正差总和为分母。</p>
{note("devices")}
{tab(devices, "file AP_2025 AP_2026 AP_2027 AP ROC_AUC VUS_PR VUS_ROC tpr5", "设备 Δ25 Δ26 Δ27 ΔAP ΔROC ΔVUS-PR ΔVUS-ROC ΔTPR₅", "AP_2025 AP_2026 AP_2027 " + metrics)}
{links("metrics.csv", "devices.csv", "device_seed.csv", "device_spread_seed.csv", "device_summary.csv")}</section>
<section id="events"><h2>03　从重构变化到异常排序</h2>
<p>own 是同权旁路。纯残差 AP 先平均五组预测。正式检测逐组取绝对偏差并加末片余弦偏离，再做通道和视图平均。下表沿计算顺序分解 AP，读取差只比较两个纯残差读出。</p>
{tab(m, "domain arm own_AP joint_AP read_AP order_gap cosine_gap AP", "域 状态 own joint 读取差 归约次序差 加余弦差 正式AP", "read_AP order_gap cosine_gap")}
<h3>完整正常足迹与事件点</h3>
{tab(r, "domain group arm own_mse joint_mse gain_mse direct cosine official", "域 样本 状态 自身MSE 联合MSE 读取收益 绝对项 余弦项 正式分")}
{note("risk")}
<h3>相对同记录正常点的百分秩变化</h3>
{tab(es, "domain events up down tie delta_rank delta_rank_by_length normal_side event_side", "域 事件 升 降 平 等权Δ 按长度Δ 正常侧 事件侧", "delta_rank delta_rank_by_length normal_side event_side")}
<p>百分秩用 0 至 1 表示。按两种替换顺序平均，正常侧与事件侧相加为事件等权变化。事件 AP 贡献另按正点精确率与域内机器权重计算。</p>
{note("events")}
{tab(f("cases").query("comparison=='U-S'").drop_duplicates(["file", "start", "stop"]), "file start stop length ref_rank new_rank normal_side event_side macro_AP_change", "记录 起点 终点不含 长度 S秩 U秩 正常侧 事件侧 ΔAP贡献", "normal_side event_side macro_AP_change")}
<details><summary>PSM 全部事件</summary>{tab(ev.query("domain=='PSM'"), "start stop length delta_joint_mse delta_direct delta_cosine delta_rank macro_AP_change", "起点 终点不含 长度 Δ联合MSE Δ绝对项 Δ余弦 Δ秩 ΔAP贡献", "delta_joint_mse delta_direct delta_cosine delta_rank macro_AP_change")}</details>
{links("levels.csv", "risk_effects.csv", "risk_by_file.csv", "events.csv", "events_seed.csv", "event_summary.csv", "rank_parts.csv", "cases.csv")}</section>
<section id="controls"><h2>04　真实权重在配平时滞和微弱变化上保留了什么？</h2>
<p>PSM 和 SMD 表示在对应域更新后的 U。local 使用已知接收端作诊断，system 不知道受扰变量。合并时滞比较 EL、LE 和 EE、LL。前两方向列固定发送波形，后两列固定接收波形。三批相同背景按噪声、滞后与批次等权汇总。</p>
{tab(timing, "level role both gEL gLE hEL hLE", "位置 模型 合并AUC EL–EE LE–LL EL–LL LE–EE")}
<h3>原始 ±0.35σ，持续八点</h3>
{tab(weak, "level role both positive negative", "位置 模型 合并AUC 正向 负向")}
{note("timing")}
<details><summary>系统合并增量与分噪声结果</summary>
{tab(dt, "task comparison auc auc_std auc_min auc_max", "任务 差值 平均ΔAUC SD 最低 最高", "auc auc_min auc_max")}
{tab(f("noise").query("level=='system' and direction=='both'"), "task noise role auc ap", "任务 噪声 模型 AUC AP")}</details>
{links("mechanism.csv", "mechanism_seed.csv", "mechanism_paired.csv", "noise.csv", "strata.csv", "control_cells.csv", "controlled_banks.csv")}</section>
<section id="train"><h2>05　更新权限、成本与复现</h2>
<p>输入为 192 点，接收端保留原五组互补遮挡，同伴可见至窗末并排除自身。固定编码器、过去预测、输出头与评分嵌入。源侧保留正常重构、patch、过去项和条件去噪。目标端观察值只用于遮挡自监督，未提供异常标签或干净响应。</p>
{tab(c, "seed condition weight active steps clipped seconds peak", "种子 条件 λ 参数 步数 裁剪步 秒 峰值字节")}
{tab(cal, "seed role threshold cal_FPR TEP_risk HAI_risk", "种子 条件 阈值 校准FPR TEP风险 HAI风险")}
<details><summary>裁剪前梯度范数和模型更新</summary>
{tab(g[g.step.isin([1, 1000, 2000])], "seed role step source_grad target_grad grad clip", "种子 条件 步 源梯度 目标梯度 总梯度 裁剪倍率")}</details>
{note("checks")}
{links("README.md", "PROTOCOL.md", "REPRODUCTION.md", "training.csv", "curve.csv", "zero.csv", "preservation.csv", "scores.csv", "reload.csv")}</section></main></html>"""
    (root / "report.html").write_bytes(s.encode())


if __name__ == "__main__":
    render(Path(sys.argv[1]))
