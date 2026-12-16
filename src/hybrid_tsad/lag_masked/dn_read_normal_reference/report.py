"""Rebuild the static diagnostic report from de-identified aggregate tables."""

from html import escape
from pathlib import Path
import sys
from ..time_visibility.report import STYLE, table, links
from ..visibility_generic.tables import read


def render(root):
    def f(k):
        return read(root, k)

    def tab(df, keys, names, signed="", digits=5):
        return table(df, keys.split(), names, signed.split(), digits)

    text = (root / "ANALYSIS.md").read_text(encoding="utf8")

    def note(key):
        _, sep, part = text.partition("<!-- " + key + " -->")
        assert sep
        return "".join(
            f"<p>{escape(line)}</p>"
            for line in part.split("<!--")[0].strip().split("\n\n")
        )

    main = (
        f("main")
        .set_index(["domain", "arm"])
        .loc[[(d, s) for d in ["PSM", "SMD"] for s in ["Z", "S", "U", "NREF"]]]
        .reset_index()
    )
    main["access"] = main.arm.map(
        dict(Z="源模型", S="源续训", U="无标签混合", NREF="标注正常参照")
    )
    pair = (
        f("paired")
        .set_index(["domain", "comparison"])
        .loc[[(d, "NREF-" + s) for d in ["PSM", "SMD"] for s in ["S", "Z", "U"]]]
        .reset_index()
    )
    cov = f("coverage")
    dist = f("distribution")
    spread = f("device_summary").query("metric=='AP'")
    devices = (
        f("devices")
        .pivot(index="file", columns="comparison", values="AP")
        .reset_index()
    )
    devices = devices.merge(
        f("devices").query("comparison=='NREF-S'")[["file", "AP_wins"]], on="file"
    )
    ev = f("event_summary").query("duration=='all'")
    cases = f("cases").drop_duplicates(["file", "start", "stop", "comparison"])
    mech = f("mechanism")

    def wide(task):
        x = (
            mech[mech.task == task]
            .pivot(index=["level", "role"], columns="direction", values="auc")
            .reset_index()
        )
        x.role = x.role.replace({"PSM": "U-PSM", "SMD": "U-SMD"})
        return x

    labels = "AP ROC-AUC VUS-PR VUS-ROC TPR₅"
    metrics = "AP ROC_AUC VUS_PR VUS_ROC tpr5"
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DN-Read ｜ 已标注正常目标参照</title>
<style>{STYLE}
p,a,summary{{overflow-wrap:anywhere}}details{{margin:1rem 0}}summary{{cursor:pointer;color:#075e59}}
thead th{{position:sticky;top:0}}.x{{max-height:37rem}}
@media print{{.x{{max-height:none}}table{{font-size:9pt}}}}
</style><main><header><div class="eyebrow">DN-READ　/　额外 ADAPT 标注权限　·　固定 QUERY</div>
<h1>换成已标注正常的目标窗口，读取更新能否改善检测？</h1>
{note("lead")}
<nav><a href="#results">主结果</a><a href="#plan">窗口替换</a><a href="#device">28 台设备</a><a href="#events">读取与事件</a><a href="#time">动态能力</a><a href="#decision">决定与复现</a></nav></header>
<section id="results"><h2>01　先看目标数据是否提供净收益</h2>
<p>同一种子的 S、U 和 NREF 从同一 Z 独立启动，均固定 2,000 步。S 只续训正常源。U 加入目标混合观测。NREF 用 ADAPT 标注替换 U 的污染窗口。NREF 只用于诊断，不能作为无监督成绩或性能上界。</p>
{tab(main, "domain arm access " + metrics + " AP_std", "域 状态 训练权限 " + labels + " AP种子SD")}
<h3>配对差与不确定性</h3>
{tab(pair, "domain comparison AP AP_2025 AP_2026 AP_2027 AP_std lo hi", "域 差值 平均ΔAP 2025 2026 2027 种子SD 95%下端 95%上端", "AP AP_2025 AP_2026 AP_2027")}
<p>前两项比较检验能否超过同曝光续训和原模型，第三项估计整套替换政策的影响。三个种子衡量训练变化。区间在每条记录内配对重加权事件与正常时间块，设备集合固定。原 QUERY 有开发暴露。</p>
{note("results")}
<details><summary>全部排名与工作点差值</summary>
{tab(pair, "domain comparison " + metrics + " fpr tpr", "域 差值 " + labels + " 实际FPR 实际TPR", metrics + " fpr tpr")}</details>
<h3>同一源正常阈值规则下的实际代价</h3>
{tab(main, "domain arm tpr5 fpr tpr", "域 状态 经验TPR₅ 实际FPR 实际TPR")}
{note("cut")}
{links("main.csv", "by_seed.csv", "paired.csv", "effects.csv", "ap_intervals.csv", "blocks.csv", "normal.csv")}</section>
<section id="plan"><h2>02　替换同时改变了哪些输入特征？</h2>
<p>每域 32,000 个槽。逐机从实际抽到过的正常端点中按最低累计曝光替换。整段 192 点均无异常标注才符合正常资格。未动原正常槽和机器分配。不同种子共用同一份计划。</p>
{tab(f("plans"), "domain slots replaced unique stream", "域 原计划槽 替换数 正常候选数 排列流")}
{tab(dist.query("task=='all_slots'"), "domain arm end_p05 end_p95 energy_mean energy_p50 energy_p95 diff_energy_mean diff_energy_p95", "域 状态 末点P05 末点P95 平方能量均值 中位数 P95 差分能量均值 差分P95", "", 4)}
{note("plan")}
<details><summary>逐记录原计划及正常候选覆盖</summary>{tab(cov, "task slots contaminated replaced unchanged candidates", "记录 总曝光 污染比例 替换 保留 正常候选")}</details>
{links("plans.csv", "coverage.csv", "distribution.csv", "PROTOCOL.md")}</section>
<section id="device"><h2>03　所有 SMD 设备等权</h2>
{tab(spread, "comparison mean median wins ties losses all_up all_down top3", "AP差 均值 中位数 胜 平 负 三次胜 三次负 前三占比", "mean median")}
{note("devices")}
<p>胜负按三次训练平均差。前三占比以全部正差之和为分母。U 和 NREF 在每个种子各用一份共享权重，未逐机选择。</p>
{tab(devices.sort_values("NREF-S"), "file NREF-S NREF-Z NREF-U AP_wins", "设备 NREF−S NREF−Z NREF−U 超过S次数", "NREF-S NREF-Z NREF-U")}
{links("devices.csv", "device_seed.csv", "device_summary.csv", "device_spread_seed.csv", "by_record.csv")}</section>
<section id="events"><h2>04　固定自身后，关系读取保住了多少判别信息？</h2>
<p>前两列 AP 用五视图平均预测的纯残差。正式分先逐视图取末点绝对误差并加末片余弦偏离，再平均通道与视图。读取差只比较同权旁路与联合预测。</p>
{tab(main, "domain arm own_AP joint_AP read_AP order_gap cosine_gap AP", "域 状态 own joint 读取差 归约次序差 加余弦差 正式AP", "read_AP order_gap cosine_gap")}
{tab(f("risk_effects").query("group!='negative'"), "domain comparison group joint_mse direct cosine official", "域 差值 样本 联合MSE 绝对项 余弦项 正式分", "joint_mse direct cosine official")}
{note("risk")}
<h3>事件相对同记录正常点的百分秩</h3>
{tab(ev, "domain comparison events up down tie delta_rank delta_rank_by_length normal_side event_side", "域 差值 事件数 上升 下降 平 等权Δ 长度加权Δ 正常侧 事件侧", "delta_rank delta_rank_by_length normal_side event_side")}
{note("events")}
<details><summary>最长事件与 AP 增减贡献最大的事件</summary>{tab(cases, "file comparison start stop delta_joint_mse normal_side event_side delta_rank macro_AP_change", "记录 差值 起点 终点不含 联合MSE 正常侧 事件侧 Δ秩 ΔAP贡献", "delta_joint_mse normal_side event_side delta_rank macro_AP_change")}</details>
{links("levels.csv", "risk.csv", "risk_by_file.csv", "events.csv", "events_seed.csv", "event_summary.csv", "rank_parts.csv", "cases.csv")}</section>
<section id="time"><h2>05　受控动态响应与微弱变化</h2>
<p>真实权重在原背景上的迁移。合并比较 EL、LE 对 EE、LL，分别固定发送端和接收端波形检验两方向。local 仅用于已知接收通道的解释，system 不知道受扰通道。</p>
{tab(wide("timing"), "level role both gEL gLE hEL hLE", "位置 状态 合并AUC EL−EE LE−LL EL−LL LE−EE")}
<h3>原八点 ±0.35σ</h3>
{tab(wide("weak"), "level role both positive negative", "位置 状态 合并AUC 正向 负向")}
{note("timing")}
{links("mechanism.csv", "mechanism_seed.csv", "mechanism_paired.csv", "noise.csv", "strata.csv", "controlled_banks.csv")}</section>
<section id="decision"><h2>06　方法决定与实现核对</h2>
{note("decision")}
{tab(f("training"), "seed domain weight active steps clipped seconds", "种子 NREF域 λ 更新参数 步数 裁剪步 耗时秒")}
{note("checks")}
<details><summary>首步、中点和末步的梯度记录</summary>
{tab(f("curve").query("step in [1,1000,2000]"), "seed role step N DN target source_grad target_grad grad clip", "种子 条件 步 源N 源DN 目标N 源梯度 目标梯度 合计 裁剪倍率")}</details>
{links("README.md", "REPRODUCTION.md", "training.csv", "curve.csv", "preservation.csv", "reload.csv", "scores.csv", "failed_attempts.csv", "replay.csv")}</section></main></html>"""
    (root / "report.html").write_bytes(html.encode())


if __name__ == "__main__":
    render(Path(sys.argv[1]))
