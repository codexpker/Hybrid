"""Render a self-contained research report. All inputs are exported aggregate tables."""

import sys
from html import escape
from pathlib import Path
from ..time_visibility.report import STYLE, table, links
from .tables import read
from .design import ARMS, PAIRS

METRICS = "AP ROC_AUC VUS_PR VUS_ROC tpr5".split()
PAIRED = [a + "-" + b for a, b in PAIRS]
LABEL = {a + "-" + b: a + " − " + b for a, b in PAIRS}
LEVELS = list(ARMS) + PAIRED
ORDER = ["PSM", "SWAT", "SMD", "SKAB"]


def tab(x, columns, names, signed="", digits=4):
    assert len(x)
    return table(
        x.replace(
            {
                "comparison": LABEL,
                "domain": {"SWAT": "SWaT"},
                "panel": {"query": "QUERY", "public": "公开"},
                "kind": {"syn": "合成", "real": "真实源"},
            }
        ),
        columns.split(),
        names,
        signed.split(),
        digits,
    )


def panel(v, by="comparison", values=PAIRED):
    x = v[v[by].isin(values)].copy()
    x["ix"] = x[by].map(values.index)
    x["dx"] = x.domain.map(ORDER.index)
    return x.sort_values(["panel", "dx", "ix"])


def plot(data):
    """Pair the two training effects in each domain on the same AP scale."""
    delta = data[(data.panel == "public") & data.comparison.isin(PAIRED[:2])]
    size = float(delta.AP.abs().max()) * 1.15
    z = 490
    svg = [
        '<div class="x"><svg width="895" viewBox="0 0 895 272" role="img" aria-label="四域 O-DN 相对两种开放同伴对照的 AP 变化" font-size="14" xmlns="http://www.w3.org/2000/svg">'
    ]
    svg.append(
        '<text x="15" y="21" fill="#173d4c">O-DN 相对两种对照的公共 AP 差</text><text x="618" y="21" fill="#48649a">● 相对 O-N</text><text x="733" y="21" fill="#007260">● 相对 O-G</text>'
    )
    for i in [-1, -0.5, 0, 0.5, 1]:
        x = z + 305 * i
        stroke = "#b1bbbf" if i == 0 else "#e8eeee"
        svg.append(
            f'<path d="M{x} 35v200" stroke="{stroke}"/><text x="{x}" y="259" fill="#45616b" text-anchor="middle">{size * i:+.3f}</text>'
        )
    for i, d in enumerate(ORDER):
        y = 57 + i * 50
        svg.append(
            f'<text x="15" y="{y + 5}" fill="#183846">{d.replace("SWAT", "SWaT")}</text>'
        )
        for j, c in enumerate(["#48649a", "#007260"]):
            v = float(
                delta.loc[
                    delta.domain.eq(d) & delta.comparison.eq(PAIRED[j]), "AP"
                ].item()
            )
            x = z + 305 * v / size
            a, b = (8, "start") if v >= 0 else (-8, "end")
            h = y - 8 + 16 * j
            svg.append(
                f'<path d="M{z} {h}H{x}" stroke="{c}" stroke-width="4"/><circle cx="{x}" cy="{h}" r="4" fill="{c}"/><text x="{x + a}" y="{h + 5}" fill="{c}" text-anchor="{b}">{v:+.4f}</text>'
            )
    return "".join(svg) + "</svg></div>"


def real(f, note):
    p = panel(f("paired"))
    x = panel(f("main"), "arm", list(ARMS) + ["Generic", "Base"])
    s = plot(p) + note("real")
    s += "<h3>公开与冻结 QUERY · 三次训练均值</h3><p>各数据集前三行均从同种子的 Time-Base-S 再训练 2,000 步。历史两行从更早的 Z 各训练 2,000 步，只定位实际性能。AP 后为三次训练样本标准差。TPR₅ 在有标签 ROC 上插值。</p>"
    s += tab(
        x.replace(
            {"arm": {"Generic": "历史 Time-Generic", "Base": "父状态 Time-Base-S"}}
        ),
        "panel domain arm AP AP_std ROC_AUC VUS_PR VUS_ROC tpr5",
        "范围 数据 模型 AP SD ROC-AUC VUS-PR VUS-ROC TPR₅",
        digits=5,
    )
    s += links(
        "main.csv",
        "by_seed.csv",
        "historical_differences.csv",
        "historical_seed.csv",
        "references.csv",
        "metrics.csv",
    )
    s += "<h3>同一开放信息下的训练目标差异</h3><p>O-DN 减 O-N 衡量加入去噪的作用。O-DN 减 O-G 比较正常响应恢复和编辑排序。两项辅助目标按相同初态梯度定权政策独立定标。O-G 减 O-N 为已有参照。</p>"
    s += tab(
        p,
        "panel domain comparison AP ROC_AUC VUS_PR VUS_ROC tpr5",
        "范围 数据 比较 ΔAP ΔROC ΔVUS-PR ΔVUS-ROC ΔTPR₅",
        " ".join(METRICS),
        5,
    )
    ci = (
        f("ap_intervals")
        .query("seed=='mean'")
        .rename(columns={"statistic": "comparison"})
    )
    vc = p.merge(
        ci.drop(columns="AP"),
        on=["domain", "panel", "comparison"],
        validate="one_to_one",
    )
    s += "<details><summary>逐种子 AP 差、训练标准差及时间块 95% 区间</summary><p>模型配对差直接按训练种子列出。另以事件和 1,536 点正常块为单位，2,000 次配对指数重加权，同一抽样跨模型共用。少于两个事件或两个正常块的片段固定。全固定时留空。</p>"
    s += (
        tab(
            vc,
            "panel domain comparison AP_2025 AP_2026 AP_2027 AP_std lo hi fixed_segments",
            "范围 数据 比较 2025 2026 2027 SD 下界 上界 固定段",
            "AP_2025 AP_2026 AP_2027 lo hi",
            5,
        )
        + "</details>"
    )
    s += links("paired.csv", "effects.csv", "ap_intervals.csv", "blocks.csv")
    s += (
        "<h3>源阈值转移</h3>"
        + note("cut")
        + "<p>510 个 HAI 正常末点的第 486 小分数，各模型独立定标，严格大于触发。以下按实际标签统计 FPR 与 TPR，与上表的 ROC 插值分开。</p>"
    )
    s += tab(
        x[x.arm.isin(ARMS)],
        "panel domain arm fpr tpr tpr5",
        "范围 数据 模型 实际FPR 实际TPR TPR₅",
    )
    return s + links("normal.csv", "scores.csv", "segments.csv", "by_file.csv")


def diagnostic(f, note):
    s = note("read")
    v = panel(f("reading_means"), "arm", list(ARMS))
    s += "<p>own 是同一权重去掉读取，不是独立训练的 Own-G。own 与 joint 先均值预测再取绝对值。读取增量为 joint AP 减 own AP。其后改为逐视图先取绝对值，再加入余弦得到正式 AP。下表是固定顺序的记账，改变顺序可能改变归因。</p>"
    s += tab(
        v,
        "panel domain arm own_AP joint_AP read_AP order_gap cosine_gap AP",
        "范围 数据 条件 own joint 读取 归约次序 余弦 正式AP",
        "read_AP order_gap cosine_gap",
        5,
    )
    s += links(
        "reading_means.csv", "reading_by_file.csv", "reading_seed.csv", "reading.csv"
    )
    a = panel(f("device_summary").query("metric=='AP'"))
    s += "<h3>哪些设备或文件受益</h3>" + note("units")
    s += "<p>先取同一设备三次配对差的均值。前三占比按最大的三项正增量除以全部正增量计算。全升与全降要求三个种子同向。SKAB 先在段内评分，再按文件汇总。</p>"
    s += tab(
        a,
        "panel domain comparison mean median wins ties losses all_up all_down top3",
        "范围 数据 比较 平均 中位 升 平 降 全升 全降 前三占比",
        "mean median",
        5,
    )
    for fn, label in [("devices", "SMD 28 台"), ("skab_files", "SKAB 33 文件")]:
        z = (
            f(fn)
            .pivot(index=["panel", "file"], columns="comparison", values="AP")
            .reset_index()
        )
        s += (
            f"<details><summary>{label} · 配对 AP 差</summary>"
            + tab(
                z,
                "panel file " + " ".join(PAIRED),
                "范围 文件 DN−N DN−G G−N",
                " ".join(PAIRED),
                5,
            )
            + "</details>"
        )
    s += links(
        "devices.csv",
        "skab_files.csv",
        "device_seed.csv",
        "device_summary.csv",
        "device_spread_seed.csv",
    )
    v = panel(f("event_summary").query("duration=='all'"), values=PAIRED[:3])
    s += "<h3>事件证据与正常背景</h3>" + note("events")
    s += "<p>同段阴性样本为百分秩参照，并列记半。先平均三次训练，再数事件升降。两侧差值在同一对评分器内比较，最后一列按事件长度加权。事件升降数不决定宏 AP。</p>"
    s += tab(
        v,
        "panel domain comparison events up down normal_side event_side delta_rank delta_rank_by_length",
        "范围 数据 比较 事件 升 降 正常侧 事件侧 Δ秩 长度加权",
        "normal_side event_side delta_rank delta_rank_by_length",
        5,
    )
    s += links(
        "event_summary.csv",
        "events.csv",
        "events_seed.csv",
        "rank_parts.csv",
        "cases.csv",
    )
    risk = panel(f("common_risk"), "arm", list(ARMS))
    s += "<details><summary>正常与异常的预测误差 · 共同风险分母</summary><p>clean 要求 192 点均正常，negative 只要求末点正常。SKAB 在 78 段中 37 段可计分、34 段共 33 文件可排名。sk_57、sk_60 缺净正常窗，下表所有组均取相交的 32 文件，正式 AP 仍沿用全部可排名文件。</p>"
    s += (
        tab(
            risk.query("group!='negative'"),
            "panel domain arm group own_mse joint_mse gain_mse direct cosine official",
            "范围 数据 模型 分组 own误差 joint误差 误差下降 绝对项 余弦项 正式分",
            "gain_mse",
            5,
        )
        + "</details>"
    )
    return s + links(
        "risk_counts.csv",
        "risk.csv",
        "common_risk.csv",
        "common_risk_effects.csv",
        "levels.csv",
    )


def timing(f, note):
    def sort(z, order):
        return (
            z[z.comparison.isin(order)]
            .assign(idx=z.comparison.map({x: i for i, x in enumerate(order)}))
            .sort_values(["kind", "idx"])
        )

    a = f("factorial").query("level=='system'")
    b = f("mechanism").query("task=='timing' and direction=='both' and level=='local'")
    bounds = (
        f("background_intervals")
        .query("task=='timing' and direction=='both'")
        .drop(columns="auc")
    )
    v = a.merge(
        b[["kind", "comparison", "auc"]].rename(columns={"auc": "local"}),
        on=["kind", "comparison"],
    ).merge(bounds, on=["kind", "comparison"])
    s = note("timing")
    s += "<p>每条记录有协调 EE、LL 和错位 EL、LE，第一位为发送端，第二位为接收端。先在批次、滞后和噪声层内算 AUC 再等权。三批各层 96 个背景，滞后 4、8、16，创新标准差 0.04、0.4。局部已知接收端，系统不知道异常位置。区间为同背景配对重抽 1,000 次，保留四格和所有种子共同索引。真实源指权重训练来源，此处评价信号均为合成。</p>"
    h = "kind comparison local auc auc_sd lo hi"
    s += tab(
        sort(v, ARMS), h, "权重 条件 局部AUC 系统AUC 种子SD 背景下界 背景上界", digits=5
    )
    s += tab(
        sort(v, PAIRED),
        h + " auc_positive",
        "权重 比较 Δ局部 Δ系统 种子SD 背景下界 背景上界 正向次数",
        "local auc lo hi",
        5,
    )
    s += links(
        "mechanism.csv",
        "mechanism_seed.csv",
        "background_intervals.csv",
        "controls.csv",
        "controlled_banks.csv",
    )
    s += "<h3>同一开放协议下的双向检验</h3>" + note("direction")
    s += "<p>g 比较 EL 对 EE、LE 对 LL，固定发送端。h 比较 EL 对 LL、LE 对 EE，固定接收端。下列 g、h 均为方向 AUC。</p>"
    j = list(ARMS)
    s += tab(
        sort(a, j),
        "kind comparison auc gEL gLE hEL hLE",
        "权重 条件 合并 gEL gLE hEL hLE",
        digits=5,
    )
    s += "<p>逐背景配平分差 D=(EL+LE−EE−LL)/2。接收主效应 Bᵣ=(EL+LL−EE−LE)/2，发送主效应 Aₛ=(LE+LL−EE−EL)/2。同一背景 g 双正要求 D &gt; |Bᵣ|，h 双正要求 D &gt; |Aₛ|。均值和双正率回答不同问题。</p>"
    s += tab(
        sort(a, ARMS),
        "kind comparison D_mean Br_mean As_mean D_positive both_g both_h",
        "权重 条件 D Bᵣ Aₛ D正率 g双正率 h双正率",
        "D_mean Br_mean As_mean",
        5,
    )
    s += links(
        "factorial.csv",
        "factorial_seed.csv",
        "pulse.csv",
        "quartets.csv.gz",
        "components.csv",
        "component_means.csv",
    )
    layers = (
        f("timing_layers")
        .query("level=='system' and comparison in @ARMS")
        .pivot(index=["kind", "lag", "noise"], columns="comparison", values="auc")
        .reset_index()
    )
    s += (
        "<details><summary>全部滞后和噪声层的系统 AUC</summary>"
        + tab(
            layers,
            "kind lag noise O-N O-G O-DN",
            "权重 滞后 噪声 O-N O-G O-DN",
            digits=5,
        )
        + links("timing_layers.csv", "timing_layers_seed.csv")
        + "</details>"
    )
    s += "<h3>正常响应与原先缺失的驱动信息</h3>" + note("response")
    r = f("responses").query("position=='endpoint' and comparison in @ARMS")
    w = r.pivot(index=["kind", "comparison"], columns="prior", values=["slope", "rmse"])
    w.columns = ["_".join(x) for x in w.columns]
    s += "<p>按原遮挡时对应的驱动末点分层。原末点可见率约 0.53145，全窗可对齐位置平均可见率约 0.50269。按原支持固定分组后，再对开放信息的预测计算斜率及误差。真值响应系数 0.8 只用于解释。</p>"
    s += tab(
        sort(w.reset_index(), ARMS),
        "kind comparison slope_hidden rmse_hidden slope_visible rmse_visible slope_all rmse_all",
        "权重 条件 缺失斜率 缺失RMSE 可见斜率 可见RMSE 全部斜率 全部RMSE",
        digits=5,
    )
    s += links("response.csv", "responses.csv", "responses_seed.csv")
    m = f("mechanism").query("task!='timing' and comparison in @ARMS")
    w = m[m.level.eq("system")].pivot(
        index=["kind", "comparison"], columns=["task", "direction"], values="auc"
    )
    w.columns = ["_".join(x) for x in w.columns]
    s += (
        "<h3>弱变化、持续正控和合法平台</h3>"
        + note("weak")
        + "<p>系统 AUC。弱变化为 ±0.35σ 持续 8 点，强正控为 ±1σ 持续 32 点。合法列把共同传播当作相对干净背景的正类，偏高表示模型容易响应合法变化。违规列以合法传播为负类。</p>"
    )
    s += tab(
        sort(w.reset_index(), ARMS),
        "kind comparison weak_both weak_positive weak_negative strong_both platform_legal platform_violation",
        "权重 条件 弱变化 弱正 弱负 强正控 合法 违规",
        digits=5,
    )
    return s + links("mechanism.csv", "mechanism_seed.csv", "background_intervals.csv")


def disturbance(f, note):
    z = f("held_mean").sort_values(["source", "group", "arm"])
    s = "<h3>同一批留出窗上的上下文干扰</h3>" + note("held")
    s += "<p>每源同一批 256 对，逐两对轮换遮挡。edited 是编辑通道，peer 是自身轨迹未动、同伴被编辑的接收端。原窗和受扰窗均以原始正常末片为目标。位移为预测变化的均方根，幅值为受扰预测的均方根。损失份额按实际位置数加权。</p>"
    s += tab(
        z,
        "source group arm clean noisy excess rms_shift rms_output positions share",
        "源 接收端 模型 原窗MSE 受扰MSE 增量 位移 幅值 位置占比 损失占比",
        "excess",
        6,
    )
    return s + links("held_mean.csv", "held_seed.csv", "held_effects.csv", "held.csv")


def audits(f):
    a = f("training").sort_values(["kind", "seed", "arm"])
    ck = f("checks")
    s = """<p>前八步定标不写回优化器。按源内 MSE 等权平均，不对去噪误差使用排序标尺。四个编辑窗用于每源每步的辅助前向，原窗只作目标。每条真实训练增加 16,000 个辅助输入，合成增加 8,000 个，均为 O-G 的一半。裁剪率按全部步统计，梯度比取记录步的中位数。</p>"""
    s += tab(
        a,
        "kind seed arm weight median_sample_ratio clip_rate normal_seconds seconds calibration_s",
        "源 种子 条件 λ 辅/正常 裁剪率 N秒 DN秒 定标秒",
    )

    s += f"""<p>末片预测最大差 {ck.pred.max():.3g}，损失最大差 {ck.loss_error.max():.3g}，全参数梯度最大相对差 {ck.relative.max():.3g}。隐藏真值干预最大变化 {ck.hidden.max():.3g}，正式分数最大差 {ck.score_error.max():.3g}，独立 CPU 回放差 {a.cpu_check.max():.3g}。四个父状态的过去项、编码器、键值及重构头均收到去噪梯度。</p>"""
    s += links(
        "training.csv",
        "checks.csv",
        "curves.csv",
        "probes.csv",
        "isolation.csv",
        "plan.json",
    )
    c = f("cost")
    agg = c.groupby("arm", as_index=False).agg(
        windows=("windows", "sum"),
        seconds=("seconds", "sum"),
        peak=("peak", "max"),
        max_error=("max_error", "max"),
    )
    t = agg.assign(speed=agg.windows / agg.seconds, mib=agg.peak / (1024**2))
    sec = t.loc[t.arm.isin(ARMS[2:]), "seconds"].sum()
    s += "<h3>实际计分代价</h3>"
    s += tab(
        t,
        "arm windows seconds speed mib max_error",
        "条件 窗数 分片秒 窗/秒 峰值MiB 最大核对差",
        digits=5,
    )
    s += f"""<p>四张 A40 并行。O-DN 新增训练计 {a.seconds.sum() / 3600:.3f} 卡时，定标另计 {a.calibration_s.sum():.1f} 秒，实际公共与 QUERY 并集计分 {sec / 3600:.3f} 卡时。均为进程求和，未计受控诊断、准备和 CPU 后处理。O-N 与 O-G 复用存档。并发和批处理影响吞吐，不能把总卡时当作墙钟。</p>"""
    s += links(
        "cost.csv",
        "scores.csv",
        "cpu_seconds.csv",
        "REPRODUCTION.md",
        "METHOD.md",
        "PROTOCOL.md",
        "README.md",
    )
    return s


def render(root):
    def f(k):
        return read(root, k)

    copy = (root / "ANALYSIS.md").read_text(encoding="utf-8")

    def note(key):
        _, sep, t = copy.partition("<!-- " + key + " -->")
        assert sep, key
        v = t.split("<!--")[0].strip()
        return "".join("<p>" + escape(a) + "</p>" for a in v.split("\n\n"))

    s = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>受扰同伴与正常响应恢复</title><style>{STYLE}
a,summary,p{{overflow-wrap:anywhere}}details{{margin:.8rem 0}}td:nth-child(3){{font-weight:550}}th{{font-weight:600}}
</style><main><header><div class="eyebrow">TIME · 开放同伴 · 正常目标去噪　/　2026.12.16</div>
<h1>恢复正常响应，能否同时保住故障排序和动态判别？</h1>
{note("lead")}
<nav><a href="#real">检测排序</a><a href="#timing">动态响应</a><a href="#paths">路径与事件</a><a href="#decision">模型选择</a><a href="#proof">配置与复现</a></nav></header>
<section><h2>在相同的开放信息下改变学习目标</h2>
<div class="x"><table><thead><tr><th>条件</th><th>同一正常目标以外的监督</th><th>来源</th></tr></thead><tbody>
<tr><td>O-N</td><td>无</td><td>复用</td></tr><tr><td>O-G</td><td>原窗和等能量高斯编辑窗的系统分排序</td><td>复用</td></tr>
<tr><td>O-DN</td><td>输入相同的编辑窗，以原窗的正常末片为目标</td><td>本轮四个端点</td></tr>
</tbody></table></div>
<p>自身严格过去项和 MMA 通道内编码共同构成自身路径。接收端前 160 点的可见支持用于滞后关系统计。非自身候选在原时间轴对齐，采用零阶读取和幅度控制，再送入共同重构头。部署始终在 192 点窗末发布末点绝对误差加末片余弦偏离，经通道和五组遮挡平均。</p><p class="note">L = L<sub>N</sub> + λ mean [(f<sub>O,h</sub>(X + E) − X)²]。每个接收端取末片隐藏的一侧，覆盖全部通道和末 16 点。过去预测、编码、关系统计和同伴缓存只见受扰输入。干净响应在预测完成后才进入辅助 MSE。部署无辅助目标。</p>
<p>三次真实源训练使用 TEP 和 HAI，另有一次独立合成训练。公开域均有开发暴露，保留原输入缩放权限。PSM 和 SMD 的冻结 QUERY 与公开区间重叠，未引入目标更新。三个条件按每个域相同的规则评价。</p>
{links("PROTOCOL.md", "METHOD.md", "REPRODUCTION.md")}
</section><section id="real"><h2>01　一般检测是否受益</h2>{real(f, note)}</section>
<section id="timing"><h2>02　动态错位与微弱变化</h2>{timing(f, note)}</section>
<section id="paths"><h2>03　读取、设备与事件</h2>{diagnostic(f, note)}{disturbance(f, note)}</section>
<section id="decision"><h2>04　模型选择与证据范围</h2>{note("decision")}
<p>沿用已有精读认识。CLOSURE 提醒检验接收真值隔离与同伴条件，CARMA 提醒区分输入与对应关系监督。PLDA、NegCo 提醒区分困难正常、排序和阈值。RiAD 的代理覆盖问题由真实故障和合法传播分别检查。MMA 提供通道内骨干，TimeRadar、CATCH、LEFT 的表示和方法对照仍需各自的实验。</p></section>
<section id="proof"><h2>05　接线、定标和成本</h2>{audits(f)}</section></main></html>"""
    (root / "report.html").write_bytes(s.encode("utf-8"))


if __name__ == "__main__":
    render(Path(sys.argv[1]))
