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
        "background_identity.csv",
    )
    s += "<h3>在两种同伴信息条件下比较双向错位</h3>" + note("direction")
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
            "kind lag noise G-M0 G-O0 DN-All DN-Read",
            "权重 滞后 噪声 G-M0 G-O0 DN-All DN-Read",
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
    local = m[m.level.eq("local")].pivot(
        index="comparison", columns=["task", "direction"], values="auc"
    )
    local.columns = ["_".join(x) for x in local.columns]
    s += (
        "<details><summary>已知接收端局部 AUC</summary>"
        + tab(
            local.loc[list(ARMS)].reset_index(),
            "comparison weak_both strong_both platform_legal platform_violation",
            "条件 弱变化 强正控 合法 违规",
            digits=5,
        )
        + "</details>"
    )
    return s + links("mechanism.csv", "mechanism_seed.csv", "background_intervals.csv")


def chart(data):
    """Paired AP deltas, with one shared scale and explicit ordering."""
    m = data.query("panel=='public'").set_index(["domain", "comparison"])
    limit = max(0.001, m.AP.abs().max() * 1.20)
    s = [
        '<div class="x"><svg role="img" aria-label="按作用分解的公开 AP 变化" viewBox="0 0 990 315" width="975"><g font-size="15" fill="#18394a">'
    ]
    for j, domain in enumerate(ORDER):
        x = 291 + 191 * j
        s.append(
            f'<text x="{x}" y="27" font-weight="bold" text-anchor="middle">{domain.replace("SWAT", "SWaT")}</text><path d="M{x},40v245" stroke="#839cac"/>'
        )
        for i, pair in enumerate(PAIRED):
            a = m.loc[(domain, pair), "AP"]
            y = 66 + i * 48
            if j == 0:
                s.append(f'<text x="4" y="{y + 6}">{LABEL[pair]}</text>')
            w = abs(a) / limit * 83
            color = "#097364" if a > 0 else "#bc502a"
            start = x if a >= 0 else x - w
            dx, anchor = (-6, "end") if a > 0 else (6, "start")
            s.append(
                f'<rect x="{start}" y="{y - 8}" width="{w}" height="16" fill="{color}"/><text x="{x + dx}" y="{y + 5}" text-anchor="{anchor}">{a * 100:+.3f}</text>'
            )
    return (
        "".join(s)
        + '</g></svg></div><p class="extra">单位为 AP 百分点，四域使用同一横轴尺度。右侧绿色表示提高，左侧橙色表示回落。</p>'
    )


def real(f, note):
    a = panel(f("main"), "arm", ARMS)
    b = panel(f("paired"))
    s = chart(b) + note("real")
    s += "<p>四条件均从同一组真实源父模型出发。表中先在同一种子内按设备或文件等权，再对三个种子取平均，SD 是训练种子样本标准差。SKAB 同文件先平均合格片段。QUERY 仅冻结评价，同公共区间重叠。</p>"
    for name in ["public", "query"]:
        s += "<h3>公开区间</h3>" if name == "public" else "<h3>隔离 QUERY</h3>"
        s += tab(
            a[a.panel == name],
            "domain arm AP AP_std ROC_AUC VUS_PR VUS_ROC tpr5",
            "域 条件 AP SD ROC-AUC VUS-PR VUS-ROC TPR₅",
            digits=5,
        )
    s += links(
        "main.csv",
        "by_seed.csv",
        "metrics.csv",
        "by_file.csv",
        "normal.csv",
        "references.csv",
        "history.csv",
    )
    s += "<h3>开放、续训与参数权限的配对差</h3><p>差值为左侧条件减右侧条件。三次使用相同数据，观察训练波动。区间沿用原协议，对完整事件、1,536 点正常块共同重加权 2,000 次，报告 2.5% 和 97.5% 分位。SKAB 的可排名片段均缺独立块，保留原值，不给区间。</p>"
    ci = (
        f("ap_intervals")
        .query("seed=='mean'")
        .rename(columns={"statistic": "comparison"})
    )
    x = b.merge(
        ci[["panel", "domain", "comparison", "lo", "hi"]],
        on=["domain", "panel", "comparison"],
        validate="one_to_one",
    )
    s += tab(
        x,
        "domain panel comparison AP AP_2025 AP_2026 AP_2027 lo hi",
        "域 面板 对比 ΔAP 2025 2026 2027 下界 上界",
        "AP AP_2025 AP_2026 AP_2027 lo hi",
        5,
    )
    s += links("paired.csv", "effects.csv", "blocks.csv", "ap_intervals.csv")
    s += "<h3>工作点和跨域阈值</h3>" + note("cut")
    s += "<p>TPR₅ 来自经验 ROC 上 FPR 为 5% 的位置。实际 FPR 和 TPR 使用每个模型同一源正常面板 510 个分数的第 486 个顺序统计量，分数严格超过阈值时报异常。</p>"
    s += tab(a, "domain panel arm tpr5 fpr tpr", "域 面板 条件 TPR₅ 实际FPR 实际TPR")
    return s


def diagnostic(f, note):
    s = note("read")
    s += "<p>同一模型下分别取自身预测和联合预测，在每个通道先对五组末点预测求均值，再计算平均绝对误差。读取增量为 joint AP 减 own AP。正式部署先在每个视图合并末点绝对偏差与余弦项，另有归约次序差异。该旁路没有单独训练。</p>"
    a = panel(f("main"), "arm", ARMS)
    s += tab(
        a,
        "domain panel arm own_AP joint_AP read_AP AP",
        "域 面板 条件 own joint 读取增量 正式AP",
        "read_AP",
        5,
    )
    s += links(
        "by_file.csv", "levels.csv", "risk.csv", "risk_effects.csv", "risk_by_file.csv"
    )
    s += "<h3>设备与文件覆盖</h3>" + note("units")
    s += tab(
        panel(f("device_summary").query("metric=='AP'")),
        "domain panel comparison mean median wins ties losses top3 all_up all_down",
        "域 面板 比较 均值 中位 胜 平 负 前三份额 三次升 三次降",
        "mean median",
        5,
    )
    s += "<p>每台设备先求三次平均差。前三份额的分母为全部正增量之和。设备的胜负与训练种子方向分别统计。</p>"
    s += links(
        "devices.csv",
        "skab_files.csv",
        "device_seed.csv",
        "own_by_device.csv",
        "device_summary.csv",
        "device_spread_seed.csv",
        "segments.csv",
    )
    s += "<h3>完整事件的正常百分秩变化</h3>" + note("events")
    s += tab(
        panel(f("event_summary").query("duration=='all'")),
        "domain panel comparison events up down delta_rank delta_rank_by_length read_harm_new",
        "域 面板 比较 事件 升 降 等权Δ秩 按时长Δ秩 左侧模型读取降秩数",
        "delta_rank delta_rank_by_length",
        5,
    )
    return s + links(
        "event_summary.csv",
        "events.csv",
        "events_seed.csv",
        "rank_parts.csv",
        "cases.csv",
    )


def audits(f, note):
    t = f("training")
    a = f("checks").merge(f("lambdas"), on="seed")
    s = "<h3>三次共同定权</h3><p>每个父状态在完整活动参数上测量前八步梯度，取正常项与去噪项范数比的中位数。两臂重新加载父模型，使用空 AdamW。表中相对误差比较同批两臂共有读取参数的裁剪前梯度，显示单位为百万分之一。</p>"
    for k in ["N_relative", "DN_relative"]:
        a[k] *= 1e6
    s += tab(
        a,
        "seed weight N_relative DN_relative seconds",
        "种子 λ N相对误差 DN相对误差 标定秒",
        digits=6,
    )
    s += links(
        "parents.csv", "lambdas.csv", "probes.csv", "parameters.csv", "checks.csv"
    )
    s += tab(
        t,
        "seed arm active seconds clip_rate mean_clip median p95",
        "种子 条件 更新参数 训练秒 裁剪率 平均系数 梯度中位 P95",
    )
    s += "<h3>定向更新付出的拟合代价</h3>"
    s += "<p>下表在两臂相同的训练批次上比较后半程十个记录点的平均去噪 MSE。编辑列为接收变量自身被编辑，其他列为接收变量不变、同伴受扰。这些是训练记录，不能代替独立验证。DN-Read 的被编辑通道误差高于 DN-All，尤其是 TEP。</p>"
    s += tab(
        f("dn_trace"),
        "seed arm TEP_edited TEP_peer HAI_edited HAI_peer",
        "种子 条件 TEP编辑 TEP其他 HAI编辑 HAI其他",
    )
    s += links("dn_trace.csv")
    s += "<h3>自身函数与正式检测函数</h3>" + note("guard")
    z = f("preservation").query("arm=='DN-Read'")
    z = z.assign(view=z[["h0", "h1", "h2", "h3", "h4"]].max(axis=1))
    s += tab(
        z.groupby(["seed", "step"], as_index=False)[
            ["view", "mean_patch", "own", "own_score", "joint_score"]
        ].max(),
        "seed step view mean_patch own own_score joint_score",
        "种子 步 单组预测 归约预测 自身残差 自身分 正式分",
        digits=7,
    )
    s += links(
        "training.csv", "curves.csv", "preservation.csv", "reload.csv", "isolation.csv"
    )
    s += "<h3>计算代价</h3>" + note("cost")
    v = f("cost")
    s += tab(
        v.assign(memory=v.peak / 1024**3),
        "arm seed windows seconds speed memory",
        "条件 种子 窗数 分片秒 窗/秒 峰值GiB",
        digits=2,
    )
    return s + links(
        "cost.csv", "cpu_seconds.csv", "scores.csv", "REPRODUCTION.md", "README.md"
    )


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
<title>保持自身预测，训练跨变量读取</title>
<style>{STYLE}
p,a,summary{{overflow-wrap:anywhere}}details{{margin:.7rem 0}}td:nth-child(3){{font-weight:550}}
</style><main><header><div class="eyebrow">TIME　/　源侧条件去噪　·　三次匹配重复</div>
<h1>保住自身预测，能否改善联合检测？</h1>
{note("lead")}
<nav><a href="#real">公开与 QUERY</a><a href="#paths">读取与事件</a><a href="#timing">配平时滞</a><a href="#decision">研发选择</a><a href="#proof">核验与成本</a></nav></header>
<section><h2>把信息变化与更新范围分开</h2>
<div class="x"><table><thead><tr><th>条件</th><th>同伴信息</th><th>从同一 Time-Generic 出发</th><th>识别的问题</th></tr></thead><tbody>
<tr><td>G-M0</td><td>原遮挡</td><td>复用原正式银行</td><td>当前一般检测器</td></tr>
<tr><td>G-O0</td><td>开放</td><td>不更新</td><td>同权开放的影响</td></tr>
<tr><td>DN-All</td><td>开放</td><td>全网活动参数</td><td>全网续训的影响</td></tr>
<tr><td>DN-Read</td><td>开放</td><td>仅更新 8,345 个读取参数</td><td>固定自身后的联合表现</td></tr>
</tbody></table></div>
<p>接收端保留原互补遮挡，开放时可见其他变量在窗末已经到达的观测。自身严格过去预测 p 与单变量编码 e 给出 own = p + head(e)。读取使用前 160 点的合法统计和原时间轴候选，joint = p + head(restore(e,r))。末点绝对偏差与末片余弦偏离之和经通道及五组遮挡平均，始终用 joint 发布。</p>
<p class="note">两条训练轨迹都最小化 N + λ DN。TEP、HAI 各占一半。DN 用原扰动窗预测所有接收通道的正常末 16 点。固定 encoder、head 和严格过去项时仍保留损失到读取的导数。训练 2,000 步，取终点。前一轮 O-DN 的初态为 Time-Base-S，只在历史表中定位。</p>
{links("METHOD.md", "REPRODUCTION.md", "README.md")}</section>
<section id="real"><h2>01　实际检测的收益与代价</h2>{real(f, note)}</section>
<section id="paths"><h2>02　自身、读取与异常事件</h2>{diagnostic(f, note)}</section>
<section id="timing"><h2>03　动态辨别是否保留</h2>{timing(f, note)}</section>
<section id="decision"><h2>04　方法选择</h2>{note("decision")}<p>各公开域此前已用于开发。三个种子衡量训练重复，不能再把相同故障当作三套独立验证集。受控实验检验合成响应，未识别真实设备的物理滞后。本轮没有改变时频表示或执行混合目标更新。</p></section>
<section id="proof"><h2>05　可核验的更新边界与代价</h2>{audits(f, note)}</section></main></html>"""
    (root / "report.html").write_bytes(s.encode())


if __name__ == "__main__":
    render(Path(sys.argv[1]))
