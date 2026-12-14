"""Offline HTML report. Full tables remain available without JS or a network."""

import html
import sys
from pathlib import Path

import pandas as pd

H = "B1_H3_tail"
COLS = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5", "fpr", "tpr"]
ORDER = ["PSM", "SWAT", "SMD", "SKAB"]
CAND = [
    "C",
    "abs",
    "B1",
    "B1_a2",
    "B1_H2_raw",
    "B1_H3_raw",
    "B1_H2_tail",
    H,
    "OLS_a2",
    "OLS_H3_tail",
    "Time_H3_tail",
    "ensemble",
]
STYLE = """
:root{--ink:#122c3f;--accent:#00695d;--blue:#39527b;--line:#dfe6eb}
body{margin:0;background:#f6f8fa;color:var(--ink);font:16px/1.73 'Segoe UI','Microsoft YaHei',sans-serif}
main,header,nav{max-width:1130px;margin:auto;padding:20px 4%}
header{padding-top:52px}h1{letter-spacing:-.04em;font-size:clamp(27px,4vw,44px);margin:8px 0}
h2{margin:38px 0 12px;border-top:2px solid var(--ink);padding-top:22px;line-height:1.35}
h3{margin:23px 0 8px;color:var(--accent)}p{max-width:93ch}
.kicker{font-size:13px;color:var(--accent);letter-spacing:.14em;font-weight:700}
nav{position:sticky;top:0;background:#102d3f;z-index:3;padding-block:11px}
a,summary{color:var(--accent);text-underline-offset:4px}nav a{color:white;display:inline-block;margin:0 18px 0 0;font-size:14px}
section{scroll-margin-top:100px}
.note,figcaption{font-size:14px;color:#486274}.box,figure,details{background:white;padding:18px;border:1px solid var(--line);margin:12px 0;border-radius:9px}
.sc{overflow-x:auto;margin:12px 0}table{border-collapse:collapse;background:white;width:100%;font-variant-numeric:tabular-nums;font-size:13px;white-space:nowrap}
th,td{text-align:right!important;padding:6px 10px;border-bottom:1px solid var(--line)}th{color:white;background:#1f4259}
td:first-child,th:first-child{text-align:left!important}tr:hover td{background:#e1f2f1}
tr.focus{background:#d9f4ef;font-weight:600}summary{cursor:pointer;font-weight:600}details[open] summary{margin-bottom:10px}
svg{max-width:100%;height:auto}figure{overflow:auto}svg text{font:13px 'Segoe UI','Microsoft YaHei',sans-serif;fill:var(--ink)}
small{color:#536d7b}.links a{margin-right:18px;display:inline-block}.grid{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(310px,1fr))}
code{color:#04665f;white-space:normal}.lead{font-size:19px;max-width:820px}
@media print{nav{display:none}body{background:white}table{font-size:9px}th,td{padding:3px}.sc{overflow:visible}figure,tr{break-inside:avoid}}
"""


def table(df):
    s = df.rename(
        columns={
            "method": "方法",
            "domain": "数据域",
            "stage": "阶段",
            "n": "分母",
            "tpr5": "TPR@5%",
            "ROC_AUC": "ROC-AUC",
            "VUS_PR": "VUS-PR",
            "VUS_ROC": "VUS-ROC",
            "tpr": "TPR",
            "fpr": "FPR",
            "sd": "样本 SD",
            "auc": "AUC",
            "ap": "AP",
            "event_rank": "事件秩",
        }
    ).to_html(index=False, border=0, na_rep="—", float_format=lambda a: f"{a:.5f}")
    return (
        '<div class="sc">'
        + s.replace("SWAT", "SWaT").replace(
            "<tr>\n      <td>" + H + "</td>",
            '<tr class="focus">\n      <td>' + H + "</td>",
        )
        + "</div>"
    )


def more(title, content):
    return "<details><summary>" + title + "</summary>" + content + "</details>"


def curve(q):
    pairs = [
        ("C", "#183650"),
        ("B1_a2", "#bf5426"),
        ("B1_H2_raw", "#5b6494"),
        (H, "#058476"),
        ("OLS_a2", "#a1853a"),
    ]
    d = (
        q[(q.bank == "timing2") & (q.edit == "balanced")]
        .groupby(["method", "sigma", "lag"])
        .auc.mean()
    )
    parts = [
        '<figure><svg viewBox="0 0 950 315" width="950" role="img" aria-label="三种滞后、两种噪声下的配平系统 AUC">'
    ]
    for i, (name, color) in enumerate(pairs):
        parts.append(
            f'<circle cx="{30 + i * 180}" cy="20" r="5" fill="{color}"/><text x="{42 + i * 180}" y="25">{name}</text>'
        )
    for idx, sigma in enumerate([0.04, 0.4]):
        left = idx * 460 + 65
        parts.append(f'<text x="{left}" y="56">创新标准差 {sigma}</text>')
        for v in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            y = 265 - (v - 0.4) * 320
            parts.append(
                f'<path d="M{left} {y}h370" stroke="#bbcad4"/><text x="{left - 10}" y="{y + 5}" text-anchor="end">{v:.1f}</text>'
            )
        for j, lag in enumerate([4, 8, 16]):
            parts.append(
                f'<text x="{left + 20 + j * 165}" y="293" text-anchor="middle">lag {lag}</text>'
            )
        for name, color in pairs:
            pts = []
            for j, lag in enumerate([4, 8, 16]):
                v = d.loc[(name, sigma, lag)]
                x = left + 20 + j * 165
                y = 265 - (v - 0.4) * 320
                pts.append(f"{x},{y}")
                parts.append(
                    f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"><title>{name} · {lag} · {v:.5f}</title></circle>'
                )
            parts.append(
                f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2"/>'
            )
    return (
        "".join(parts)
        + "</svg><figcaption>新配平记录的未知通道系统 AUC。每个点先在单一滞后和噪声下计算，再对三个匹配训练种子求均值。简单回归没有训练随机性。</figcaption></figure>"
    )


def scatter(df):
    out = [
        '<figure><svg viewBox="0 0 960 345" width="960" role="img" aria-label="事件相对正常点的分支排序散点">'
    ]
    for i, domain in enumerate(ORDER[:3]):
        d = df[df.domain == domain]
        x0 = 42 + 320 * i
        out.append(
            f'<text x="{x0}" y="23">{domain.replace("SWAT", "SWaT")} · {len(d)} 个事件</text><rect x="{x0}" y="41" width="250" height="250" stroke="#bdced9" fill="#f7fafb"/>'
        )
        out.append(
            f'<path d="M{x0} 291l250 -250" stroke="#8294a3" stroke-dasharray="3 3"/>'
        )
        for val in [0, 0.5, 1]:
            out.append(
                f'<text x="{x0 + 250 * val}" y="314" text-anchor="middle">{val}</text><text x="{x0 - 9}" y="{296 - 250 * val}" text-anchor="end">{val}</text>'
            )
        for r in d.itertuples():
            color = "#006e63" if r.relation_gain > 0 else "#c66436"
            out.append(
                f'<circle cx="{x0 + 250 * r.C:.2f}" cy="{291 - 250 * r.B1_a2:.2f}" r="3.4" fill="{color}" opacity=".67"><title>{r.task} [{r.start}, {r.end}) · C {r.C:.4f} · B1+A2 {r.B1_a2:.4f}</title></circle>'
            )
    return (
        "".join(out)
        + "</svg><figcaption>横轴为 C，纵轴为 B1+A2。每点是一个连续正段的事件内平均正常百分秩。绿色点表示关系分支排名较高，橙色点表示原 C 占优。悬停查看事件范围。</figcaption></figure>"
    )


def bars(s):
    p = s.pivot(index="file", columns="contrast", values="AP")
    keys = [H + " - C", H + " U-S", "C U-S"]
    out = [
        '<figure><svg viewBox="0 0 950 670" width="950" role="img" aria-label="SMD 逐设备配对 AP">'
    ]
    for i, key in enumerate(keys):
        left = 245 + i * 270
        out.append(f'<text x="{left}" y="20" text-anchor="middle">{key}</text>')
        mx = max(abs(p[key]).max(), 1e-6)
        out.append(
            f'<path d="M{left} 44v590" stroke="#9ab0bc"/><text x="{left}" y="657" text-anchor="middle">±{mx:.5f}</text>'
        )
        for j, (machine, row) in enumerate(p.sort_index().iterrows()):
            y = j * 21 + 45
            if not i:
                out.append(f'<text x="4" y="{y + 11}">{machine}</text>')
            v = row[key]
            w = abs(v) * 112 / mx
            color = "#137c71" if v > 0 else "#ba5032"
            out.append(
                f'<rect x="{left if v > 0 else left - w}" y="{y}" width="{w}" height="13" fill="{color}"><title>{machine} · {v:+.6f}</title></rect>'
            )
    return (
        "".join(out)
        + "</svg><figcaption>左列为公共冻结差，后两列为隔离 QUERY 的目标数据效应。三列各按本列绝对最大差定标，柱长只可在同列比较。</figcaption></figure>"
    )


def build(path):
    def get(name):
        return pd.read_csv(path / (name + ".csv"))

    d = get("domains")
    z = d[d.panel == "public"]
    pub = z[z.permission == "source"]
    a = get("effects")
    p = get("paired")
    u = d[(d.panel == "query") & (d.permission == "source")]
    syn = get("gaussian")
    real = get("background")
    cases = get("cases")
    comp = get("complement")
    rescue = get("rescues")
    notes = (path / "FINDINGS.md").read_text(encoding="utf-8").split("## ")[1:]

    def note(n):
        if len(notes) <= n:
            return ""
        paras = notes[n].strip().splitlines()
        return (
            "<h3>"
            + html.escape(paras[0])
            + "</h3>"
            + "".join("<p>" + html.escape(t) + "</p>" for t in paras[1:] if t.strip())
        )

    def compare(data, value="AP"):
        return table(
            data.pivot(index="method", columns="domain", values=value)
            .reindex(index=CAND, columns=ORDER)
            .dropna(how="all")
            .reset_index()
        )

    def domain_tables(data):
        return "".join(
            more(
                domain.replace("SWAT", "SWaT") + " · 全部读出及固定阈值",
                table(
                    data[data.domain == domain][
                        ["method", "stage", "n", *COLS, "event_rank"]
                    ]
                ),
            )
            for domain in ORDER
            if domain in data.domain.values
        )

    sections = []

    def section(title, content):
        sections.append(
            f'<section id="s{len(sections) + 1}"><h2>{title}</h2>{content}</section>'
        )

    section(
        "01　把关系证据作为原检测器的补充",
        note(0)
        + "<p>真实主结果沿用全部原 C 及 B1/B2 系统分数。融合只需补算可见性与可靠性、缺失的回归和纯时域对照。时间窗口 192 点分作 12 个 patch。五组互补遮挡各取被遮挡位置的预测，末点发布。</p>"
        + """<div class="grid"><div class="box"><b>一般偏离　C</b><p>保留分数阶多滞后读取、幅度恢复、五对遮挡。末点绝对偏离加原生 patch 余弦偏离，按变量平均。对最终分数做严格单调变换。</p></div><div class="box"><b>关系违反　B1 + A2</b><p>可见跨变量斜率和相关证据引导注意力。按正常可靠性融合五视图有符号残差，在各变量末端的六个区间计算双侧偏离，取系统最大值。</p></div></div>
    <div class="box"><b>融合分数　S = L(C) + 0.5 g · E(A2)</b><p>H0 保留原 C 排名。H1 单独读出关系。H2 令 g = 1。H3 用可见前缀的相关、支持量、独立预测误差及可见率估计可靠性，并降低稀疏组或厚尾组的权重。raw 为 A2 对数标尺，tail 为向总体收缩的分组经验上尾。主比较固定为 B1_H3_tail。</p>
    <p>每个正常标尺均先拟合分支，再拟合融合尺度，最后对完整统计量校准名义 5% 阈值。不同权限的标尺分开。OLS 以同视图回归取代关系网络。ensemble 用另一冻结 C 作同类集成。Time 从同一主干训练，阶次固定为零。C26 和 C27 为已归档的两个独立主干重复。</p></div>""",
    )
    section(
        "02　真实事件中，两支是否看到了不同信号",
        note(1)
        + scatter(cases)
        + """<p>将每个事件内的异常端点分别和同一条轴上的全部正常端点比较，平分计半，取事件内均值。相关性在每台设备内计算，随后等权平均。低分组用每条轴内事件秩的下四分位数划分，单段不足以确定相关性。误报重合度是两套正常阈值超出集合的交并比。</p>"""
        + table(
            comp[
                (comp.panel == "public")
                & (comp.permission == "source")
                & comp.right.isin(["B1_a2", "B1", "OLS_a2", H])
            ][["domain", "right", "rho", "rho_n", "gain_right", "gain_left", "jaccard"]]
        )
        + '<p class="note">gain_right 为 C 低分组中另一支减 C，gain_left 为另一支低分组中 C 减该支。SKAB 按连续段计，只有一个事件的段不解释为低分子群。按低秩分层天然存在回归均值效应。</p>'
        + more(
            "短长事件、各分支低秩事件的增量与胜数",
            table(rescue[rescue.domain != "SKAB"]),
        )
        + '<p class="note">长度分界取各轴中位数，短组含等于中位数者。relation_wins 和 delta 对比 B1+A2 与 C，fusion_wins 和 delta_fused 对比 H3 与 C。length_rho 为持续时间与关系分支增量的秩相关。</p>',
    )
    section(
        "03　公共冻结迁移",
        note(2)
        + "<p>下表均为开发种子 2025 的同轴比较，C26、C27 及同类集成对照除外。没有按目标挑选权重或融合系数。展开各域明细可查看四指标、ROC 同误报点和独立阈值结果。</p>"
        + "<h3>仅源正常评分标尺 · AP</h3>"
        + compare(pub)
        + "<h3>主组合减 C · 原始绝对差</h3>"
        + table(
            a[
                (a.panel == "public")
                & (a.permission == "source")
                & (a.contrast == H + " - C")
            ][["domain", *COLS, "median", "wins", "n"]]
        )
        + domain_tables(pub)
        + "<h3>额外目标正常标尺 · AP</h3>"
        + compare(z[z.permission == "target"])
        + domain_tables(z[z.permission == "target"])
        + """<p class="note">PSM 与 SWaT 为原始公共轴。SMD 对 28 台设备等权。SKAB 按分段再按 33 个有效文件平均，37 段可评分、34 段有两类。只复用原协议，已存在开发暴露。Z 输入沿用目标正常统计，源标尺只约束评分拟合权限。TPR@5% 是经验 ROC 插值。FPR、TPR 是使用正常阈值时的测试端点比例。</p>""",
    )
    section(
        "04　混合目标数据与额外源续训",
        note(3)
        + table(
            u[u.method.isin(["C", H, "B2_H3_tail", "B2"])][
                ["domain", "method", "stage", *COLS]
            ]
        )
        + table(
            a[
                (a.panel == "query")
                & (a.stage == "U")
                & a.contrast.isin(
                    [
                        m + " U-" + b
                        for m in ["C", "B2", H, "B2_H3_tail"]
                        for b in ("Z", "S")
                    ]
                )
            ][
                [
                    "domain",
                    "contrast",
                    "n",
                    "AP",
                    "ROC_AUC",
                    "VUS_PR",
                    "VUS_ROC",
                    "median",
                    "wins",
                    "top3",
                ]
            ]
        )
        + bars(
            p[
                (p.domain == "SMD")
                & (p.permission == "source")
                & (
                    ((p.panel == "public") & (p.contrast == H + " - C"))
                    | (
                        (p.panel == "query")
                        & (p.stage == "U")
                        & p.contrast.isin([H + " U-S", "C U-S"])
                    )
                )
            ]
        )
        + "<p>对照固定 B1 的组合只有 C 更新。同步 B2 组合两个分支分别使用各自的 S 或 U，源曝光按每支计算。S 和 U 各 2000 步，目标曝光每步 16 个窗口，两正常源各 8 个。top3 为正增量前三的集中度。旧 F 权限仍归原完整模型。</p>"
        + domain_tables(u)
        + more(
            "额外目标正常标尺的 QUERY 冻结结果",
            domain_tables(d[(d.panel == "query") & (d.permission == "target")]),
        ),
    )
    pivot = syn[
        ((syn.bank == "confirm") & (syn.edit == "both")) | (syn.edit == "balanced")
    ].pivot(index="method", columns="bank", values="auc")
    section(
        "05　微弱变化和配平时滞",
        note(4)
        + table(pivot.reset_index())
        + curve(get("synthetic"))
        + """<p class="note">confirm 为末八点正负 0.35σ。timing0、1、2 为三批相同生成假设的 EE/LL 对 EL/LE。合成 B1 是以随机置换传播过程正常续训的专用网络。真实线使用 TEP 和 HAI 训练的 B1。六种滞后与噪声组合等权，训练重复三次。训练重复的离散程度不包含背景重采样误差。</p>"""
        + more(
            "第三批配平系统检测及方向合并弱变化",
            table(
                syn[
                    ((syn.bank == "confirm") & (syn.edit == "both"))
                    | ((syn.bank == "timing2") & (syn.edit == "balanced"))
                ][["method", "bank", "auc", "sd", "ap", "fpr", "tpr", "net", "tpr5"]]
            ),
        ),
    )
    section(
        "06　真实正常轨迹上的受控编辑",
        note(5)
        + "<h3>配平时滞 · 系统 AUC</h3>"
        + table(
            real[real.contrast == "timing"]
            .pivot(index="method", columns="domain", values="auc")
            .reset_index()
        )
        + "".join(
            more(
                domain.replace("SWAT", "SWaT") + " · 五类编辑 AUC",
                table(
                    real[real.domain == domain]
                    .pivot(index="method", columns="contrast", values="auc")
                    .reset_index()
                ),
            )
            for domain in ["TEP", "HAI", "PSM", "SWAT", "SMD"]
        )
        + """<p>每个任务用正常拟合记录两半确定一条可重复关系。在留出窗口上，timing 对比两种同步传播与两种相对错位。weak 为双侧残差偏移，gain_reversal 对比符号反转与同幅共同变化。common 和 multi 衡量相对原轨迹的编辑可分性，不作为误报率或故障标签。相关不等于真实工艺方向。</p>""",
    )
    section(
        "07　计算代价与复现",
        note(6)
        + "<p>校准参考的两组足迹互斥。原生评分及第四轮读出共 900 个历史对照的四项指标已按相同范围复算。完整协议、逐事件表、网络和数值核对明细可从页尾下载。</p>"
        + table(get("speed"))
        + """<p>同一 A40 上有其他并行计算，FP32、32 窗一批、每配置预热 3 次后计 15 次。测量已加载模型和标准化输入，含传回 CPU 并做融合。额外显存为已驻留之后新增的峰值。B1、OLS、C26 分别表示 C 加关系网络、回归和同类网络，不表示单支成本。</p>"""
        + '<div class="links">'
        + "".join(
            f'<a href="{p.name}">{p.name}</a>'
            for p in sorted(path.iterdir())
            if p.is_file() and p.suffix in (".csv", ".gz", ".md", ".json")
        )
        + "</div>",
    )
    h = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>时频与关系证据 · 互补检测研究</title><style>'
        + STYLE
        + '</style><header><div class="kicker">HYBRID　/　多变量异常检测　·　第五轮</div><h1>关系证据能补上哪些异常？</h1><div class="lead">从同一条正常轨迹上的相对错位，到工业记录中的真实异常，检验两类分数在合并后留下了什么。</div></header><nav>'
        + "".join(
            f'<a href="#s{i + 1}">{title}</a>'
            for i, title in enumerate(
                ["方法", "事件", "冻结迁移", "混合学习", "合成关系", "真实背景", "复现"]
            )
        )
        + "</nav><main>"
        + "".join(sections)
        + "</main></html>"
    )
    (path / "report.html").write_text(h, encoding="utf-8")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
