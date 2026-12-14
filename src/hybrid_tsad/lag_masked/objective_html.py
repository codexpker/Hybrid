"""Render the fixed study from unrounded summary CSV and the accompanying research interpretation."""

from html import escape
import pandas as pd
import numpy as np
from .objective_tables import DOC, MET, SEEDS

DARK = "#122f43"
TEAL = "#007664"
RED = "#b1452d"
GOLD = "#d4a73a"
STYLE = """
:root{--ink:#122f43;--teal:#007664;--neg:#b1452d;--bg:#f4f6f4}*{box-sizing:border-box}
body{background:var(--bg);font-family:system-ui,'Microsoft YaHei',sans-serif;font-size:16px;line-height:1.76;margin:0;color:var(--ink)}
main,header>div,nav>div{max-width:1140px;margin:auto;padding:0 28px}
header{background:#102c40;color:#fff;padding:46px 0 38px}
h1{font-size:clamp(26px,3.5vw,40px);line-height:1.3;margin:.32em 0}
h2{font-size:25px;line-height:1.42;margin-top:0}h3{font-size:18px;margin-top:1.6em}
p{max-width:62em}header p{color:#deede9;font-size:18px;margin-bottom:0}
small{letter-spacing:.08em;font-size:12px;font-weight:700;color:#94d8d2}
nav{background:#fff;border-bottom:1px solid #c8d6d7}nav>div{display:flex;flex-wrap:wrap;gap:0 26px}
a{color:#026b65;text-decoration:none;border-bottom:1px solid #bbd5ce}nav a{padding:10px 0;border:0;font-weight:bold;font-size:14px}a:hover{color:#af411c}
section{background:white;margin:24px 0;padding:30px 34px;border:1px solid #d8e1df;border-radius:8px}
h2 b{color:var(--teal);font-size:.72em;margin-right:15px}
.table{overflow-x:auto;margin:16px 0 10px}
table{width:100%;border-collapse:collapse;font:14px/1.6 system-ui;font-variant-numeric:tabular-nums;border-block:2px solid var(--ink);white-space:nowrap}
th,td{padding:7px 10px;text-align:right;border-bottom:1px solid #dfebe9}
th:first-child,td:first-child{text-align:left}
thead{background:#eaf2f1}thead th{border-bottom:1px solid #88aaa9}
tbody tr:hover{background:#f7f3dd}
.pos{color:var(--teal)}.neg{color:var(--neg)}.note,figcaption{color:#4e6371;font-size:14px}
figure{margin:24px 0}svg{width:100%;height:auto;display:block;min-width:640px}figure div{overflow-x:auto}
.keys{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:24px 0}
.keys>div{background:#fff;padding:18px 24px;border-top:4px solid var(--teal);font-size:14px}
.keys strong{font-size:27px;display:block;letter-spacing:.01em;font-variant-numeric:tabular-nums}
details{margin:1em 0;background:#f6f9f8;padding:10px 16px}summary{cursor:pointer;color:#046b65;font-weight:600}
footer{margin:24px 0;color:#556977;font-size:13px}
@media(max-width:660px){main,header>div,nav>div{padding:0 12px}section{padding:18px 14px}.keys{grid-template-columns:1fr 1fr}.keys>div{padding:12px}.keys strong{font-size:22px}}
@media print{nav{display:none}section{border:0;padding:0}figure,tr,h2{break-inside:avoid}h2,h3{break-after:avoid}body{background:white;font-size:11pt}table{font-size:8.8pt}th,td{padding:3px 4px}details{display:block}header{color:#122f43;background:white;padding:0}header p,small{color:inherit}svg{min-width:0}}
"""


def get(name):
    return pd.read_csv(DOC / (name + ".csv"))


def fmt(x, delta=False):
    return format(x, "+.5f" if delta else ".5f").replace("-", "−")


def table(header, rows):
    return (
        '<div class="table"><table><thead><tr>'
        + "".join(f"<th>{h}</th>" for h in header)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows
        )
        + "</tbody></table></div>"
    )


def delta(x):
    return (
        '<span class="' + ("neg" if x < 0 else "pos") + '">' + fmt(x, True) + "</span>"
    )


def disp(tag):
    return tag if tag == "Z" else tag[:-1] + "-" + tag[-1]


def metric_table(df, keys, sign=False, spread=False):
    cols = ["AP", "ROC-AUC", "VUS-PR", "VUS-ROC", "TPR@5%"]
    rows = []
    for _, r in df.iterrows():
        fields = []
        for k in keys:
            v = r[k]
            if k == "tag":
                v = disp(v)
            if k == "domain" and v == "SWAT":
                v = "SWaT"
            fields.append(v)
        for k in MET:
            val = r[k + "_mean" if spread else k]
            txt = delta(val) if sign else fmt(val)
            fields.append(txt + (f" ± {r[k + '_std']:.5f}" if spread else ""))
        rows.append(fields)
    return table(list(keys.values()) + cols, rows)


def difference_plot(df, title):
    width = 946
    groups = list(df.groupby("pair", sort=False))
    h = 55 + 41 * len(groups)
    peak = max(abs(df.AP)) * 100
    span = max(np.ceil(peak * 2) / 2, 0.5)
    x0 = 526

    def xx(t):
        return x0 + 281 * t / span

    body = [
        f'<svg role="img" aria-label="{escape(title)}" viewBox="0 0 {width} {h}" xmlns="http://www.w3.org/2000/svg" font-family="system-ui,sans-serif" font-size="14" fill="{DARK}">'
    ]
    for z in np.linspace(-span, span, 5):
        body.append(
            f'<path d="M{xx(z)} 28V{h - 10}" stroke="{DARK if z == 0 else "#d6e4e4"}"/><text x="{xx(z)}" y="18" text-anchor="middle">{z:g}</text>'
        )
    body.append(
        '<text x="4" y="18">AP 差值（百分点）</text><text x="934" y="18" text-anchor="end">三次均值</text>'
    )
    for j, (name, t) in enumerate(groups):
        y = 49 + j * 41
        x = t.sort_values("seed").AP.to_numpy() * 100
        body.append(
            f'<text y="{y + 5}" x="4">{name.replace("-", " − ")}</text><line x1="{xx(x.min())}" x2="{xx(x.max())}" y1="{y}" y2="{y}" stroke="#a2b6bf" stroke-width="3"/>'
        )
        for a, val in enumerate(x):
            body.append(
                f'<circle cx="{xx(val)}" cy="{y + 7 * (a - 1)}" r="5.5" fill="{[DARK, GOLD, TEAL][a]}" stroke="white"><title>{SEEDS[a]} · {val:+.4f}</title></circle>'
            )
        body.append(
            f'<text x="934" y="{y + 5}" text-anchor="end" font-weight="bold" fill="{TEAL if x.mean() > 0 else RED}">{x.mean():+.3f}</text>'
        )
    return (
        "<figure><div>"
        + "".join(body)
        + "</svg></div><figcaption>"
        + title
        + "。自上而下为 2025（深蓝）、2026（金）、2027（青绿）。灰线连接极值。</figcaption></figure>"
    )


def smd_plot(t):
    u = t.loc[t.pair == "GenericS-BaseS"].sort_values("avg")
    body = [
        f'<svg role="img" aria-label="SMD 每台机器的 AP 配对差" viewBox="0 0 980 427" font-size="13" fill="{DARK}" xmlns="http://www.w3.org/2000/svg">'
    ]
    lim = max(abs(u[["2025", "2026", "2027"]].to_numpy().flatten()))
    for i, (_, r) in enumerate(u.iterrows()):
        x0 = (i % 2) * 488
        y = 57 + i // 2 * 26
        body.append(f'<text x="{x0 + 6}" y="{y}">{r.file}</text>')
        for j, col in enumerate(["2025", "2026", "2027", "avg"]):
            v = r[col]
            color = TEAL if v > 0 else RED
            x = x0 + 110 + j * 92
            body.append(
                f'<rect x="{x}" y="{y - 17}" width="89" height="23" fill="{color}" fill-opacity="{0.035 + 0.28 * abs(v) / lim:.3f}"/><text x="{x + 44}" y="{y}" text-anchor="middle" fill="{color}" font-weight="{"bold" if j == 3 else "normal"}">{100 * v:+.3f}</text>'
            )
    return (
        "<figure><div>"
        + body[0]
        + "".join(
            f'<text x="{x + 154 + j * 92}" y="26" text-anchor="middle" font-weight="bold">{v}</text>'
            for x in (0, 488)
            for j, v in enumerate(["2025", "2026", "2027", "均值"])
        )
        + "".join(body[1:])
        + "</svg></div><figcaption>Generic-S 减 Base-S 的设备 AP 差值，单位为百分点。绿色为正，橙色为负。每台设备只计一次。</figcaption></figure>"
    )


def render():
    # Written after aggregation. Every numeric table and figure comes from CSV.
    notes = dict(
        line.split("=", 1)
        for line in (DOC / "interpretation.txt").read_text(encoding="utf8").splitlines()
        if line.strip()
    )

    def prose(k):
        return "<p>" + escape(notes[k]) + "</p>"

    def head(i, label):
        return f'<section id="s{i}"><h2><b>0{i}</b>{label}</h2>'

    main = get("main")
    absolute = get("absolute")
    q = (
        main[main.panel == "query"]
        .set_index("tag")
        .loc[["Z", "BaseS", "BaseU", "RelationS", "RelationU", "GenericS", "GenericU"]]
        .reset_index()
    )
    eff = get("query_effects").query("method=='official'")
    summary = get("query_summary").query("method=='official'")
    rows = summary.set_index("pair")
    refs = get("paper_summary")

    def card(name, pair):
        v = rows.loc[pair]
        return f"<div>{name}<strong>{delta(v.AP_mean)}</strong>AP · 样本标准差 {v.AP_std:.5f}</div>"

    hp = [
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>跨变量异常证据与判别训练</title><style>",
        STYLE,
        "</style><body><header><div><small>HYBRID　 /　 多变量异常检测　 ·　 匹配训练重复</small><h1>判别训练能否稳定改善混合适配？</h1>",
        prose("lead"),
        "</div></header>",
    ]
    hp.append(
        "<nav><div>"
        + "".join(
            f'<a href="#s{n}">{label}</a>'
            for n, label in enumerate(
                [
                    "PSM 最终检测",
                    "目标数据增量",
                    "公开检测",
                    "读取归因",
                    "方法选择",
                    "复现",
                ],
                1,
            )
        )
        + "</div></nav><main>"
    )
    hp += [
        '<div class="keys">',
        card("Relation-U − Base-U", "RelationU-BaseU"),
        card("Generic-U − Base-U", "GenericU-BaseU"),
        card("Relation-U − Generic-U", "RelationU-GenericU"),
        "</div>",
    ]
    hp += [
        head(1, "最终 PSM 适配器是否更好？"),
        prose("psm"),
        '<p class="note">隔离 QUERY 上的三次训练均值和样本标准差。Z 是共享源模型，S 只续训源，U 同时使用混合目标。所有评分使用完整五组互补遮挡。</p>',
        metric_table(q, {"tag": "状态"}, spread=True),
        difference_plot(
            eff[
                eff.pair.isin(
                    ["RelationU-BaseU", "GenericU-BaseU", "RelationU-GenericU"]
                )
            ],
            "三组最终适配器的同种子比较",
        ),
        "<details><summary>展开全部 Z、S、U 逐次绝对值</summary>",
        metric_table(
            absolute.query("panel=='query'"), {"seed": "训练种子", "tag": "模型"}
        ),
        "</details></section>",
    ]
    order = [
        "BaseU-BaseS",
        "RelationU-RelationS",
        "GenericU-GenericS",
        "BaseU-Z",
        "RelationU-Z",
        "GenericU-Z",
        "RelationUS-BaseUS",
        "GenericUS-BaseUS",
    ]
    hp += [
        head(2, "源续训和目标数据分别改变了什么？"),
        prose("transfer"),
        difference_plot(
            eff.set_index("pair").loc[order].reset_index(),
            "S 和 U 共享同种子源计划，US 表示相应目标的 U−S",
        ),
        '<p class="note">下面的范围为训练种子极值。TPR@5% 是使用标签得到的 ROC 工作点，不能保证线上误报率。</p>',
    ]
    pivot = eff.pivot(index="pair", columns="seed", values="AP")
    hp.append(
        table(
            ["同种子对比", *SEEDS, "均值", "样本标准差", "范围"],
            [
                [
                    k,
                    *[delta(z) for z in pivot.loc[k]],
                    delta(v.AP_mean),
                    fmt(v.AP_std),
                    f"{v.AP_min:+.5f} … {v.AP_max:+.5f}",
                ]
                for k, v in rows.iterrows()
            ],
        )
    )
    hp += [
        "<details><summary>展开全部配对差及其他四项指标</summary>",
        metric_table(eff, {"seed": "种子", "pair": "比较"}, sign=True),
        "</details></section>",
    ]
    pub = main[main.panel == "public"].sort_values(
        ["domain", "tag"],
        key=lambda s: s.map({"Z": 0, "BaseS": 1, "RelationS": 2, "GenericS": 3})
        if s.name == "tag"
        else s,
    )
    hp += [
        head(3, "源端检测的收益能在哪些设备上重复？"),
        prose("smd"),
        smd_plot(get("smd")),
        prose("other"),
        metric_table(pub, {"domain": "公开数据", "tag": "模型"}, spread=True),
        '<p class="note">SMD 按 28 台逐机计算后等权平均。SKAB 按可排名片段在文件内汇总后对 33 个文件等权平均。各域均为开发暴露数据。没有新增 SMD 混合适配。</p>',
        "<details><summary>原论文模型的同轴四指标参照</summary>",
        table(
            ["数据", "轴", "状态", "AP", "ROC-AUC", "VUS-PR", "VUS-ROC"],
            [
                [
                    r.domain.replace("SWAT", "SWaT"),
                    r.panel,
                    r["mode"],
                    *[f"{r[k + '_mean']:.5f} ± {r[k + '_std']:.5f}" for k in MET[:4]],
                ]
                for _, r in refs.iterrows()
            ],
        ),
        "</details></section>",
    ]
    att = get("attribution")
    hp += [
        head(4, "训练是否改变了读取对事件证据的作用？"),
        prose("read"),
        '<p class="note">own 与 joint 共享模型和纯残差读出。正常侧和事件侧按两种替换顺序取平均。两侧加和等于读取带来的秩变化，按事件长度加权后等于 ROC-AUC 差。末两列是纯残差读取的秩差。</p>',
    ]
    hp.append(
        table(
            [
                "模型",
                "own AP",
                "joint AP",
                "读入 ΔAP",
                "降秩段数 / 50",
                "正常侧",
                "事件侧",
                "等事件",
                "按长度",
            ],
            [
                [
                    k,
                    fmt(r.own_AP),
                    fmt(r.joint_AP),
                    delta(r.read_AP),
                    f"{r.lower:.2f}",
                    delta(r.normal_side_weighted),
                    delta(r.event_side_weighted),
                    delta(r.read_equal),
                    delta(r.read_weighted),
                ]
                for k, r in att.groupby("tag").mean(numeric_only=True).iterrows()
            ],
        )
    )
    hp += [
        "<details><summary>各次训练与两种事件权重</summary>",
        table(
            [
                "种子",
                "模型",
                "ΔAP",
                "降秩段数",
                "等事件 Δ秩",
                "按长度 Δ秩",
                "正式等事件秩",
                "正式按长度秩",
            ],
            [
                [
                    r.seed,
                    r.tag,
                    delta(r.read_AP),
                    int(r.lower),
                    delta(r.read_equal),
                    delta(r.read_weighted),
                    fmt(r.official_equal),
                    fmt(r.official_weighted),
                ]
                for r in att.itertuples()
            ],
        ),
        "</details></section>",
    ]
    hp += [
        head(5, "后续训练目标的选择"),
        prose("decision"),
        prose("bounds"),
        "<p>三次重复刻画固定开发数据和代理任务下的训练变异。设备、事件与训练种子分开统计。原八点弱变化仍接近随机；已有配平时序小增量来自独立合成权重。Generic 未做匹配合成训练，不能继承该结果。</p></section>",
        head(6, "实验条件与复现"),
        "<p>完整模型先扣除共享线性过去预测分量，再从合法可见的多滞后时频片段读取其他变量的信息。Base 保留原正常目标。Relation 对换两个不重叠源窗中的同一条变量轨迹。Generic 在相同支持上添加等能量高斯编辑。两项训练都使用单个互补视图对上的系统分数进行跨背景 softplus 排序，轮换五组；部署平均五组分数。目标正常缩放权限与历史定义一致。PSM 仅在 U 中加入原混合无标签目标损失。</p>",
        prose("cost"),
    ]
    links = {
        "PROTOCOL.md": "实验定义",
        "main.csv": "主表和极值",
        "query_effects.csv": "PSM 配对",
        "public_effects.csv": "源端配对",
        "spread.csv": "集中度",
        "paired_units.csv": "逐机差值",
        "metrics.csv": "原始指标和源阈值",
        "attribution.csv": "读取归因",
        "events.csv": "逐段百分秩",
        "models.csv": "权重身份",
        "banks.csv": "评分索引",
        "REPRODUCTION.md": "复现说明",
        "PAPER.md": "论文结论草稿",
    }
    hp += [
        "<p>"
        + "　".join(f'<a href="{file}">{label}</a>' for file, label in links.items())
        + "</p></section><footer>Hybrid · 三次独立初始化 · 2025 / 2026 / 2027 · 研究材料</footer></main></body></html>"
    ]
    (DOC / "report.html").write_text("".join(hp), encoding="utf8")


if __name__ == "__main__":
    render()
