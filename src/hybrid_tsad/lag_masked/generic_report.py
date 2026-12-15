"""Offline report with the three nested routes and paired public and controlled data."""

import numpy as np
from .generic_tables import MET, MODES, PAIRS, load

DOMAINS = ("PSM", "SWAT", "SMD", "SKAB")
DISPLAY = {
    "SWAT": "SWaT",
    "weak": "弱变化",
    "timing": "配平时滞",
    "strong": "持续正控",
    "SynBase": "FrFT · Base",
    "D-Z": "FrFT-Z",
    "SynRelation": "FrFT · Relation",
    "regression": "简单回归",
    "oracle": "Oracle",
}
TITLES = ["AP", "ROC-AUC", "VUS-PR", "VUS-ROC", "TPR@5%"]
TASKS = ("weak", "timing", "strong")


def title(s):
    return DISPLAY.get(s, s)


def table(headers, rows, caption=""):
    h = "".join(f"<th>{x}</th>" for x in headers)
    parts = []
    for row in rows:
        assert len(row) == len(headers)
        parts.append("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>")
    return f'<div class="scroll"><table><thead><tr>{h}</tr></thead><tbody>{"".join(parts)}</tbody></table></div><p class="note">{caption}</p>'


def links(entries):
    return (
        '<div class="links">'
        + "".join(f'<a href="{k}">{v} ↗</a>' for k, v in entries.items())
        + "</div>"
    )


def diagram(chosen):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 362" role="img" aria-label="三个模型的可见信息与预测路径">',
        """<defs><marker id="arr" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path fill="#54707d" d="M0 0 6 3 0 6Z"/></marker></defs>
    <style>text{font-family:Arial,'Microsoft YaHei',sans-serif;font-size:15px;fill:#183748}</style>
    <rect width="1060" height="362" rx="14" fill="#f4f8fa"/>""",
    ]

    def label(x, y, v, bold=False):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="middle" font-weight="{700 if bold else 400}">{v}</text>'
        )

    def box(x, y, w, text, desc, color="#dcebf1"):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="62" rx="8" fill="{color}"/>'
        )
        label(x + w / 2, y + 25, text, True)
        label(x + w / 2, y + 46, desc)

    def line(d):
        parts.append(
            f'<path d="{d}" fill="none" stroke="#54707d" stroke-width="1.7" marker-end="url(#arr)"/>'
        )

    label(110, 33, "同一遮挡视图", True)
    for i in range(4):
        for j in range(12):
            x, y = 17 + 16 * j, 54 + 29 * i
            c = (i * 5 + j * 7) % 12
            if c < 6:
                parts.append(
                    f'<rect x="{x}" y="{y}" width="14" height="24" rx="2" fill="#cfdbe2"/>'
                )
            else:
                s = " ".join(
                    f"{x + k:.1f},{y + 12 + 8 * np.sin(0.2 * (16 * j + k) + i * 1.45):.1f}"
                    for k in range(15)
                )
                parts.append(
                    f'<polyline points="{s}" fill="none" stroke="#007771" stroke-width="1.6"/>'
                )
    label(110, 192, "灰色位置完全隐藏")
    box(256, 20, 184, "线性过去项 p", "只取可见的过去点")
    box(256, 111, 184, "自身编码 e", "单变量 MMA")
    box(256, 223, 184, "可见残差 z", "a ⊙ (x − p)", "#cbeae1")
    box(493, 223, 209, "原采样轴切片", "七种 lag · 排除自身", "#cbeae1")
    box(746, 223, 188, "频带内读取", "Q(e) · K/V(z,e)", "#cbeae1")
    box(504, 111, 187, "头部输入 h", "原编码或恢复幅度")
    box(752, 111, 180, "共同重构出口", "p + head(h)", "#fee6bd")
    box(752, 20, 180, "末点评分", "绝对误差 + 余弦差", "#fee6bd")
    for path in [
        "M211 90H228V51H254",
        "M211 142H254",
        "M228 90V254H254",
        "M440 51H451V204H348V221",
        "M440 51H706V96H792V109",
        "M440 142H502",
        "M440 254H491",
        "M702 254H744",
        "M746 232H724V186H667V175",
        "M691 142H750",
        "M890 111V84",
        "M440 163H477V195H710Q724 210 738 195H856V221",
        "M842 20V9H980V37",
    ]:
        line(path)
    label(988, 57, "变量平均")
    label(988, 79, "五组平均")
    label(988, 101, "窗末发布")
    label(576, 301, "前 160 点共同可见关系提供注意力偏置")
    label(214, 337, "Own 取 h = e，跳过绿色路径", chosen == "Own")
    label(540, 337, "Time 取零阶坐标", chosen == "Time")
    label(858, 337, "FrFT 由可见 e 决定片段共享阶次", chosen == "FrFT")
    return "".join(parts) + "</svg>"


def public_plot():
    f = load("effects")
    series = []
    for d in DOMAINS:
        for a, b in PAIRS:
            p = f"{a}-G − {b}-G"
            x = (
                f[(f.domain == d) & (f.pair == p)].sort_values("seed").AP.to_numpy()
                * 100
            )
            assert x.shape == (3,)
            series.append((title(d), a + " − " + b, x))
    lim = max(0.1, np.ceil(max(abs(x).max() for _, _, x in series) * 10) / 10)

    def sx(v):
        return 591 + 306 * v / lim

    s = [
        '<svg viewBox="0 0 1040 485" role="img" aria-label="各域 AP 配对差，以百分点为单位">'
    ]
    for v in np.linspace(-lim, lim, 5):
        c = "#5e7481" if v == 0 else "#dce6ea"
        s.append(
            f'<path d="M{sx(v)} 35V467" stroke="{c}"/><text x="{sx(v)}" y="22" text-anchor="middle">{v:.2f}</text>'
        )
    for i, (d, p, v) in enumerate(series):
        y = 54 + 35 * i
        if i % 3 == 0:
            s.append(
                f'<text x="12" y="{y + 39}" font-weight="700">{d}</text><path d="M5 {y - 18}H1034" stroke="#dce6ea"/>'
            )
        s.append(
            f'<text x="109" y="{y + 5}">{p}</text><path d="M{sx(min(v))} {y} H{sx(max(v))}" stroke="#92acba" stroke-width="3"/>'
        )
        for j, c in enumerate(("#126d77", "#c47617", "#51499b")):
            s.append(
                f'<circle cx="{sx(v[j])}" cy="{y + 6 * (j - 1)}" r="4.8" fill="{c}"/>'
            )
        s.append(f'<text x="1020" y="{y + 5}" text-anchor="end">{v.mean():+.3f}</text>')
    return "".join(s) + '<text x="1018" y="22" text-anchor="end">均值</text></svg>'


def real():
    f = load("main").set_index(["domain", "mode", "stage"])
    ref = load("reference_summary").set_index(["domain", "model"])
    rows = []
    for d in DOMAINS:
        for name in MODES:
            r = f.loc[d, name, "G"]
            rows.append(
                [title(d), name + "-G"]
                + [
                    f"{r[m + '_mean']:.5f}<small> ± {r[m + '_std']:.5f}</small>"
                    for m in MET
                ]
            )
    return (
        table(
            ["公开域", "模型", *TITLES],
            rows,
            "使用原目标正常缩放权限，权重只在源端更新。SMD 对 28 台等权，SKAB 的 34 个片段先在文件内平均，再对 33 个文件等权。表中报告三次训练的均值和样本标准差。TPR@5% 使用带标签经验 ROC 插值，不代表部署阈值保证。",
        )
        + '<div class="scroll plot">'
        + public_plot()
        + '</div><p class="note">AP 差值以百分点表示。每行从上到下为 2025、2026、2027。线段连接最小值与最大值。</p>'
        + table(
            ["公开域", "背景参照", *TITLES[:4]],
            [
                [title(d), name]
                + [f"{ref.loc[(d, name), m + '_mean']:.5f}" for m in MET[:4]]
                for d in DOMAINS
                for name in ("Paper Z", "D Base-S")
            ],
            "Paper Z 为原论文冻结模型。D Base-S 延续原正常目标。两者用作性能定位。",
        )
        + links(
            {
                "main.csv": "主表与范围",
                "PROTOCOL.md": "分母与数据权限",
                "absolute.csv": "逐次原值含 Z",
                "effects.csv": "逐次配对差",
                "paired.csv": "配对统计",
                "reference.csv": "原论文和 Base-S",
            }
        )
    )


def devices():
    df = load("concentration").query("metric=='AP'")
    rows = []
    for a, b in PAIRS:
        for r in df[df.pair == f"{a}-G − {b}-G"].itertuples():
            rows.append(
                [
                    a + " − " + b,
                    r.seed,
                    f"{r.mean:+.5f}",
                    f"{r.median:+.5f}",
                    f"{r.wins} / {r.ties} / {r.losses}",
                    f"{r.top3:.1%}",
                    r.leaders.replace("machine-", ""),
                ]
            )
    return table(
        [
            "配对",
            "训练种子",
            "均值",
            "中位数",
            "胜 / 平 / 负",
            "前三占比",
            "正增量前三台",
        ],
        rows,
        "每行 28 台。前三占比的分母是全部正 AP 差之和。机器编号省略 machine- 前缀。",
    ) + links(
        {
            "segments.csv": "逐片段",
            "units.csv": "逐设备和文件",
            "unit_effects.csv": "配对差",
            "concentration.csv": "五指标集中度",
            "event_ranks.csv.gz": "事件百分秩",
        }
    )


def mechanisms():
    r = load("response_mean").set_index("model")
    names = (*MODES, "Time-Z", "D-Z", "SynBase", "SynRelation", "regression", "oracle")
    stats = table(
        ["合成训练身份", "驱动可见 RMSE", "不可见 RMSE", "可见响应斜率"],
        [
            [title(n)]
            + [f"{r.loc[n, k]:.5f}" for k in ("visible_rmse", "missing_rmse", "slope")]
            for n in names
        ],
        "Own、Time、FrFT 无后缀时均指 Generic 终点。每个噪声和滞后条件分别计算后等权平均。正确驱动在约 50.27% 的对应位置可见，生成斜率为 0.8。",
    )
    s = load("synthetic_main").set_index(["model", "task", "read", "level"])
    for rule in ("official", "A2"):
        rows = []
        for task in TASKS:
            for name in names:
                use = "abs" if rule == "official" and name in names[-2:] else rule
                t = s.loc[name, task, use, "system"]
                rows.append(
                    [
                        title(task),
                        title(name) + (" *" if use == "abs" else ""),
                        f"{s.loc[(name, task, use, 'local'), 'auc']:.5f}",
                    ]
                    + [f"{t[k]:.5f}" for k in ("auc", "ap", "fpr", "tpr", "net")]
                )
        stats += (
            "<h3>"
            + ("正式系统评分" if rule == "official" else "A2 区间读出诊断")
            + "</h3>"
            + table(
                [
                    "任务",
                    "预测器",
                    "局部 AUC",
                    "系统 AUC",
                    "系统 AP",
                    "FPR",
                    "TPR",
                    "TPR−FPR",
                ],
                rows,
                "* 回归与 Oracle 没有 MMA 嵌入，使用纯绝对末点残差。Oracle 额外知道配对、滞后与系数。局部列知道接收通道。"
                if rule == "official"
                else "原 A2 按独立正常数据拟合并校准。时滞任务的 FPR 是合法传播变化超阈率。",
            )
        )
    return stats + links(
        {
            "response.csv": "斜率与误差分层",
            "synthetic.csv": "完整条件",
            "synthetic_noise.csv": "方向及噪声",
            "synthetic_effects.csv": "差值与背景区间",
            "synthetic_paired.csv": "逐条件配对",
        }
    )


def speed():
    v = load("performance_summary").set_index(["mode", "channels", "batch"])
    risk = load("normal_summary").set_index(["mode", "domain", "stage"])
    w = load("models")
    rows = []
    for n in MODES:
        count = int(w[w["mode"] == n].parameters.unique().item())
        rows.append(
            [n + "-G", f"{count:,}"]
            + [f"{risk.loc[(n, d, 'G'), 'mse_mean']:.5f}" for d in ("TEP", "HAI")]
            + [
                f"{v.loc[(n, c, 1), 'ms_mean']:.2f} / {v.loc[(n, c, 96), 'windows_s_mean']:.0f}"
                for c in (25, 31, 38, 8)
            ]
        )
    return table(
        [
            "模型",
            "参数",
            "TEP MSE",
            "HAI MSE",
            "25 通道",
            "31 通道",
            "38 通道",
            "8 通道",
        ],
        rows,
        "正常源 SELECT 的固定面板。耗时列为单窗毫秒 / 批量 96 时每秒窗数。A40、FP32、五对遮挡，CUDA 图重放，不含数据读取。Time 保留无梯度的阶次网络。",
    ) + links(
        {
            "normal.csv": "正常风险",
            "performance.csv": "计时",
            "bank_cost.csv": "评分总耗时",
            "models.csv": "权重与计划",
            "banks.csv": "公开评分索引",
            "mechanism_banks.json": "合成评分索引",
            "REPRODUCTION.md": "复现说明",
            "PAPER.md": "论文草稿",
            "METHOD.md": "数学定义",
            "PROTOCOL.md": "实验协议",
        }
    )


def render():
    from .generic_tables import DOC
    from html import escape

    d = dict(
        line.split("=", 1)
        for line in (DOC / "interpretation.txt").read_text(encoding="utf8").splitlines()
        if line
    )

    def p(key):
        return "<p>" + escape(d[key]) + "</p>"

    fig = diagram(d["chosen"])
    (DOC / "architecture.svg").write_text(fig, encoding="utf8")
    sections = [
        ("01", "跨变量读取与分数阶坐标改变了多少真实排名？", p("public") + real()),
        ("02", "哪些设备贡献了增量？", p("smd") + devices()),
        (
            "03",
            "模型学会了什么正常响应？",
            p("response") + p("timing") + p("weak") + mechanisms(),
        ),
        ("04", "增加读取需要多少计算？", p("cost") + speed()),
        (
            "05",
            "保留什么结构，怎样训练和部署？",
            fig
            + p("method")
            + p("decision")
            + p("adapt")
            + links({"architecture.svg": "矢量方法图", "README.md": "结果索引"}),
        ),
    ]
    body = "".join(
        f'<section id="s{i}"><h2><b>{i}</b>{t}</h2>{content}</section>'
        for i, t, content in sections
    )
    html = (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>跨变量读取与时频表示的检测贡献</title>
<style>
*{box-sizing:border-box}body{margin:0;font:16px/1.84 "Segoe UI","Microsoft YaHei",sans-serif;background:#f0f4f6;color:#173347}main,header>div,nav>div{width:min(1180px,95vw);margin:auto}header{background:#123247;color:white;padding:44px 15px 30px}h1{font-size:clamp(26px,4vw,41px);line-height:1.32;margin:16px 0}header strong{letter-spacing:2px;color:#89e2d0;font-size:14px}header p{color:#e4f1f7;font-size:18px;max-width:1000px}nav{background:white;position:sticky;top:0;border-bottom:1px solid #bdcfd8}nav>div,.links{display:flex;flex-wrap:wrap;gap:8px 23px;padding:10px 0}a{color:#006962;text-decoration:none}a:hover{text-decoration:underline}section{background:white;border:1px solid #d1dee5;border-radius:12px;padding:clamp(12px,3vw,34px);margin:22px 0;scroll-margin-top:100px}h2,h3{line-height:1.45}h2{margin:0 0 14px;font-size:23px}b{margin-right:14px;color:#00746c}h3{margin:28px 0 12px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px;white-space:nowrap;text-align:right;border-block:2px solid #214254}td,th{padding:8px;border-bottom:1px solid #dae5e9}tr:hover,th{background:#ebf4f5}td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}small{color:#516c7b}.scroll{overflow:auto}.plot svg{min-width:740px}svg{display:block;width:100%;font-size:15px;fill:#183748}.note,.links{color:#506778;font-size:14px}.links a{font-weight:600}footer{padding:0 0 28px;color:#4b6473}@media print{nav,.links{display:none}body,section{background:white}main{width:100%}table{font-size:10px}td,th{padding:3px}tr,svg{break-inside:avoid}.scroll{overflow:visible}.plot svg{min-width:0}section{padding:8px;border:0}}
</style><header><div><strong>HYBRID　 /　 多变量异常检测　 /　 固定 Generic 训练</strong><h1>跨变量读取与时频表示的检测贡献</h1>"""
        + p("lead")
        + """</div></header><nav><div><a href="#s01">公开检测</a><a href="#s02">设备差异</a><a href="#s03">受控机制</a><a href="#s04">计算代价</a><a href="#s05">结构选择</a></div></nav><main>"""
        + body
        + """<footer>真实源训练三次重复 ｜ 合成机制一次训练 ｜ 开发数据复验 ｜ 正式评分始终使用原五组互补遮挡和窗末发布</footer></main></html>"""
    )
    (DOC / "report.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    render()
