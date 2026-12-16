"""Create an offline report from the fixed manuscript-free study directory."""

import json
import sys
from html import escape
from pathlib import Path

import mistune
import pandas as pd
from bs4 import BeautifulSoup

from .checks import check_tables

HERE = Path(__file__).resolve().parent
SOURCE = (
    "https://github.com/codexpker/Hybrid/blob/2ea0758e2d7a84ae7b93d412bf5d7d488be97934/"
)
TITLES = {
    "Time": "Time-G",
    "R0": "等权关系",
    "Relation": "训练后关系",
    "Uniform": "等权组合",
    "E-S": "训练后组合",
    "Own": "Own-G",
    "FrFT": "FrFT-G",
    "end": "末点绝对值",
    "abs": "平均绝对值",
    "sum": "有符号和幅值",
    "diff": "相邻差分",
}


def data_table(head, rows):
    return (
        "<table><thead><tr>"
        + "".join(f"<th>{escape(str(k))}</th>" for k in head)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{escape(str(i))}</td>" for i in r) + "</tr>"
            for r in rows
        )
        + "</tbody></table>"
    )


def widgets(path):
    def t(f):
        return pd.read_csv(path / "tables" / (f + ".csv"))

    def records(d):
        return json.loads(
            d.to_json(orient="records", force_ascii=False, double_precision=12)
        )

    scores = ["Time", "R0", "Uniform", "Relation", "E-S", "end", "abs", "sum", "diff"]
    c = t("cluster")
    c = c[c.score.isin(scores) & c.quantity.isin(["win", "auc"])]
    units = t("SMD").copy()
    assert len(units) == 112
    summary = '<div class="quick">'
    for anchor, tag, value, desc in [
        ("s3", "配平错位 · 系统 AUC", "0.551 → 0.800", "Time-G 加入等权关系证据"),
        ("s4", "SMD QUERY · 末点分差", "+0.053", "当前发送值的分配项"),
        ("s5", "PSM QUERY · 完整 AP", "−0.165", "训练后组合相对 Time-G"),
    ]:
        summary += f'<a href="#{anchor}">{tag}<b>{value}</b><small>{desc}</small></a>'
    summary += "</div>"
    # The local signal and the system use the same backgrounds and the archived reductions.
    chart = '<figure><figcaption>同一关系分量的三个读出位置</figcaption><p class="note">配平时滞 AUC　<i class="first"></i> 逐视图均值　<i class="second"></i> 已知接收端　<i class="third"></i> 全通道系统</p>'
    z = t("mechanism")
    z = z[z.experiment == "timing"].set_index(["stage", "score"])
    for name in ["end", "abs", "sum", "diff"]:
        chart += f'<div class="group"><b>{TITLES[name]}</b><div>'
        for step, tone in zip(
            ("view", "local", "system"), ("first", "second", "third")
        ):
            v = z.loc[(step, name)].auc
            chart += f'<div class="bars"><div><i class="{tone}" style="width:{v * 100:.5f}%"></i></div><span>{v:.3f}</span></div>'
        chart += "</div></div>"
    chart += '<p class="note">横轴 0–1，竖线为 0.5。每个遮挡在同一批背景上评价。</p></figure>'
    explore = """<figure id="explorer">
        <figcaption>查看匹配后的异常区分</figcaption>
        <div class="switch">
        <label>记录<select id="domain"><option>SMD</option><option>PSM</option></select></label>
        <label>面板<select id="panel"><option value="query">QUERY</option><option value="public">公共</option></select></label>
        <label>宽度<select id="width"><option value=".5">主匹配 0.50</option><option value=".25">敏感性 0.25</option></select></label>
        <label>统计量<select id="quantity"><option value="win">同对胜率</option><option value="auc">合并 AUC</option></select></label>
        </div><div id="units" aria-live="polite"></div>
        <div id="forest"></div><p class="note">线段为 95% 描述区间，虚线为 0.5。横轴 0–1。详细分差与样本量见区间表。</p>
        <details id="machines"><summary>查看全部 28 台设备的匹配结果与原完整 AP</summary>
        <p class="note">改变宽度不会改变完整 AP。无支持记为“缺”，区间过稀的设备仍保留点估计。最后两列均为训练后组合减 Time-G。</p>
        <div class="scroll"><table><thead><tr><th>设备</th><th>有支持事件</th><th>匹配点</th><th>末点胜率</th><th>差分胜率</th><th>Δ胜率</th><th>Δ完整 AP</th></tr></thead><tbody id="machinebody"></tbody></table></div></details>
        <noscript>请用上方主表和下方 CSV 查阅固定数值。</noscript></figure>"""
    f = t("full")
    rows = []
    for r in f.itertuples():
        rows.append(
            [
                "SWaT" if r.domain == "SWAT" else r.domain,
                r.panel,
                TITLES.get(r.method, r.method),
                *[
                    f"{getattr(r, m + '_mean'):.4f}"
                    for m in [
                        "AP",
                        "ROC_AUC",
                        "VUS_PR",
                        "VUS_ROC",
                        "tpr5",
                        "fpr",
                        "tpr",
                    ]
                ],
            ]
        )
    public = (
        "<details><summary>展开原评价范围的四指标与工作点</summary>"
        + data_table(
            [
                "数据",
                "面板",
                "读出",
                "AP",
                "ROC-AUC",
                "VUS-PR",
                "VUS-ROC",
                "TPR@5%",
                "源阈值 FPR",
                "源阈值 TPR",
            ],
            rows,
        )
        + "</details>"
    )
    rank = t("event_rank")
    rank = rank[
        (rank.task == "PSM")
        & (rank.panel == "query")
        & (rank.contrast == "E-S vs Time")
    ]
    z = rank.groupby(["start", "stop"], as_index=False)[
        ["coverage", "rank_old", "rank_new", "delta_rank", "ap_term"]
    ].mean()
    assert len(z) == 50
    rows = [
        [
            r.start,
            r.stop,
            f"{r.coverage:.1%}",
            f"{r.rank_old:.3f}",
            f"{r.rank_new:.3f}",
            f"{r.delta_rank:+.4f}",
            f"{r.ap_term:+.5f}",
        ]
        for r in z.itertuples()
    ]
    cases = (
        "<details><summary>按时间查阅 PSM QUERY 的全部 50 个事件</summary>"
        + data_table(
            [
                "起点",
                "终点不含",
                "支持比例",
                "T 百分秩",
                "E-S 百分秩",
                "秩变化",
                "AP 项",
            ],
            rows,
        )
        + "</details>"
    )
    obj = dict(stats=records(c), units=records(units), names=TITLES, order=scores)
    return dict(
        summary=summary, mechanism=chart, explorer=explore, public=public, cases=cases
    ), obj


def build(directory):
    directory = Path(directory).resolve()
    check_tables(directory / "tables", directory.parent)
    special, obj = widgets(directory)
    md = mistune.create_markdown(escape=False, plugins=["table"])
    title = "当单变量变化相近时，跨变量偏离还能区分异常吗？"
    shortcuts = {
        "README.md": "#top",
        "PROTOCOL.md": "#protocol",
        "NEXT_MODEL_CHANGE.md": "#next",
        "REPRODUCTION.md": "#data",
        "report.html": "#top",
    }

    def section(file):
        html = md((directory / file).read_text(encoding="utf8"))
        if file == "README.md":
            for name, widget in special.items():
                marker = f"<!-- {name} -->"
                assert marker in html
                html = html.replace(marker, widget)
        doc = BeautifulSoup(html, "html.parser")
        if file == "README.md":
            assert doc.h1.get_text(strip=True) == title and len(doc.find_all("h2")) == 7
            doc.h1.decompose()
            doc.p.decompose()
            for i, h in enumerate(doc.find_all("h2")):
                h["id"] = f"s{i + 1}"
        else:
            doc.h1.name = "h2"
            for h in doc.find_all("h2")[1:]:
                h.name = "h3"
        for a in doc.find_all("a"):
            href = a["href"]
            if href in shortcuts:
                a["href"] = shortcuts[href]
            elif href.startswith("../"):
                target = (
                    (directory / href)
                    .resolve()
                    .relative_to(directory.parents[6])
                    .as_posix()
                )
                a["href"] = SOURCE + target
            elif href.startswith("tables/"):
                assert (directory / href).exists(), href
        for t in doc.find_all("table"):
            if "scroll" not in t.parent.get("class", []):
                box = doc.new_tag("div")
                box["class"] = "scroll"
                t.wrap(box)
        return str(doc)

    content = section("README.md")
    extra = "".join(
        f'<section id="{key}">{section(file)}</section>'
        for key, file in [
            ("next", "NEXT_MODEL_CHANGE.md"),
            ("protocol", "PROTOCOL.md"),
            ("data", "REPRODUCTION.md"),
        ]
    )
    menu = "".join(
        f'<a href="#{item}">{label}</a>'
        for item, label in zip(
            ["top", "s2", "s3", "s4", "s5", "s7", "next", "protocol", "data"],
            [
                "摘要",
                "代理",
                "机制",
                "条件匹配",
                "完整检测",
                "决策依据",
                "下一项改动",
                "协议",
                "复现",
            ],
        )
    )
    css = (HERE / "report.css").read_text(encoding="utf8")
    js = (HERE / "report.js").read_text(encoding="utf8")
    payload = json.dumps(
        obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    result = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>{css}</style></head><body id="top">
<header><div><p>HYBRID　 / 　MULTIVARIATE TIME SERIES <span>2026.12.16</span></p>
<h1>{title}</h1><p class="deck">Time-G + Generic-S　 ·　 三个训练重复　 ·　 冻结结果的条件归因</p></div></header>
<nav aria-label="报告章节"><div>{menu}</div></nav>
<main>{content}{extra}</main>
<footer>Hybrid　 ·　跨变量条件证据研究　 / 　<a href="#top">回到首页 ↑</a></footer>
<script>const payload={payload};\n{js}</script></body></html>"""
    (directory / "report.html").write_text(result, encoding="utf8", newline="\n")
    print("Generated", len(result.encode("utf8")), "UTF-8 bytes.")


if __name__ == "__main__":
    build(sys.argv[1])
