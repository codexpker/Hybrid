"""Offline HTML, accessible without JS. Every figure derives from matched rows."""

from html import escape
import numpy as np
from .time_balance_tables import DOC, get, MET, STAGES
from .generic_report import table, links

D = ("PSM", "SMD")
U = STAGES[2:]
NAMES = ["AP", "ROC-AUC", "VUS-PR", "VUS-ROC", "TPR@5%"]


def fmt(x, k=5):
    return f"{x:.{k}f}"


def diff(x, k=5):
    return (
        f'<span class="{"pos" if x > 0 else "neg" if x < 0 else ""}">{x:+.{k}f}</span>'
    )


def stat(row, col, delta=False):
    f = diff if delta else fmt
    return f(row[col + "_mean"]) + "<small> ± " + fmt(row[col + "_std"]) + "</small>"


def summary():
    a = get("main").set_index(["domain", "stage"])
    return table(
        ["域", "状态", *NAMES],
        [[d, k, *[stat(a.loc[d, k], m) for m in MET]] for d in D for k in STAGES],
        "独立 QUERY，三种子均值 ± 样本标准差。PSM 64,629 个末点，SMD 439,946 个末点，SMD 先逐机计算，再等权汇总 28 台。经验 TPR@5% 在带标签的 ROC 曲线上插值。",
    )


def effects():
    a = get("paired").set_index(["domain", "pair"])
    b = get("effects").set_index(["domain", "pair", "seed"])
    rows = []
    for d in D:
        for k in [
            "U0-S",
            "U1-S",
            "U2-S",
            "U3-S",
            "U0-Z",
            "U1-Z",
            "U2-Z",
            "U3-Z",
            "U1-U0",
            "U2-U0",
            "U3-U0",
            "U3-U2",
            "U3-U1",
            "interaction",
        ]:
            v = a.loc[d, k]
            rows.append(
                [
                    d,
                    k.replace("-", "−") if k != "interaction" else "交互",
                    *[diff(b.loc[d, k, s].AP) for s in (2025, 2026, 2027)],
                    stat(v, "AP", True),
                    *[diff(v[m + "_mean"]) for m in MET[1:]],
                ]
            )
    return table(
        ["域", "差值", "AP 2025", "AP 2026", "AP 2027", "AP 均值 ± SD", *NAMES[1:]],
        rows,
        "逐种子和设备配对后计算。交互为 (U3−U2)−(U1−U0)，表示一个因素改变了另一个因素的指标增量。蓝绿表示增加，橙色表示减少。",
    )


def working():
    f = get("main").set_index(["domain", "stage"])
    s = get("source_summary").set_index(["domain", "stage"])
    return table(
        ["域", "状态", "阈值", "实际 FPR", "全窗正常 FPR", "实际 TPR", "TPR−FPR"],
        [
            [
                d,
                k,
                fmt(s.loc[d, k].cut_mean),
                *[fmt(f.loc[d, k][c + "_mean"]) for c in ("fpr", "clean_fpr", "tpr")],
                fmt(f.loc[d, k].tpr_mean - f.loc[d, k].fpr_mean),
            ]
            for d in D
            for k in STAGES
        ],
        "每个状态独立使用同一 510 个 HAI 正常校准窗的第 486 个有序分数作阈值，严格超出才报警。实际 FPR 的分母为 QUERY 所有非异常末点。全窗正常要求最近 192 点均无异常。这里报告点级报警，未合并重复告警。",
    )


def grid():
    a = get("SMD").sort_values("U0-S")
    rows = []
    for _, r in a.iterrows():
        rows.append(
            [
                r.task,
                *[fmt(r[k], 4) for k in STAGES],
                *[diff(r[k + "-S"], 4) for k in U],
                *[diff(r[k + "-U0"], 4) for k in U[1:]],
            ]
        )
    return table(
        ["SMD", *STAGES, *[k + "−S" for k in U], *[k + "−U0" for k in U[1:]]],
        rows,
        "按历史 U0−S 排列，保留所有设备。表内为三次训练的平均 AP 及同机差值。",
    )


def devices():
    a = get("spread").query("seed=='avg' and metric=='AP'").set_index("pair")
    rows = []
    for k in [i + "-S" for i in U] + [i + "-U0" for i in U[1:]]:
        r = a.loc[k]
        rows.append(
            [
                k,
                diff(r["mean"]),
                diff(r["median"]),
                f"{r.wins} / {r.ties} / {r.losses}",
                f"{r.top3:.1%}",
                str(r.top).replace("machine-", ""),
            ]
        )
    return table(
        ["AP 差", "均值", "中位数", "胜 / 平 / 负", "前三占比", "正收益前三台"],
        rows,
        "先对每台的配对差取三次均值。正收益占比的分母只含正差。",
    )


def events():
    a = get("PSM")
    rows = []
    for _, r in a.iterrows():
        rows.append(
            [
                f"[{int(r.start)}, {int(r.end)})",
                int(r.length),
                *[fmt(r[k], 4) for k in STAGES],
                *[diff(r[k + "-S"], 4) for k in U],
            ]
        )
    b = (
        get("event_summary")
        .query("domain=='PSM'")
        .sort_values("length", ascending=False)
    )
    long = []
    for k in U:
        x = b[b.pair == k + "-S"]
        r = x.iloc[0]
        long.append(
            [
                k,
                f"{int((x.official_rank > 0).sum())} / {int((x.official_rank == 0).sum())} / {int((x.official_rank < 0).sum())}",
                int(r.losses),
                *[
                    diff(r[c])
                    for c in (
                        "official_rank",
                        "normal_side",
                        "event_side",
                        "absolute",
                        "cosine",
                        "G",
                    )
                ],
            ]
        )
    return (
        table(
            [
                "相对 S",
                "50 段升 / 平 / 降",
                "最长段降秩次数",
                "最长段 Δ秩",
                "正常侧",
                "事件侧",
                "Δ绝对项",
                "Δ余弦项",
                "ΔG",
            ],
            long,
            "最长段为 [60023, 64875)，占异常点 28.0%。正常侧与事件侧用两种替换顺序的边际变化平均得到，二者之和等于秩差。",
        )
        + "<details><summary>展开 PSM 全部 50 段事件</summary>"
        + table(
            ["区间", "长度", *STAGES, *[k + "−S" for k in U]],
            rows,
            "每个事件内的末点评分相对同一状态全部正常末点的平均百分秩，取值 0 至 1。区间左闭右开。",
        )
        + "</details>"
    )


def source():
    a = get("source_summary").set_index(["domain", "stage"])
    return table(
        [
            "域",
            "状态",
            "TEP 损失",
            "HAI 损失",
            "两源平均",
            "原生损失",
            "编辑 AUC",
            "TEP 分差",
            "HAI 分差",
        ],
        [
            [
                d,
                k,
                *[
                    fmt(a.loc[d, k][c + "_mean"])
                    for c in [
                        "TEP_loss",
                        "HAI_loss",
                        "loss",
                        "native",
                        "proxy_auc",
                        "TEP_gap",
                        "HAI_gap",
                    ]
                ],
            ]
            for d in D
            for k in STAGES
        ],
        "源正常 SELECT 损失含过去预测、重构及 patch 项。原生损失不计过去预测。两源等权。编辑 AUC 使用分离的 Generic 留出代理，分差为编辑减原窗的正式分数。",
    )


def risks():
    a = get("main").set_index(["domain", "stage"])
    return table(
        [
            "域",
            "状态",
            "正常自身",
            "正常联合",
            "正常 G",
            "事件自身",
            "事件联合",
            "事件 G",
            "own AP",
            "joint AP",
            "读取差",
        ],
        [
            [
                d,
                k,
                *[
                    fmt(a.loc[d, k][c + "_mean"], 4)
                    for c in [
                        "clean_own2",
                        "clean_joint2",
                        "clean_G",
                        "event_own2",
                        "event_joint2",
                        "event_G",
                        "own_AP",
                        "joint_AP",
                        "read_AP",
                    ]
                ],
            ]
            for d in D
            for k in STAGES
        ],
        "正常行使用全窗正常足迹。误差为视图平均预测的末点均方误差，G 为自身减联合。own 同权旁路保留过去项与同变量可见编码。两种纯残差 AP 均先平均预测再取绝对值，正式评分还改变运算顺序并包括余弦项。",
    )


def influence():
    g = get("gradient_means").set_index(["domain", "stage"])
    cols = [
        "max_share",
        "max_channel",
        "high_pair",
        "target",
        "source",
        "clip",
        "target_displacement",
        "relative",
    ]
    return table(
        [
            "域",
            "状态",
            "最大窗份额",
            "窗内首通道",
            "两高能机",
            "目标范数",
            "源范数",
            "裁剪系数",
            "目标位移差",
            "相对位移差",
        ],
        [
            [
                d,
                k,
                *[
                    fmt(g.loc[d, k][c]) if d == "SMD" or c != "high_pair" else "—"
                    for c in cols
                ],
            ]
            for d in D
            for k in U
        ],
        "取 0、100、1000、1995 步状态及下一批，三次训练共 12 个匹配批次。窗口份额按各窗参数梯度范数除以批内范数之和，通道同理。两高能机为 3-4 与 2-3，未入批记零。范数不计方向抵消。位移差在相同 AdamW 状态与源系数下，比较加入和移除目标后的实际参数步，分母为加入目标的步长。",
    )


def strength():
    e = get("energy_summary")
    rows = []
    for r in e[e.task.isin(["machine-3-4", "machine-2-3", "PSM"])].itertuples():
        rows.append(
            [
                r.task,
                r.stage,
                r.percentile,
                fmt(r.energy, 3),
                fmt(r.raw),
                fmt(r.after_channels),
                fmt(r.effective),
            ]
        )
    return table(
        ["设备", "状态", "能量分位", "能量", "原梯度", "若仅限通道", "实际规则下"],
        rows,
        "在每个状态的第 1000 步固定模型，按各设备原始暴露计划取第 50、95、100 百分位的窗口，使用其原始遮挡。梯度范数在乘 1/16 和总梯度裁剪之前计算。中间列也对 U0、U2 试算，实际规则列对两者保留原梯度。",
    )


def chart():
    a = get("effects")
    code = [
        '<div class="scroll"><svg viewBox="0 0 1020 320" role="img" aria-label="两个域每次训练对 S 的 AP 差">'
    ]

    def label(x, y, v):
        code.append(
            f'<text x="{x}" y="{y}" text-anchor="middle" fill="#234351">{v}</text>'
        )

    for i, d in enumerate(D):
        x0 = 260 + 500 * i
        label(x0, 24, d + "　AP 相对 S")
        h = a[a.domain.eq(d) & a.pair.isin([k + "-S" for k in U])]
        lim = np.ceil(max(0.005, h.AP.abs().max()) * 1000) / 1000
        for v in [-lim, -lim / 2, 0, lim / 2, lim]:
            x = x0 + v / lim * 176
            code.append(
                f'<path d="M{x} 54v222" stroke="{("#456376" if v == 0 else "#d6e3e3")}"/>'
            )
            label(x, 302, f"{v:+.4f}")
        for j, k in enumerate(U):
            y = 78 + j * 57
            label(x0 - 210, y + 6, k)
            arr = h[h.pair == k + "-S"].sort_values("seed").AP.to_numpy()
            code.append(
                f'<path d="M{x0} {y}h{arr.mean() / lim * 176}" stroke="#a1c8ca" stroke-width="16"/>'
            )
            for z, col in enumerate(["#205b9b", "#bc570b", "#764987"]):
                code.append(
                    f'<circle cx="{x0 + arr[z] / lim * 176}" cy="{y + 11 * (z - 1)}" r="5" fill="{col}"><title>{2025 + z} {arr[z]:+.5f}</title></circle>'
                )
    return (
        "".join(code)
        + '</svg></div><p class="note">浅色柱为三次均值。蓝、橙、紫点依次代表 2025、2026、2027。每个域独立标尺。</p>'
    )


def render():
    f = dict(
        x.split("=", 1)
        for x in (DOC / "findings.txt").read_text(encoding="utf8").splitlines()
        if x
    )

    def p(k):
        return "<p>" + escape(f[k]) + "</p>"

    def refs(items):
        return links({k + ".csv": v for k, v in items})

    parts = [
        (
            "检测",
            "混合学习能超过同曝光源续训吗？",
            p("transfer")
            + chart()
            + summary()
            + effects()
            + p("interaction")
            + refs(
                [
                    ("main", "主表"),
                    ("by_seed", "逐次原值"),
                    ("effects", "逐次配对"),
                    ("paired", "均值、标准差及范围"),
                ]
            ),
        ),
        (
            "工作点",
            "固定源校准规则下，误报和检出怎样变化？",
            p("alerts") + working() + refs([("metrics", "所有工作点与排名")]),
        ),
        (
            "设备",
            "哪些设备保住了收益？",
            p("devices")
            + devices()
            + grid()
            + refs(
                [
                    ("SMD", "28 台设备"),
                    ("spread", "集中度"),
                    ("cohorts", "原受损与受益组"),
                    ("device_pairs", "逐机逐次配对"),
                ]
            ),
        ),
        (
            "行为",
            "正常拟合与事件证据如何变化？",
            p("normal")
            + risks()
            + p("events")
            + events()
            + p("source")
            + source()
            + refs(
                [
                    ("validation", "源验证"),
                    ("risk", "误差及分数分布"),
                    ("events", "事件原值"),
                    ("event_summary", "事件秩变化"),
                    ("event_pairs", "逐次事件配对"),
                ]
            ),
        ),
        (
            "更新",
            "目标贡献均衡是否改变了实际更新？",
            p("gradient")
            + influence()
            + p("energy")
            + strength()
            + refs(
                [
                    ("steps", "AdamW 试算"),
                    ("window_shares", "逐窗贡献"),
                    ("device_gradient", "逐机贡献"),
                    ("channel_gradient", "逐通道贡献"),
                    ("energy", "能量分层"),
                    ("updates", "参数位移"),
                ]
            )
            + links({"channels.csv.gz": "逐窗逐通道梯度"}),
        ),
        (
            "决定",
            "后续的默认训练规则",
            p("choice")
            + p("cost")
            + links(
                {
                    "README.md": "结果索引",
                    "PROTOCOL.md": "方法与权限",
                    "REPRODUCTION.md": "复建与推理",
                    "models.csv": "权重索引",
                    "banks.csv": "银行索引",
                    "training.json": "训练身份",
                    "training.csv": "训练轨迹",
                    "fit.json": "源 FIT 标尺",
                }
            ),
        ),
    ]
    nav = "".join(
        f'<a href="#s{i}">{name}</a>' for i, (name, _, _) in enumerate(parts, 1)
    )
    body = "".join(
        f'<section id="s{i}"><h2><b>0{i}</b>{title}</h2>{txt}</section>'
        for i, (_, title, txt) in enumerate(parts, 1)
    )
    header = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Time-G · 混合目标更新</title><style>
 *{box-sizing:border-box}body{background:#f0f4f5;color:#183345;margin:0;font:16px/1.8 'Segoe UI','Microsoft YaHei',sans-serif}main,header div,nav div{width:min(1190px,95vw);margin:auto}header{background:#143449;color:#fff;padding:34px 0 20px}strong{color:#93dbcd;letter-spacing:2px}h1{font-size:clamp(24px,4vw,38px);margin:8px 0}header p{font-size:18px;max-width:1000px}nav{position:sticky;top:0;background:white;border-bottom:1px solid #dce7ea}.links,nav div{display:flex;gap:8px 20px;flex-wrap:wrap;padding:12px 0}a,summary{color:#006c68;font-weight:600;cursor:pointer;text-decoration:none}summary{padding:10px}a:hover{text-decoration:underline}section{background:white;padding:clamp(12px,3vw,28px);margin:18px 0;border:1px solid #dae4e8;border-radius:12px;scroll-margin-top:115px}h2{font-size:23px;line-height:1.45;margin-top:0}b{color:#00776f;margin-right:16px}.scroll{overflow:auto}svg{min-width:720px;width:100%;font-size:15px}table{font-variant-numeric:tabular-nums;border-collapse:collapse;border-block:2px solid #314e60;text-align:right;white-space:nowrap;width:100%;font-size:14px}td,th{padding:7px;border-bottom:1px solid #d4e0e1}td:first-child,th:first-child{text-align:left}th,tr:hover{background:#eaf4f4}small,.note,footer{color:#4e6673}.links,.note,footer{font-size:14px}small{font-size:12px}.pos{color:#006b68}.neg{color:#a5441c}footer{padding:0 0 32px}@media print{nav,.links{display:none}table,small{font-size:8px}td,th{padding:2px}.scroll{overflow:visible}section{border:none;padding:0}svg,tr{break-inside:avoid}}
 </style><header><div><strong>HYBRID　/　TIME-G　·　PSM &amp; SMD</strong><h1>混合目标更新与源侧能力保持</h1>"""
    (DOC / "report.html").write_text(
        header
        + p("lead")
        + "</div></header><nav><div>"
        + nav
        + "</div></nav><main>"
        + p("design")
        + body
        + "<footer>开发数据已暴露 · 隔离 QUERY · 原目标正常统计缩放 · 五组互补遮挡 · 窗末发布</footer></main></html>",
        encoding="utf8",
    )


if __name__ == "__main__":
    render()
