"""Build the self-contained Chinese study from the paired numerical export."""

from html import escape
import numpy as np
from .time_selective_tables import DOC, get, MET, STAGES
from .time_balance_report import stat, diff, fmt, NAMES
from .generic_report import table, links

DOMAINS = ("PSM", "SMD")
U = ["S", "U0", "U1", "U3", "U4"]
CSS = """
*{box-sizing:border-box}body{margin:0;background:#f4f5f2;color:#112d38;font:16px/1.85 system-ui,"Microsoft YaHei",sans-serif}
header{background:#0c3340;color:white}main,header>div,nav>div{max-width:1220px;padding:0 4%;margin:auto}
header>div{padding-block:38px}h1{font-size:clamp(27px,4vw,45px);line-height:1.3;letter-spacing:.02em;margin:12px 0}
header p{max-width:900px;font-size:18px;line-height:1.8;margin-bottom:0}.over{letter-spacing:.17em;color:#82e4c6;font-size:14px;font-weight:700}
nav{position:sticky;top:0;background:white;z-index:1;border-bottom:1px solid #d1dbdb}
nav>div,.links{display:flex;flex-wrap:wrap;gap:4px 22px;padding-block:9px}a{color:#006862;text-decoration:none;font-weight:600}a:hover{text-decoration:underline}
section{scroll-margin-top:85px;margin:32px auto;padding:0 0 24px;border-bottom:1px solid #d1dbdb}h2{font-size:25px;line-height:1.5;margin-bottom:8px}h2 span{color:#00786c;font:700 22px monospace;margin-right:12px}
h3{margin:22px 0 4px}p{margin:10px 0 16px}main p{max-width:960px}
.scroll{overflow:auto;background:white}table{font-size:14px;line-height:1.6;font-variant-numeric:tabular-nums;border-collapse:collapse;white-space:nowrap;width:100%;border-block:2px solid #295968}th,td{text-align:right;padding:7px 11px}
th{text-align:right;border-bottom:1px solid #94a7ab;background:#eaf1f0}td:first-child,th:first-child{text-align:left}
td{border-bottom:1px solid #e5e9ea}tr:hover td{background:#eff9ff}td small{font-size:11px;color:#516772}
.note{font-size:13px;color:#455c67;line-height:1.6}.pos{color:#00685f}.neg{color:#aa4524}
.links{font-size:14px}svg{display:block;width:100%;height:auto;min-width:790px}svg text{font-family:system-ui,"Microsoft YaHei",sans-serif;font-size:14px;fill:#143444}
details{margin:14px 0}summary{font-weight:600;color:#006862;cursor:pointer;padding:6px 0}
.call{border-left:4px solid #118c78;padding:14px 20px;background:#e1efeb}footer{font-size:13px;padding-bottom:36px}
@media print{nav{display:none}body{background:white;font-size:11pt}header{color:#112d38;background:white}tr,svg,h2,h3{break-inside:avoid}h3,h2{break-after:avoid}.scroll{overflow:visible}table,td small{font-size:8pt}td,th{padding:3px}svg{min-width:0}}
"""


def pack(title, content):
    return "<details><summary>" + title + "</summary>" + content + "</details>"


def pct(x):
    return f"{x:.2%}"


def chart():
    a = get("effects")
    parts = [
        '<div class="scroll"><svg viewBox="0 0 1050 252" role="img" aria-label="U4 每次训练相对各参照的 AP 差">'
    ]
    bound = max(0.005, np.ceil(a.AP.abs().max() * 200) / 200)
    for i, d in enumerate(DOMAINS):
        mid = 295 + i * 515
        parts.append(
            f'<text x="{mid}" y="23" text-anchor="middle" font-weight="700">{d}　U4 相对各参照的 AP 差</text>'
        )
        for v in [-1, -0.5, 0, 0.5, 1]:
            x = mid + v * 180
            color = "#1f4c57" if v == 0 else "#e1e9eb"
            parts.append(
                f'<path d="M{x} 35v181" stroke="{color}"/><text x="{x}" y="237" text-anchor="middle">{v * bound:+.4f}</text>'
            )
        for j, k in enumerate(["S", "U0", "U1", "U3"]):
            g = a[(a.domain == d) & (a.pair == "U4-" + k)].sort_values("seed")
            y = 56 + j * 46
            parts.append(
                f'<text x="{mid - 270}" y="{y + 5}">U4 − {k}</text><path d="M{mid},{y}h{g.AP.mean() * 180 / bound}" stroke="#b3cdd2" stroke-width="14"/>'
            )
            for t, val in enumerate(g.AP):
                color = ["#1663a9", "#b24f16", "#884a91"][t]
                parts.append(
                    f'<circle cx="{mid + val * 180 / bound}" cy="{y + 9 * (t - 1)}" r="4.6" fill="{color}"/>'
                )
    return (
        "".join(parts)
        + '</svg></div><p class="note">蓝、橙、紫点分别为 2025、2026、2027，横条为训练均值。向右表示 U4 的 AP 较高。两域共用横轴。</p>'
    )


def detection():
    a = get("main").set_index(["domain", "stage"])
    m = table(
        ["域", "状态", *NAMES],
        [[d, k, *[stat(a.loc[d, k], c) for c in MET]] for d in DOMAINS for k in STAGES],
        "独立 QUERY，均值 ± 训练种子样本标准差。PSM 64,629 点，SMD 439,946 点，先按设备计算再等权。经验 ROC 上的 5% 位置经插值取得。",
    )
    t = table(
        ["域", "状态", "实际 FPR", "实际 TPR", "全窗正常 FPR", "经验 TPR@5%"],
        [
            [
                d,
                k,
                *[
                    pct(a.loc[(d, k), c + "_mean"])
                    for c in ["fpr", "tpr", "clean_fpr", "tpr5"]
                ],
            ]
            for d in DOMAINS
            for k in STAGES
        ],
        "各模型在 HAI 正常校准的 510 窗中取第 486 个次序统计量，严格超出记报警。实际 FPR 的分母为正常末点，全窗正常还要求整段 192 点无异常。",
    )
    return m, t


def reliability():
    a = get("weight_groups_macro").groupby(["domain", "group"]).mean(numeric_only=True)
    groups = {
        "all": "全部曝光",
        "normal": "全窗正常",
        "overlap": "含异常",
        "endpoint": "异常末点",
        "unique_normal": "正常去重",
        "unique_overlap": "含异常去重",
        "energy_low": "正常 · 低能量",
        "energy_high": "正常 · 高能量",
        "motion_low": "正常 · 平缓",
        "motion_mid": "正常 · 中等变化",
        "motion_high": "正常 · 剧烈变化",
        "joint2_low": "正常 · 易预测",
        "joint2_high": "正常 · 难预测",
        "overlap_hard": "含异常 · 难预测",
    }
    out = table(
        [
            "域",
            "窗口",
            "设备数",
            "自身",
            "关系",
            "稳定",
            "平均权重",
            "P05",
            "P50",
            "P95",
        ],
        [
            [
                d,
                v,
                int(a.loc[d, k].tasks),
                *[
                    fmt(a.loc[(d, k), c], 3)
                    for c in ["self_r", "cross_r", "view_r", "w", "w05", "w50", "w95"]
                ],
            ]
            for d in DOMAINS
            for k, v in groups.items()
            if (d, k) in a.index
        ],
        "按设备、种子分别计算，再对有数据的设备等权。P05、P50、P95 也按此规则平均。分层切点为同设备正常窗口的第 25 和 75 百分位。工况用一阶差分平方均值分层，无法据此辨认真实工艺状态。",
    )
    b = (
        get("weight_separation_macro")
        .groupby(["domain", "subset"])
        .mean(numeric_only=True)
    )
    sep = table(
        [
            "域",
            "范围",
            "可比设备",
            "正常误差 ρ",
            "自身",
            "关系",
            "稳定",
            "综合",
            "同层·自身",
            "同层·关系",
            "同层·稳定",
            "同层·综合",
        ],
        [
            [
                d,
                {"all": "全部", "hard": "高误差"}[k],
                fmt(r.estimable, 1),
                fmt(r.joint2_rho, 3),
                *[
                    fmt(r[c], 3)
                    for c in [
                        "self_r",
                        "cross_r",
                        "view_r",
                        "w",
                        "matched_self_r",
                        "matched_cross_r",
                        "matched_view_r",
                        "matched_w",
                    ]
                ],
            ]
            for (d, k), r in b.iterrows()
        ],
        "ρ 为权重与 S 正常联合 MSE 的 Spearman 相关。其余为低可靠性识别含异常足迹的 AUC。按各设备正常 MSE 每 5 个百分位分组，组内有两类样本才计入同误差比较，按配对数加权。报告每种子平均可比设备数，重叠窗口没有独立样本的含义。",
    )
    matched = get("weight_matched").groupby("domain").mean(numeric_only=True)
    m = table(
        [
            "域",
            "设备数",
            "正常窗",
            "含异常窗",
            "正常权重",
            "含异常权重",
            "高误差正常",
            "高误差含异常",
        ],
        [
            [
                d,
                int(r.tasks),
                int(r.normal_count),
                int(r.overlap_count),
                *[
                    fmt(r[c], 4)
                    for c in ["normal", "overlap", "joint2_high", "overlap_hard"]
                ],
            ]
            for d, r in matched.iterrows()
        ],
        "本小表限定到同一设备同时存在正常与含异常训练窗口，计数按每种子的曝光总次数，权重按设备等权。高误差组使用同一设备正常误差的上四分位切点。",
    )
    return m + pack("展开完整工况、难度和权重分布", out), sep


def behavior():
    v = get("main").set_index(["domain", "stage"])
    s = get("source_summary").set_index(["domain", "stage"])
    return table(
        [
            "域",
            "状态",
            "正常 own",
            "正常 joint",
            "正常 G",
            "事件 own",
            "事件 joint",
            "事件 G",
            "读取 ΔAP",
            "源损失",
            "编辑 AUC",
        ],
        [
            [
                d,
                k,
                *[
                    fmt(v.loc[(d, k), c + "_mean"], 4)
                    for c in [
                        "clean_own2",
                        "clean_joint2",
                        "clean_G",
                        "event_own2",
                        "event_joint2",
                        "event_G",
                        "read_AP",
                    ]
                ],
                fmt(s.loc[d, k].loss_mean, 4),
                fmt(s.loc[d, k].proxy_auc_mean, 4),
            ]
            for d in DOMAINS
            for k in U
        ],
        "误差取五组平均预测与末点观测的均方差。G = own MSE − joint MSE。读取 ΔAP 比较同权 own/joint 纯残差，正式评分还含嵌入项且归约顺序不同。SMD 的 MSE 均值易受极端设备影响。源损失来自正常 SELECT，编辑 AUC 衡量留出代理判别。",
    )


def gradients():
    a = get("gradient_means")
    return table(
        [
            "域",
            "状态",
            "最大窗原份额",
            "加权后最大份额",
            "高能量两机",
            "目标梯度范数",
            "AdamW 相对位移",
        ],
        [
            [
                r.domain,
                r.stage,
                pct(r.max_raw_share),
                pct(r.max_share),
                pct(r.high_pair) if r.domain == "SMD" else "—",
                fmt(r.target, 3),
                pct(r.relative),
            ]
            for r in a.itertuples()
        ],
        "各取 0、100、1,000、1,995 步后的下一批，先算目标梯度范数占同批各窗范数之和的比例，再跨批和种子平均。高能量两机为 machine-3-4 与 machine-2-3。最后一列在同一 AdamW 状态、同源项下计算有无目标梯度造成的单步参数差，除以有目标更新的步长。",
    )


def devices():
    a = get("SMD")
    b = get("cohorts")
    c = get("spread")
    g = table(
        [
            "SMD 分组",
            "台数",
            "正常权重",
            "含异常权重",
            "S",
            "U0",
            "U3",
            "U4",
            "Δ 对 U0",
            "Δ 对 S",
            "超过 S",
        ],
        [
            [
                {
                    "benefited": "原受益",
                    "harmed": "原受损",
                    "high_energy": "高能量",
                    "priority": "指定受损",
                }[r.group],
                r.n,
                fmt(r.w_normal, 3),
                fmt(r.w_overlap, 3),
                *[fmt(r[k]) for k in ["S", "U0", "U3", "U4"]],
                diff(r.U4 - r.U0),
                diff(r.U4 - r.S),
                int(r.above_S),
            ]
            for _, r in b.iterrows()
        ],
        "按三次平均 U0−S 的 AP 符号分组，指定三台和高能量两台为重叠子组，分组只用于解释。",
    )
    h = table(
        [
            "比较",
            "平均差",
            "中位差",
            "胜 / 平 / 负",
            "前三台正收益占比",
            "贡献最大的设备",
        ],
        [
            [
                r.pair,
                diff(r["mean"]),
                diff(r["median"]),
                f"{int(r.wins)} / {int(r.ties)} / {int(r.losses)}",
                pct(r.top3),
                r.top,
            ]
            for _, r in c[(c.seed == "avg") & (c.metric == "AP")].iterrows()
        ],
        "逐机先取三次配对平均，再统计分布。集中度以全部正增量为分母。",
    )
    t = table(
        [
            "设备",
            "平均权重",
            "S",
            "U0",
            "U1",
            "U3",
            "U4",
            "对 U0",
            "对 U3",
            "对 S",
            "胜 U0 次数",
        ],
        [
            [
                r.task,
                fmt(r.w_all, 3),
                *[fmt(r[k]) for k in U],
                *[diff(r["U4-" + k]) for k in ["U0", "U3", "S"]],
                int(r.wins_U0),
            ]
            for _, r in a.sort_values("U4-U0").iterrows()
        ],
        "按 U4−U0 升序，所有 AP 都使用相同 QUERY。",
    )
    subset = a[
        a.task.isin(
            ["machine-3-4", "machine-2-3", "machine-3-10", "machine-3-6", "machine-2-5"]
        )
    ]
    t1 = table(
        [
            "设备",
            "平均权重",
            "正常权重",
            "高能量正常权重",
            "AP 对 U0",
            "AP 对 U3",
            "AP 对 S",
        ],
        [
            [
                r.task,
                fmt(r.w_all, 3),
                fmt(r.w_normal, 3),
                fmt(r.w_energy_high, 3),
                *[diff(r["U4-" + k]) for k in ["U0", "U3", "S"]],
            ]
            for _, r in subset.iterrows()
        ],
    )
    return g + h + t1 + pack("展开全部 28 台设备", t)


def episodes():
    p = get("PSM")

    def show(df):
        return table(
            [
                "起点",
                "长度",
                "权重 P05",
                "平均权重",
                "P95",
                "S",
                "U0",
                "U1",
                "U3",
                "U4",
                "对 U0",
                "对 S",
            ],
            [
                [
                    int(r.start),
                    int(r.length),
                    fmt(r.w05, 3),
                    fmt(r.w, 3),
                    fmt(r.w95, 3),
                    *[fmt(r[k], 4) for k in U],
                    diff(r["U4-U0"], 4),
                    diff(r["U4-S"], 4),
                ]
                for _, r in df.iterrows()
            ],
            "按长度降序。每段按异常末点分数在同模型正常末点中的百分秩取均值。QUERY 权重在训练结束后计算，仅供反向检查。",
        )

    return show(p.head(5)) + pack("展开其余 45 个事件", show(p.iloc[5:]))


def distribution():
    a = get("weight_hist")
    a["fraction"] = a["count"] / a.groupby(["domain", "task", "seed", "group"])[
        "count"
    ].transform("sum")
    g = a.groupby(["domain", "group", "lower"]).fraction.mean()
    out = [
        '<div class="scroll"><svg viewBox="0 0 1060 265" role="img" aria-label="正常与含异常训练窗口的可靠性分布">'
    ]
    colors = ["#037b76", "#bc542e"]
    for i, d in enumerate(DOMAINS):
        x = i * 525 + 58
        out.append(f'<text x="{x}" y="24" font-weight="700">{d}</text>')
        for j, label in enumerate(["全窗正常", "足迹含异常"]):
            out.append(
                f'<circle cx="{x + 180 + j * 118}" cy="19" r="5" fill="{colors[j]}"/><text x="{x + 190 + j * 118}" y="24">{label}</text>'
            )
        limit = np.ceil(g[d].max() * 10) / 10
        for val in (0, 0.5, 1):
            y = 218 - 160 * val
            out.append(
                f'<text x="{x - 7}" y="{y + 5}" text-anchor="end">{val * limit:.0%}</text><path d="M{x} {y}h432" stroke="#c1d3d5"/>'
            )
        for j, k in enumerate(["normal", "overlap"]):
            for ix, v in enumerate(g[d, k].to_numpy()):
                h = 160 * v / limit
                out.append(
                    f'<rect x="{x + ix * 27 + j * 11 + 2}" y="{218 - h}" width="10" height="{h}" fill="{colors[j]}"/>'
                )
        for j in range(9):
            out.append(
                f'<text x="{x + j * 54}" y="242" text-anchor="middle">{0.2 + j * 0.1:.1f}</text>'
            )
    return (
        "".join(out)
        + '</svg></div><p class="note">横轴为权重，每档宽 0.05。纵轴为同类曝光中该档的比例，两个域分别定标。每台设备、每种子内先归一，再等权平均。</p>'
    )


def render():
    text = dict(
        s.split("=", 1)
        for s in (DOC / "findings.txt").read_text(encoding="utf8").splitlines()
        if s.strip()
    )

    def para(k):
        return "<p>" + escape(text[k]) + "</p>"

    m, t = detection()
    w, b = reliability()
    title = "目标窗口可靠性与混合无标签适配"
    sections = [
        (
            "排序",
            "窗口选择能否改善独立检测？",
            para("ranking") + chart() + m + evidence_links(),
        ),
        (
            "权重",
            "哪些窗口得到了更高权重？",
            para("rule")
            + distribution()
            + para("normal")
            + w
            + para("separation")
            + b
            + links(
                {
                    "weight_groups.csv": "逐机分布",
                    "weight_separation.csv": "分量辨识",
                    "weight_error_bins.csv": "条件配对",
                    "adapt_events.csv": "适配期事件",
                }
            ),
        ),
        (
            "更新",
            "权重如何改变实际参数更新？",
            para("gradient")
            + gradients()
            + para("risk")
            + behavior()
            + links(
                {
                    "gradients.csv": "梯度及单步参数差",
                    "window_shares.csv": "窗口份额",
                    "risk.csv": "行为分解",
                    "source_summary.csv": "源侧留出",
                }
            ),
        ),
        (
            "事件",
            "PSM 长事件得到保护了吗？",
            para("psm")
            + episodes()
            + links(
                {
                    "PSM.csv": "50 个事件",
                    "PSM_post.csv": "事后权重",
                    "event_pairs.csv": "事件侧与正常侧",
                }
            ),
        ),
        (
            "设备",
            "SMD 的收益和损失落在哪些设备？",
            para("smd")
            + devices()
            + links(
                {
                    "SMD.csv": "28 台 AP",
                    "device_pairs.csv": "逐种子差",
                    "device_means.csv": "设备统计",
                    "spread.csv": "集中度",
                }
            ),
        ),
        ("告警", "实际误报和检出怎样变化？", para("alerts") + t),
        (
            "取舍",
            "保留什么更新规则？",
            '<p class="call">'
            + escape(text["decision"])
            + "</p>"
            + para("cost")
            + para("scope")
            + links(
                {
                    "PROTOCOL.md": "方法与口径",
                    "REPRODUCTION.md": "复现与推理",
                    "weights.json": "权重身份",
                    "training.json": "训练配置",
                    "inference.json": "权重预计算",
                    "banks.csv": "新增评分索引",
                }
            ),
        ),
    ]
    nav = "".join(f'<a href="#s{i}">{v[0]}</a>' for i, v in enumerate(sections, 1))
    body = "".join(
        f'<section id="s{i}"><h2><span>{i:02}</span>{h}</h2>{v}</section>'
        for i, (_, h, v) in enumerate(sections, 1)
    )
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{CSS}</style></head>
<body><header><div><div class="over">TIME-G　/　PSM &amp; SMD　/　独立 QUERY</div><h1>{title}</h1>{para("lead")}</div></header><nav><div>{nav}</div></nav>
<main>{para("design")}{body}<footer>历史开发域 · 目标正常统计缩放 · 原五组互补遮挡 · 窗末发布</footer></main></body></html>"""
    (DOC / "report.html").write_text(page, encoding="utf8")


def evidence_links():
    b = get("paired").set_index(["domain", "pair"])
    eff = get("effects").set_index(["domain", "pair", "seed"])
    e = table(
        [
            "域",
            "比较",
            "AP 均值 ± s",
            "2025",
            "2026",
            "2027",
            "ROC-AUC",
            "VUS-PR",
            "VUS-ROC",
            "TPR@5%",
        ],
        [
            [
                d,
                k,
                stat(r, "AP", True),
                *[diff(eff.loc[d, k, s].AP) for s in (2025, 2026, 2027)],
                *[diff(r[c + "_mean"]) for c in MET[1:]],
            ]
            for (d, k), r in b.iterrows()
        ],
        "U4 与 S 的源计划和源系数相同。U2、U3 加大源权重，与它们的差值包含整套更新方案的差别。",
    )
    return e + links(
        {
            "all_tasks.csv": "所有绝对值",
            "by_seed.csv": "逐次结果",
            "effects.csv": "逐次差",
            "paired.csv": "差值统计",
        }
    )


if __name__ == "__main__":
    render()
