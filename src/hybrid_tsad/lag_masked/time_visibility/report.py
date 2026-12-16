"""Render the study from published aggregates only. No private paths or web calls."""

from html import escape
from pathlib import Path
import sys
import pandas as pd
from .tables import ARMS

STYLE = """*{box-sizing:border-box}
body{background:#f3f5f4;color:#152d39;font:16px/1.72 system-ui,'Microsoft YaHei',sans-serif;margin:0}
main{max-width:1140px;margin:2rem auto 6rem;padding:0 22px}
header,section{margin:1.3rem 0;padding:2rem 3.5%;background:white;border:1px solid #dce3df;border-radius:10px}
header{background:#103645;color:white}
header p{color:#daeae9}header b{color:#8febd1}
nav{display:flex;gap:1.5em;flex-wrap:wrap;font-size:.95rem}
nav a{color:#e7faf6}
h1,h2,h3{line-height:1.35;margin:.45em 0}h1{font-size:clamp(1.7rem,4vw,2.55rem)}
h2{font-size:1.52rem}h3{margin-top:1.4rem;font-size:1.1rem}
a{color:#06655b;text-underline-offset:4px}p{max-width:59em;margin:.85em 0}
.eyebrow{color:#5ddac2;font-weight:bold;letter-spacing:.085em;font-size:.84rem}
.x{overflow:auto;margin:.7rem 0 1.25rem}
table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums;font-size:.895rem;line-height:1.35}
td,th{padding:.51rem .58rem;border-bottom:1px solid #dae3e6}
th{background:#e9f1f2;border-top:2px solid #245268;color:#24485a;text-align:right}
td:first-child,th:first-child{text-align:left}
tr:last-child td{border-bottom:1.5px solid #52757e}
tr:hover{background:#f4f7f6}
.extra,summary{font-size:.92rem;color:#446475}summary{cursor:pointer;font-weight:bold;margin:.8rem 0}
.note{background:#f3f7f6;border-left:3px solid #008672;padding:.7em 1.2em}
.neg{color:#993e13}.pos{color:#036354}
svg{min-width:660px;max-width:100%;display:block;margin:auto}code{font: .91em/1.5 Consolas,monospace;white-space:normal}
@media(max-width:660px){main{padding:0 8px}body{font-size:15px}header,section{padding:1rem}}
@media print{body{background:white;font-size:11pt}main{margin:0}header,section{color:#152d39;background:white;border:none;padding:0}header p,header b,nav a,.eyebrow{color:#152d39}h2,h3{break-after:avoid}table,svg,tr{break-inside:avoid}table{font-size:8pt}.x{overflow:visible}th,td{padding:3px}}"""


def table(df, cols, names=None, delta=(), digits=4):
    heads = names.split() if names else cols
    assert len(heads) == len(cols)
    s = (
        '<div class="x"><table><thead><tr>'
        + "".join(f"<th>{escape(k)}</th>" for k in heads)
        + "</tr></thead><tbody>"
    )
    for row in df[cols].itertuples(index=False, name=None):
        s += "<tr>"
        for name, x in zip(cols, row):
            sign = ""
            if pd.isna(x):
                t = "—"
            elif isinstance(x, float):
                if name in delta:
                    sign = "pos" if x > 0 else "neg" if x < 0 else ""
                    t = f"{x:+.{digits}f}"
                else:
                    t = f"{x:.{digits}f}"
            else:
                t = escape(str(x))
            s += f'<td class="{sign}">{t}</td>'
        s += "</tr>"
    return s + "</tbody></table></div>"


def links(*files):
    return (
        '<div class="extra">'
        + " · ".join(f'<a href="{path}">{path}</a>' for path in files)
        + "</div>"
    )


def diag(rows):
    s = [
        '<div class="x"><svg role="img" aria-label="同一训练轨迹切换同伴信息后的配平时滞 AUC" viewBox="0 0 900 225" width="900" xmlns="http://www.w3.org/2000/svg" font-size="15">'
    ]

    def xx(v):
        return 210 + (v - 0.5) * 3350

    for v in [0.5, 0.55, 0.60, 0.65]:
        x = xx(v)
        s.append(
            f'<path d="M{x} 30v180" stroke="#cedddd"/><text x="{x}" y="20" text-anchor="middle">{v:.2f}</text>'
        )
    for j, (t, u, v) in enumerate(rows):
        y = 54 + 45 * j
        a, b = xx(u), xx(v)
        s.append(
            f'<text x="0" y="{y + 5}">{t}</text><path d="M{a} {y} H{b}" stroke="#9cbbbe" stroke-width="3"/>'
        )
        for x, p, c, dx, just in [
            (a, u, "#54687a", -13, "end"),
            (b, v, "#006d61", 13, "start"),
        ]:
            s.append(
                f'<circle cx="{x}" cy="{y}" r="6" fill="{c}"/><text x="{x + dx}" y="{y + 5}" text-anchor="{just}" fill="{c}">{p:.4f}</text>'
            )
    return "".join(s) + "</svg></div>"


def controls(f):
    q = f("factorial")
    sys = q.query('level=="system"')
    src = f("source_factorial_summary").query('role=="seen" & kind=="real"')
    a = sys.set_index(["kind", "arm"]).auc
    fig = diag(
        [
            (label, a[k, u], a[k, v])
            for k, head in [("real", "真实源"), ("syn", "合成源")]
            for label, u, v in [
                (head + " · 原训练", "Normal", "Frozen"),
                (head + " · 开放训练", "Reverse", "Candidate"),
            ]
        ]
    )
    response = (
        f("response")
        .query("position=='endpoint' & kind=='real' & prior!='all'")
        .groupby(["prior", "arm"], as_index=False)[["slope", "rmse"]]
        .mean()
    )
    groups = (
        f("components")
        .query("kind=='real' and group!='all'")
        .pivot(index=["group", "arm"], columns="field", values="gLE")
        .reset_index()
    )
    d = f("intervals").query(
        "direction=='both' & task=='timing' and comparison.str.contains('-')",
        engine="python",
    )
    s = f("mechanisms")
    tests = s[s.arm.isin(ARMS) & ((s.direction == "both") | (s.task == "platform"))]
    data = tests.pivot(
        index=["kind", "level", "arm"], columns=["task", "direction"], values="auc"
    )
    data.columns = [a if a != "platform" else b for a, b in data.columns]
    view = f("views").query("kind=='real' & level=='system'").copy()
    view["stage"] = view.view.map(
        {
            i: ("单视图均值" if i < 5 else ["平均分后", "0–2 可见", "3–5 可见"][i - 5])
            for i in range(8)
        }
    )
    view = view.groupby(["stage", "arm"], sort=False, as_index=False).mean(
        numeric_only=True
    )
    layers = (
        f("pulse")
        .query("kind=='real' & level=='system'")
        .pivot_table(index=["lag", "noise"], columns="arm", values="auc")
        .reset_index()
    )
    return f"""<section id="info"><h2>01　同伴信息对跨背景排序的作用</h2>
<p>固定同一训练轨迹，灰点使用共同遮挡，绿点保留每个接收变量的原遮挡并开放其余已到达的观测。横轴为系统 AUC。真实源权重也在受控背景上测试，图中四行均不代表公开故障事件。</p>
{fig}
<p>两种真实训练状态切换推理信息分别增加 0.0612、0.0730。在同一开放信息下训练再增加 0.0170，三次均为正。反向遮住同伴后，匹配训练相对原训练只多 0.0052。合成单次训练在同一开放信息下反而低 0.0028。信息开放的作用比再训练更一致。</p>
{table(d, ["kind", "comparison", "auc", "lo", "hi"], "训练来源 配对 Δ系统AUC 背景区间下限 上限", ["auc", "lo", "hi"], 5)}
<p class="extra">每批 96 个背景，三批 × 三种滞后 × 两种噪声。先分层计算，再等权平均。95% 区间在各批按背景成组重抽 1,000 次，四格、层内配对和共享种子同步保留。训练随机性另见逐种子表。合成权重只有一个种子。</p>
<h3>触发依据</h3>
{table(f("gate"), ["kind", "seed", "delta_auc", "delta_gEL", "delta_gLE", "delta_hEL", "delta_hLE", "delta_platform", "delta_violation"], "来源 种子 Δ合并 ΔgEL ΔgLE ΔhEL ΔhLE Δ合法对干净 Δ违规对合法", list(f("gate").filter(regex="^delta")))}
<p>真实源平均增量超过预先规定的 0.005。两种配对的两个方向都上升。协调传播均分下降 0.2371，错位下降 0.2002，正常侧降得更多。合法平台对干净背景的 AUC 平均下降 0.0522，但其中一次上升至 0.9867，保留这项风险。训练决定只依据冻结检验。</p>
{links("PROTOCOL.md", "GATE.md", "gate.csv", "mechanism_seed.csv", "intervals.csv")}
</section>
<section id="pulse"><h2>02　交互与方向分别回答什么问题</h2>
<p>首字母代表发送时序，次字母代表接收时序，E 早、L 晚。合并指标比较 EL、LE 与 EE、LL。固定发送比较 gEL = EL − EE、gLE = LE − LL。固定接收比较 hEL = EL − LL、hLE = LE − EE。每一列 AUC 都跨背景计算。更换负例配对不改变原合并 AUC。</p>
<p class="note">D = (EL + LE − EE − LL)/2，Bᵣ = (EL + LL − EE − LE)/2，Aₛ = (LE + LL − EE − EL)/2。两组方向分差依次为 D ± Bᵣ 及 D ∓ Aₛ。双向同正比例分别统计 D &gt; |Bᵣ| 和 D &gt; |Aₛ|。</p>
{table(sys, ["kind", "arm", "auc", "gEL", "gLE", "hEL", "hLE", "both_g", "both_h"], "来源 模型 合并 gEL gLE hEL hLE 固发双正 固收双正")}
<p>原 Normal 的 D 已有 98.77% 为正，Interaction 为 98.71%。开放训练与推理后，D 均值从 0.0367 增至 0.08695，接收主效应从 0.0650 降至 0.0179。固定发送的两向同正从 28.38% 增至 75.41%。训练进一步改善 LE，同时 gEL 与 hEL 低于同权开放。方向不对称仍在。</p>
{table(layers, ["lag", "noise", *ARMS], "滞后 噪声 Normal Frozen Reverse Candidate")}
<details><summary>源近时任务与旧训练的区别</summary>
<p>审阅端对 15,120 行分数的四格分解已按原归档复算。下表是近时交叉的源留出任务。与上方末片脉冲的波形、强度及背景不同，双正比例不能相互替代。</p>
{table(src, ["source", "arm", "D_mean", "both_positive_sender_fixed", "both_positive_receiver_fixed", "pooled_AUC"], "记录 训练 D均值 固发双正 固收双正 合并AUC", digits=5)}
<p>旧 C 已执行过接收条件遮挡训练，4,000 步正常选权取末端。两批额外延迟系统 AUC 差为 +0.000778、−0.008988，合法平台分离增大。当前 Time 有过去预测、显式关系引导和创新读取，任务改用已归档配平四格。这两批实验不能按差值大小直接比较。</p></details>
{links("METHOD.md", "source_factorial_summary.csv", "source_factorial_by_seed.csv", "controlled_mean_effects.csv", "factorial.csv", "distribution.csv", "ledger.csv.gz", "pulse.csv")}
</section>
<section><h2>03　驱动可见时，接收预测如何改变</h2>
<p>原正常确认集上，可对齐全窗位置的分层平均可见率为 0.50269，逐视图末点为 0.53145，正确候选的末片至少一项可见为 0.70479。末点缺失时，仍有 38.37% 的视图提供部分片内信息。下表以开放前的可见状态固定分组。</p>
{table(response, ["prior", "arm", "slope", "rmse"], "原末点 模型 响应斜率 RMSE")}
<h3>LE − LL，固定发送波形</h3>
<p>两种接收脉冲末点相差约 0.91445。若预测对脉冲完全不响应，绝对项可能偏向较大的正常脉冲。实际绝对差并不等于简单幅度差。按原驱动片段全缺、部分暴露但末点缺、末点可见分别查看，原先全缺的局部绝对项从 −0.6653 变为 +0.4526，余弦项只解释其中一部分变化。</p>
{table(groups, ["group", "arm", "abs", "cosine", "score", "system_abs", "system_cosine", "system"], "原支持 模型 局部绝对 局部余弦 局部分差 系统绝对 系统余弦 系统分差", list(groups.columns[2:]))}
<details><summary>五视图平均前后及原可见视图数分层</summary>
{table(view, ["stage", "arm", "auc", "gEL", "gLE", "hEL", "hLE", "both_g", "both_h"], "归约 模型 合并 gEL gLE hEL hLE 固发双正 固收双正")}
<p>先算各视图 AUC 再平均，与先平均五个分数再算系统 AUC 是两种统计量。0–2、3–5 分层按正确驱动末点原可见视图数切分，汇总仍使用五个完整视图。</p></details>
{links("visibility.csv", "response.csv", "views.csv", "components.csv", "decomposition.csv", "real2025_views.csv.gz", "real2026_views.csv.gz", "real2027_views.csv.gz", "syn2025_views.csv.gz")}
<h3>局部与系统边界</h3>
{table(data.reset_index(), ["kind", "level", "arm", "timing", "weak", "strong", "legal", "violation"], "来源 层级 模型 配平时滞 弱变化 持续正控 合法对干净 违规对合法")}
<p>局部列以生成接收角色定位，系统评分对角色未知。原八点 ±0.35σ 的系统 AUC 仍约 0.502，32 点 ±1σ 仍约 0.515。合法平台对干净背景的 0.8213 提示正常工况仍可被分开，不能把该 AUC 当实际误报率。持续违规对合法平台上升至 0.8855。</p>
{links("controlled.csv", "mechanisms.csv", "mechanism_seed.csv")}
</section>"""


def real(f, commentary):
    main = f("main")
    dat = f("paired")
    k = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5", "fpr", "tpr"]
    labels = "AP ROC-AUC VUS-PR VUS-ROC TPR@5% FPR TPR"
    out = [
        '<section id="real"><h2>04　真实故障检测</h2>',
        commentary,
        "<p>下表固定同轴、同种子比较。每个文件先汇总有效片段，再等权平均文件或设备，最后平均三个训练种子。SMD 保留 28 台。SKAB 37 段可评分，其中 34 段、33 文件可排序。最后两列使用各模型同规则 HAI 正常阈值。TPR@5% 由评价标签插值。</p>",
    ]
    for panel, title in [("public", "公共范围"), ("query", "隔离 QUERY")]:
        order = ["Base", "Generic", *ARMS]
        frame = main[main.panel.eq(panel)].copy()
        frame["n"] = frame.arm.map({a: i for i, a in enumerate(order)})
        frame = frame.sort_values(["domain", "n"])
        frame.arm = frame.arm.replace(dict(Base="Time-Base", Generic="Time-Generic"))
        out.append("<h3>" + title + "</h3>")
        out.append(table(frame, ["domain", "arm", *k], "域 条件 " + labels))
        out.append(
            "<details><summary>同预算配对差与三次 AP 方向</summary>"
            + table(
                dat[dat.panel.eq(panel)],
                ["domain", "comparison", "AP_wins", *k],
                "域 配对 AP胜 " + labels,
                k,
                5,
            )
            + "</details>"
        )
    delta = f("ap_intervals").query("seed=='mean' & statistic=='Candidate-Normal'")
    out.append("<h3>相对原 Normal 的完整方案差值</h3>")
    frame = dat[dat.comparison.eq("Candidate-Normal")].merge(
        delta.drop(columns="AP"), on=["domain", "panel"]
    )
    out.append(
        table(
            frame,
            [
                "panel",
                "domain",
                "AP_2025",
                "AP_2026",
                "AP_2027",
                "AP",
                "AP_std",
                "lo",
                "hi",
            ],
            "范围 域 重复一 重复二 重复三 ΔAP 样本SD 区间下限 上限",
            ["AP_2025", "AP_2026", "AP_2027", "AP", "lo", "hi"],
            5,
        )
    )
    out.append(
        '<p class="extra">区间来自同一段内的 2,000 次时间块配对重抽样，稀疏段保留原值。三次重复按年份顺序。样本标准差描述训练波动。PSM 和 SMD 共 29 个 QUERY 范围均与相应公共范围重叠。复用同一权重与分数，两组结果不作独立重复，未加入混合目标更新。SKAB 所有可排序段均因稀疏固定，不给出块区间。</p>'
    )
    out.append(
        links(
            "main.csv",
            "by_seed.csv",
            "paired.csv",
            "effects.csv",
            "historical_differences.csv",
            "metrics.csv",
            "ap_intervals.csv",
            "blocks.csv",
            "segments.csv",
        )
    )
    out.append("</section>")
    return "".join(out)


def behavior(f, commentary):
    spread = f("device_summary").query("metric=='AP'")
    ev = f("event_summary").query("duration=='all' & comparison=='Candidate-Normal'")
    risk = f("risk").query(
        "arm in ['Normal','Candidate'] and group in ['clean','event']"
    )
    a = risk.pivot(
        index=["panel", "domain", "arm"],
        columns="group",
        values=["joint_mse", "gain_mse", "official"],
    )
    a.columns = ["_".join(c) for c in a.columns]
    psm = (
        f("events")
        .query("domain=='PSM' and comparison=='Candidate-Normal'")
        .sort_values("length", ascending=False)
        .drop_duplicates("panel")
    )
    d = f("devices").query("comparison=='Candidate-Normal'")
    dev = d.pivot(index="file", columns="panel", values=["AP", "AP_wins"])
    dev.columns = ["_".join(c) for c in dev.columns]
    reading = f("reading_means").query("arm in ['Normal','Candidate']")
    return f"""<section id="events"><h2>05　读取、事件和设备差异</h2>
{commentary}
<h3>联合预测误差与相对自身路径的误差减少</h3>
{table(a.reset_index(), ["panel", "domain", "arm", "joint_mse_clean", "joint_mse_event", "gain_mse_clean", "gain_mse_event", "official_clean", "official_event"], "范围 域 条件 净窗MSE 事件MSE 净窗减少 事件减少 净窗分数 事件分数")}
<p>净窗要求 192 点均无事件，事件按末点标签判定。SKAB 两段无净窗，净窗误差覆盖 32 文件，事件误差和排名覆盖 33 文件。减少量等于同权关闭读取后的 MSE 减去完整 MSE。事件侧为正意味着异常也重构得更好，需结合排名解释。系统事件没有逐变量故障真值。</p>
<details><summary>同权纯残差路径与部署 AP</summary>
{table(reading, ["panel", "domain", "arm", "own_AP", "joint_AP", "read_AP", "order_gap", "cosine_gap", "AP"], "范围 域 条件 自身 联合 读取差 归约次序 余弦差 正式AP", ["read_AP", "order_gap", "cosine_gap"])}
<p>同权 own 与 joint 对五次预测先平均再取绝对差。正式分数逐次取绝对值并加末片余弦偏离。上表按顺序逐项替换得到 AP 差，具有路径依赖。own 与独立训练的 Own-G 权重不同。</p></details>
<h3>候选相对原 Normal 的事件百分秩</h3>
{table(ev, ["domain", "panel", "events", "up", "down", "tie", "delta_rank", "delta_rank_by_length", "event_side", "normal_side"], "域 范围 事件 上升 下降 持平 事件等权 按长度 事件侧 正常侧", ["delta_rank", "delta_rank_by_length", "event_side", "normal_side"], 5)}
<p>秩以同段阴性末点为参考，平分并列。事件侧与正常侧分摊两种替换顺序的变化。以下单列 PSM 各轴最长事件，起止为原记录的左闭右开索引。</p>
{table(psm, ["panel", "start", "stop", "length", "ref_rank", "new_rank", "delta_rank", "delta_joint_mse", "delta_value"], "范围 开始 结束 长度 原秩 候选秩 Δ秩 Δ联合MSE Δ均分", ["delta_rank", "delta_joint_mse", "delta_value"], 5)}
<h3>设备与文件的 AP 差异</h3>
{table(spread[spread.comparison.isin(["Candidate-Normal", "Frozen-Normal", "Candidate-Frozen"])], ["panel", "domain", "comparison", "mean", "median", "wins", "losses", "all_up", "top3"], "范围 域 配对 均差 中位 胜 负 三次全胜 前三份额", ["mean", "median"], 5)}
<p class="extra">按三次平均差值统计胜负，前三份额的分母只计正增量。SKAB 的统计单位为文件。</p>
<details><summary>SMD 全 28 台设备的完整方案 AP 差及胜出次数</summary>
{table(dev.reset_index(), ["file", "AP_public", "AP_wins_public", "AP_query", "AP_wins_query"], "设备 公共差 公共胜 QUERY差 QUERY胜", ["AP_public", "AP_query"], 5)}</details>
{links("devices.csv", "device_seed.csv", "skab_files.csv", "events.csv", "event_summary.csv", "events_seed.csv", "reading_means.csv", "risk.csv", "risk_counts.csv", "normal.csv")}
</section>"""


def render(root):
    def f(name):
        return pd.read_csv(root / (name + ".csv"), float_precision="round_trip")

    def note(name):
        t = (
            (root / "README.md")
            .read_text(encoding="utf-8")
            .split("<!-- " + name + " -->")[1]
        )
        return "".join(
            "<p>" + escape(x.strip()) + "</p>" for x in t.strip().split("\n\n")
        )

    raw = f("cost")
    perf = raw.groupby("arm", as_index=False).agg(
        windows=("windows", "sum"),
        seconds=("seconds", "sum"),
        peak=("peak_bytes", "max"),
        error=("check_error", "max"),
    )
    perf["speed"] = perf.windows / perf.seconds
    perf["peak"] = perf.peak / 2**20
    checks = pd.concat([f("checks"), f("trained_checks")])
    text = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Time 遮挡信息复验 · 同伴观测与动态异常</title><style>{STYLE}</style>
<main><header><div class="eyebrow">TIME　 /　 接收变量条件遮挡复验　 /　 2026.12.16</div>
<h1>同伴观测如何改变异常判别</h1>
{note("lead")}
<nav><a href="#info">信息干预</a><a href="#pulse">双向机制</a><a href="#real">真实检测</a><a href="#events">设备与事件</a><a href="#index">复现</a></nav></header>
<section><h2>一个信息接口，四个比较条件</h2>
<p>每个接收变量仍只见自身原有的 6/12 个片段。开放时，其他变量在已经到达的 192 点内可见。接收端的前 160 点可见创新与完整同伴创新做对齐统计，所有自身 K/V 从每个滞后排除。五组互补遮挡、通道均值、绝对偏差加末片余弦偏离及窗末发布均沿用原实现。</p>
<div class="x"><table><tr><th>同一 Time-Base 起点</th><th>推理时共同遮挡</th><th>推理时开放同伴</th></tr><tr><td>旧 Normal 正常续训</td><td>Normal · 原银行</td><td>Frozen · 冻结信息干预</td></tr><tr><td>同伴开放正常续训</td><td>Reverse · 反向诊断</td><td>Candidate · 完整方案</td></tr></table></div>
<p>每个端点空 AdamW 起步，2,000 步固定末端，只用原正常目标。Time-Generic 用于一般性能定位，未参与新增续训。real 指真实正常源训练的三个种子，syn 单列合成训练。受控脉冲没有充当真实故障标签。现有面板均有开发暴露。</p></section>
{controls(f)}
{real(f, note("public"))}
{behavior(f, note("behavior"))}
<section id="index"><h2>06　成本、核验和复现</h2>
<p>四张 A40 并行完成四个端点，合计训练 {f("training").seconds.sum() / 60:.2f} GPU 分钟。公共与 QUERY 使用边界并集。下表分别汇总各条件三个真实源模型的分片耗时，旧 Normal 为历史计时。吞吐包含末片优化、批量 96 和抽查，未计图捕获与输入准备，不能作为在线单窗时延。</p>
{table(perf, ["arm", "windows", "seconds", "speed", "peak"], "条件 窗数 累计秒 窗每秒 分配峰值MiB", digits=2)}
<p>逐接收直算对缓存实现共 {len(checks)} 组检查，预测最大差 {checks.pred.max():.2g}，损失差 {checks.loss.max():.2g}，参数梯度最大绝对差 {checks.grad.max():.2g}，改变隐藏真值的本通道预测最大差 {checks.hidden.max():.2g}。原受控银行最大回放差 {f("frozen").error.max():.3g}。独立 CPU 入口与 GPU 完整前向最大分差 {f("cpu_replay").error.max():.3g}。</p>
{links("README.md", "PROTOCOL.md", "METHOD.md", "REPRODUCTION.md", "inputs.csv", "checks.csv", "trained_checks.csv", "training.csv", "curves.csv", "cpu_replay.csv", "frozen.csv", "trained.csv", "scores.csv", "cost.csv", "cost_task.csv")}
</section></main></html>"""
    (root / "report.html").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
