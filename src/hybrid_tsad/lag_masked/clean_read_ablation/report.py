"""Chinese study report and a publication-oriented benchmark matrix."""

from html import escape
from pathlib import Path
import sys
from ..visibility_generic.tables import read
from ..time_visibility.report import STYLE, table, links
from .external import M, CATCH
from .design import PAIRS


def forest(df):
    """Intervals use the same weighted events and normal blocks for both methods."""

    def pos(x):
        return 372 + float(x) * 215 / max(
            df[["lo", "hi", "AP_2025", "AP_2026", "AP_2027"]].abs().max().max(), 0.0001
        )

    lines = [
        '<div class="x"><svg viewBox="0 0 890 262" role="img" aria-label="AP 配对差、逐种子点及事件区间，右侧支持受扰训练"><g fill="#163641" font-size="15"><text x="14" y="21">公开数据</text><text x="159" y="21">← 干净输入</text><text x="367" y="21">0</text><text x="485" y="21">受扰输入 →</text><text x="618" y="21">平均 ΔAP 与 95% 配对区间</text><path stroke="#789098" stroke-dasharray="4 4" d="M372 26v195"/>'
    ]
    for j, r in enumerate(df.itertuples()):
        y = 56 + 46 * j
        interval = "稀疏段固定"
        bar = ""
        if r.lo == r.lo and r.hi == r.hi:
            interval = f"[{r.lo:+.5f}, {r.hi:+.5f}]"
            bar = f'<path stroke="#376576" stroke-width="3" d="M{pos(r.lo)} {y}H{pos(r.hi)}"/>'
        lines.append(
            f'<text x="14" y="{y + 4}">{escape(r.domain)}</text>{bar}<circle cx="{pos(r.AP)}" cy="{y}" r="5.5" fill="#00675e"/><text x="618" y="{y + 4}">{r.AP:+.5f} {interval}</text>'
        )
        for k in range(3):
            lines.append(
                f'<circle cx="{pos(getattr(r, "AP_" + str(2025 + k)))}" cy="{y - 10}" r="3.5" stroke="#fff" fill="#ae591f"/>'
            )
    return (
        "".join(lines)
        + '</g><text x="14" y="248" font-size="14" fill="#36525d">棕点为三个训练种子，绿色为平均差。区间固定设备与训练种子，重加权事件及正常时间块。</text></svg></div>'
    )


def benchmark(root, data):
    source = [
        "# Detection on common public endpoints",
        "",
        "The four numbers in each cell are AP, ROC-AUC, VUS-PR and VUS-ROC. Higher is better. File and device means precede averages over training repetitions. Training access and score release differ. See [full registry](external.csv), [time indices](axes.csv) and [bank references](external_registry.csv).",
    ]
    for axis in ["Public", CATCH]:
        source += [
            "",
            f"## {axis}",
            "",
            "|Method|Access|Initialization|PSM|SWaT|SMD|",
            "|---|---|---|---:|---:|---:|",
        ]
        sub = data[(data.axis == axis) & (data.domain != "SKAB")]
        for k, g in sub.groupby(["method", "setting", "initialization"]):
            assert len(g) == 3
            scores = [
                " / ".join(f"{v:.5f}" for v in g.set_index("domain").loc[d, M])
                for d in ("PSM", "SWaT", "SMD")
            ]
            source.append("|" + "|".join([*k, *scores]) + "|")
    source += [
        "",
        "## SKAB",
        "",
        "|Method|AP|ROC-AUC|VUS-PR|VUS-ROC|",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in data[data.domain == "SKAB"].iterrows():
        source.append("|" + r.method + "|" + "|".join(f"{r[k]:.5f}" for k in M) + "|")
    source += [
        "",
        "The restricted panel removes 1,344 SWaT endpoints. Both panels cover 28 SMD machines. The SKAB panel includes 34 eligible segments from 33 files. The native CATCH, LEFT, DADA, TimeRCD and Anomaly Transformer scores can depend on observations later in a block. Time-G is the common-mask parent. DN-Read and Clean-Read share its initialization and open-peer interface. Only their comparison isolates the auxiliary input.",
    ]
    (root / "BENCHMARK.md").write_bytes(("\n".join(source) + "\n").encode())


def render(root):
    def f(name):
        return read(root, name)

    text = (root / "ANALYSIS.md").read_text(encoding="utf8")

    def note(k):
        _, mark, v = text.partition("<!-- " + k + " -->")
        assert mark, k
        return "".join(
            "<p>" + escape(t) + "</p>" for t in v.split("<!--")[0].strip().split("\n\n")
        )

    def tab(df, c, h, sign="", n=5):
        return table(df, c.split(), h, sign.split(), n)

    main = f("main")
    pair = f("primary")
    key = "-".join(PAIRS[0])
    core = pair[pair.comparison == key]
    metrics = "AP ROC_AUC VUS_PR VUS_ROC tpr5 fpr tpr"
    names = "AP ROC-AUC VUS-PR VUS-ROC TPR₅ 实际FPR 实际TPR"
    ext = f("external")
    benchmark(root, ext)

    def comparison(df):
        return tab(
            df,
            "domain method setting initialization runs "
            + " ".join(M)
            + " availability_type",
            "域 方法 条件 初始化 份数 AP ROC-AUC VUS-PR VUS-ROC 发布时间",
        )

    ext["availability_type"] = ext.method.map(
        {
            a: "整块末"
            for a in ["CATCH", "LEFT", "TimeRCD", "DADA", "Anomaly Transformer"]
        }
        | {"PCA": "逐点"}
    ).fillna("窗末")
    others = "".join(
        f"<details><summary>{dom} · {ax}</summary>" + comparison(g) + "</details>"
        for (ax, dom), g in ext.groupby(["axis", "domain"])
    )

    def wide(task):
        x = f("mechanism")
        return (
            x[x.task == task]
            .pivot(index=["level", "arm"], columns="direction", values="auc")
            .reset_index()
        )

    dev = f("device_summary").query("metric=='AP' & comparison==@key")
    sel = (
        f("holdout")
        .pivot(index=["domain", "input", "group"], columns="arm", values="mse")
        .reset_index()
    )
    sel["delta"] = sel["DN-Read"] - sel["Clean-Read"]
    event = f("event_summary").query("comparison==@key & duration=='all'")
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clean-Read ｜ 去噪输入的独立贡献</title>
<style>{STYLE}p,a,summary{{overflow-wrap:anywhere}}.x{{max-height:40rem}}thead th{{position:sticky;top:0}}details{{margin:.9rem 0}}@media print{{.x{{max-height:none}}}}</style>
<main><header><div class="eyebrow">DN-READ　/　源训练匹配消融　·　三个种子</div>
<h1>受扰输入恢复能否增强异常判别？</h1>{note("lead")}
<nav><a href="#main">检测</a><a href="#hold">正常预测</a><a href="#dyn">动态响应</a><a href="#read">设备与事件</a><a href="#reference">外部比较</a><a href="#end">决定与复现</a></nav></header>
<section id="main"><h2>01　受扰输入的独立检测贡献</h2>
<p>DN-Read 与 Clean-Read 从同一 Time-Generic 出发，只改变辅助预测看到的输入。图中正值表示受扰训练有利。每台设备按相同时间点比较。</p>
{forest(core.query("panel=='public'"))}{note("ranking")}
{tab(core, "domain panel AP AP_2025 AP_2026 AP_2027 AP_std lo hi", "域 范围 ΔAP 2025 2026 2027 种子SD 95%下端 95%上端", "AP AP_2025 AP_2026 AP_2027")}
<h3>五个状态的完整绝对成绩</h3>
<p>G-M0 为共同遮挡的 Time-Generic，G-O0 为同权开放同伴。DN-All 为开放同伴全网去噪。另两臂只训练读取。QUERY 是冻结模型评价切片，与 public 重叠。没有新增目标训练。</p>
{tab(main, "domain panel arm " + metrics, "域 范围 方法 " + names)}
<h3>DN-Read 减 Clean-Read</h3>{tab(core, "domain panel " + metrics, "域 范围 " + names, metrics)}{note("alarm")}
<details><summary>干净输入续训相对两种零步起点</summary>{tab(pair[pair.comparison != key], "domain panel comparison AP AP_std lo hi tpr5", "域 范围 差值 AP 种子SD 下端 上端 TPR₅", "AP tpr5")}</details>
{links("main.csv", "by_seed.csv", "effects.csv", "primary.csv", "ap_intervals.csv", "normal.csv")}</section>
<section id="hold"><h2>02　去噪改变了谁的预测？</h2>
<p>两源分别使用 256 对留出窗口。每个输入取五组末片均方误差的平均。selected 指原计划选中的通道，other 指其余接收通道。干净输入仍使用同一分组。负差表示去噪模型的误差更小。</p>
{tab(sel, "domain input group Clean-Read DN-Read delta", "源 输入 通道 Clean-Read DN-Read ΔMSE", "", 6)}{note("hold")}
{links("holdout_seed.csv", "holdout_delta.csv", "holdout_blocks.csv")}</section>
<section id="dyn"><h2>03　配平时滞与原八点弱变化</h2>
<p>局部诊断使用接收端身份，系统检测不知道通道。三个既有背景批次与噪声、滞后分层等权。列标签表示各方向的 AUC 比较对象。</p>
{tab(wide("timing"), "level arm both gEL gLE hEL hLE", "层级 方法 合并 EL对EE LE对LL EL对LL LE对EE")}
{tab(wide("weak"), "level arm both positive negative", "层级 方法 ±0.35σ×8 正向 负向")}
{note("dynamic")}
{tab(f("background_intervals").query("comparison==@key"), "task direction auc lo hi", "任务 方向 Δ系统AUC 下端 上端", "auc")}
<details><summary>各噪声下的系统 AUC</summary>{tab(f("noise").query("level=='system' & direction=='both'"), "task noise arm auc auc_std", "任务 噪声 方法 AUC 种子SD")}</details>
{links("mechanism.csv", "mechanism_seed.csv", "mechanism_paired.csv", "noise.csv", "strata.csv", "background_intervals.csv")}</section>
<section id="read"><h2>04　读取、设备和事件</h2>
<p>旁路 own 与联合 joint 都先平均末点预测再算绝对偏离，读取差为两者 AP 之差。正式分先逐视图加入余弦项，再平均。独立训练的 Own-G 在外部定位表单列。</p>
{tab(main[main.arm.isin(PAIRS[0])], "domain panel arm own_AP joint_AP read_AP AP", "域 范围 方法 own joint 读取差 正式AP", "read_AP")}
{tab(dev, "domain panel mean median wins ties losses all_up all_down top3", "域 范围 均值 中位数 胜 平 负 三胜 三负 前三正收益占比", "mean median")}
{note("devices")}
{tab(event, "domain panel events up down tie delta_rank delta_rank_by_length macro_AP_change", "域 范围 事件数 升 降 平 等权Δ秩 长度加权Δ秩 AP贡献和", "delta_rank delta_rank_by_length macro_AP_change")}
{note("events")}
<details><summary>SMD 全 28 台及 SKAB 文件</summary>{tab(f("device_seed").query("comparison==@key").groupby(["panel", "domain", "file"], as_index=False)[["AP", "tpr5"]].mean(), "domain panel file AP tpr5", "域 范围 记录 ΔAP ΔTPR₅", "AP tpr5")}</details>
{links("devices.csv", "skab_files.csv", "device_seed.csv", "event_summary.csv", "events.csv", "cases.csv", "risk_effects.csv")}</section>
<section id="reference"><h2>05　共同时间点的外部定位</h2>{note("external")}
<p>每个面板单列，份数指实际训练重复、冻结检查点或确定性拟合的份数。整块末可使用晚于被评分点的观测。SMD 28 台等权，SKAB 34 段先在 33 个文件内平均。许可信息、窗口和来源见可编辑总表。</p>{others}
{links("BENCHMARK.md", "external.csv", "external_registry.csv", "axes.csv", "catch_swat.csv", "segments.csv")}</section>
<section id="end"><h2>06　方法取舍与复现</h2>{note("decision")}
{tab(f("training"), "seed weight steps active clipped seconds", "种子 λ 步数 活动参数 裁剪步 训练秒")}
{note("cost")}
{links("METHOD_DECISION.md", "PAPER_UPDATE.md", "PROTOCOL.md", "REPRODUCTION.md", "training.csv", "curves.csv", "preservation.csv", "reload.csv", "smoke.csv", "scores.csv", "cost.csv", "controlled_banks.csv")}</section></main></html>"""
    (root / "report.html").write_bytes(html.encode())


if __name__ == "__main__":
    render(Path(sys.argv[1]))
