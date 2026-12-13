"""Rebuild checks from numeric records only. This entry point never touches a model."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
DATA = PAPER.parents[1]/"docs/experiments/lag_masked/range_restoration"
FAC = DATA/"factorial"
METRICS = ["AP","ROC_AUC","VUS_PR","VUS_ROC"]


def read(name):
    return pd.read_csv(DATA/name, float_precision="round_trip")


def check():
    endpoints = read("confirmation/sealed/entity.csv")
    controls = read("paper_completion/entity.csv")
    repeats = read("u_repeats/sealed/entity.csv")
    permissions = pd.read_csv(HERE/"permissions.csv").set_index("task",verify_integrity=True)
    assert len(permissions)==30 and permissions.eligible.sum()==12
    assert (permissions.query_start-191>=permissions.mixed_stop).all()
    assert (permissions.normal_stop-permissions.normal_start).dropna().eq(512).all()
    subset = endpoints.query("arm=='C' and mode=='Z' and axis=='CATCH_common'")
    stops = subset[["task","panel","start","stop"]].drop_duplicates()
    assert len(stops)==60
    stops.sort_values(["task","panel"]).to_csv(HERE/"catch_intervals.csv",index=False)
    # The earlier source-replay N experiment does not enter the target-only comparison.
    full = pd.concat([endpoints.query("mode!='N'"),controls,repeats])
    full = full.query("axis=='original' and arm in ['A','C']")
    for panel,x in full.groupby("panel"):
        p = permissions.loc[x.task]
        for side in ("start","stop"):
            assert np.array_equal(x[side].values,p[panel+"_"+side].values)
    out = []
    for panel,x in full.groupby("panel"):
        a = x.set_index(["arm","mode","seed","task"],verify_integrity=True)[METRICS].sort_index()
        contrasts = {k+" N source minus random":a.loc[k,"N"]-a.loc[k,"scratch_N"] for k in "AC"}
        if panel=="query":
            diff = {k:a.loc[k,"U"]-a.loc[k,"S"] for k in "AC"}
            contrasts.update({"C mixed":diff["C"],"A mixed":diff["A"],
                              "Mixed interaction":diff["C"]-diff["A"],
                              "C U minus Z":a.loc["C","U"]-a.loc["C","Z"],
                              "C U minus A U":a.loc["C","U"]-a.loc["A","U"],
                              "C F minus A F":a.loc["C","F"]-a.loc["A","F"],
                              "C F minus support":a.loc["C","F"]-a.loc["C","normal_support"],
                              "C F source minus random":a.loc["C","F"]-a.loc["C","scratch_F"]})
        for name,pairs in contrasts.items():
            assert np.isfinite(pairs.values).all()
            rows = pairs.reset_index()
            tasks = permissions.index[permissions.eligible] if " F " in name else permissions.index
            assert set(rows.task)==set(tasks) and len(rows)==3*len(tasks)
            rows["domain"]=rows.task.where(rows.task.isin(["PSM","SWAT"]),"SMD")
            out.append(rows.assign(panel=panel,contrast=name))
    paired = pd.concat(out,ignore_index=True)
    paired.to_csv(HERE/"paired_devices.csv",index=False)
    run = paired.groupby(["panel","domain","contrast","seed"])[METRICS].mean()
    run.to_csv(HERE/"paired_runs.csv")
    report = run.groupby(level=[0,1,2]).agg(["mean","std"])
    report.to_csv(HERE/"paired_summary.csv")
    for panel,target in [("public",[-.0328,-.0231,.0183]),("query",[-.0393,-.0269,.0139])]:
        for d,t in zip(["PSM","SWAT","SMD"],target,strict=True):
            assert round(report.loc[(panel,d,"C N source minus random"),("AP","mean")],4)==t
    left = read("paper_completion/left/entity.csv").query("task=='SWAT' and method=='LEFT replay'")
    assert f"{left.AP.item():.4f}"=="0.7862"
    print(report.loc["query","SMD"].AP)
    # Re-run the contributed script, then independently start at the paired run level.
    with TemporaryDirectory() as tmp:
        subprocess.run([sys.executable,str(PAPER/"templates/sensitivity.py"),str(FAC)],cwd=tmp,check=True)
        check_rows = pd.read_csv(Path(tmp)/"Leave-one-out.csv")
        saved = pd.read_csv(HERE/"Leave-one-out.csv")
        pd.testing.assert_frame_equal(check_rows,saved)
    smd = read("factorial/device_run.csv").query("domain=='SMD'").pivot(
        index=["task","seed"],columns="estimate",values="AP")
    skab = read("factorial/skab/file_scores.csv").pivot(index=["file","seed"],columns="arm",values="AP")
    for label,delta,n in [("SMD",smd["Adaptive delayed"]-smd["Time synchronous"],28),
                          ("SKAB",skab.C-skab.sync_time,33)]:
        unit = delta.groupby(level=0).mean()
        assert len(unit)==n and delta.groupby(level=0).count().eq(3).all()
        ref = saved[saved.dataset==label].set_index("omitted_unit").loc[unit.index]
        for values,field in [(unit,"unit_delta_AP"),(unit.mean(),"mean_AP_difference_all"),
                             ((unit.sum()-unit)/(n-1),"mean_AP_difference_if_omitted")]:
            np.testing.assert_allclose(values,ref[field],rtol=0,atol=1e-13)

    # Further descriptive checks added in the independent paper review.
    event = full.query("panel=='query' and task=='machine-3-4' and mode in ['F','normal_support']")
    by_run = event.groupby(["arm","seed"])
    assert len(event)==12 and len(by_run)==6 and by_run["mode"].nunique().eq(2).all()
    assert by_run[["checkpoint",*METRICS]].nunique().eq(1).all().all()
    assert by_run["bank"].nunique().eq(2).all()  # different score-bank identifiers
    q = full.query("panel=='query' and arm=='C' and task.str.startswith('machine')",engine="python")
    q = q.set_index(["mode","task","seed"])[METRICS]
    fu = (q.loc["F"] - q.loc["U"].loc[q.loc["F"].index]).groupby(level="task").mean()
    assert len(fu)==10 and (fu.AP>0).sum()==4
    assert np.allclose(fu.mean()[["AP","VUS_PR","VUS_ROC"]],[.0061,-.0079,-.0087],atol=.00005)
    effect = smd["Adaptive delayed"]-smd["Time synchronous"]
    machine = effect.groupby(level="task").mean()
    assert (effect.groupby(level="task").min()>0).sum()==13
    assert round(machine.nsmallest(25).mean(),4)==.0012
    loc = read("propagation_timing/sealed/localization.csv")
    visibility = loc.groupby(["lag","bank"])[["legal","endpoint_visible"]].mean()
    assert visibility.shape==(6,2)
    assert visibility.loc[[4,8],"endpoint_visible"].between(.55,.56).all()
    # Confirmation includes the original repetition. Verify it without counting it twice.
    pulse = read("confirmation/sealed/mechanism.csv")
    cols = ["arm","lag","noise","bank","comparison","unit"]
    original = read("sealed/mechanism.csv").query("mode=='Z' and arm in ['A','C']")
    inherited = pulse.query("seed==2025 and arm in ['A','C']")
    pd.testing.assert_series_equal(original.set_index(cols).AUC.sort_index(),
                                   inherited.set_index(cols).AUC.sort_index(),check_exact=True)
    pulse = pd.concat([pulse, read("u_repeats/sealed/mechanism.csv")])
    pulse = pulse.query("unit=='system' and bank=='fixed_same_process_warmup_discarded' "
                        "and noise!=0.1 and arm in ['A','C','group_mean']")
    key = ["arm","seed","comparison","lag","noise"]
    assert not pulse.duplicated(key).any()
    assert pulse.groupby(key[:3]).size().tolist()==[6]*27
    auc = pulse.groupby(["comparison","arm"]).AUC.mean().unstack()
    assert np.array_equal(auc.loc[["propagated-clean","delay-propagated","weak-clean"],
                                  ["A","group_mean","C"]].round(4).values,
                          [[.5654,.5654,.5671],[.6246,.6227,.6237],[.5037,.5036,.5031]])
    print("Support, matched event endpoints, concentration, visibility and boundary checks passed.")


if __name__=="__main__":
    check()
