"""Read-only reconstruction of the permissions and original scoring intervals."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hybrid_tsad.lag_masked.data import INPUT, tasks
from hybrid_tsad.timeradar_history_paper import FROZEN, PAPER
from hybrid_tsad.left_smd28_author import bindings
from hybrid_tsad.left_smd_targets import roles
from hybrid_tsad.trajectory_experiment import ROLES


def collect():
    smd = bindings(Path.cwd())
    out = []
    for task in tasks():
        p = INPUT/task
        meta = json.loads((p/"identity.json").read_text())
        small = task in ("PSM","SWAT")
        if small:
            role = ROLES[task]
            fit, val = role["FIT"], role["SELECT"]
            scale = val[1]
        else:
            role = roles(smd[task])
            fit = role["scaler_fit"]
            scale = fit[1]
            val = [scale,role["public_train"][1]]
        public, query = (meta["panels"][k] for k in ("public","query"))
        lo, hi = role["U"]
        with np.load(p/"plan.npz") as samples:
            u = samples["u"]
            assert u.shape == (2000,16) and u.min()-191>=lo and u.max()<hi
        assert hi<=query[0]-191 and query[0]==role["QUERY"][0]+611
        assert public[0]-191>=lo
        row = dict(task=task,channels=meta["channels"],scale_stop=scale,fit_stop=fit[1],
                   validation_stop=val[1],mixed_start=lo,mixed_stop=hi,
                   first_mixed_end=u.min(),last_mixed_end=u.max(),
                   public_start=public[0],public_stop=public[1],query_start=query[0],query_stop=query[1],
                   eligible=meta["eligible"])
        if meta["eligible"]:
            f = Path(FROZEN if small else PAPER)/task/"F_support_full_normal_block/support.json"
            info = json.loads(f.read_text())
            a,b = info["normal_support"]
            c,d = info.get("abnormal_event",info.get("abnormal_support"))
            with np.load(p/"plan.npz") as samples:
                for key,left,right in (("positive",c,d),("negative",a,b)):
                    z = samples[key]
                    assert z.min()>=max(lo+611,left+99) and z.max()<right<=hi
            assert b-a==512 and a>=lo+512
            row.update(normal_start=a,normal_stop=b,event_start=c,event_stop=d)
        out.append(row)
    assert len(out)==30 and sum(r["eligible"] for r in out)==12
    return pd.DataFrame(out).convert_dtypes()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    collect().to_csv(parser.parse_args().output,index=False)
