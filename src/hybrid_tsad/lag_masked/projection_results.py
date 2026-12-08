"""Post-seal CPU collection for the registered projection experiment."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .projection_run import ROOT,SEED,arm,path,jobs
from .data import Target,tasks,digest,write
from .retained_results import table

METRICS=['AP','ROC_AUC','VUS_PR','VUS_ROC']

def source_diagnostics(out):
    """Fixed FIT/SELECT panel, selected AND final; CPU, no fitting/target input."""
    import torch
    from .projection_run import calibrate,term
    from .projection_contract import current_copy
    from .model import MaskedDetector
    from .data import Source
    torch.set_num_threads(1);src=Source();a0=calibrate()['a0'];rows=[]
    for cell in ('M1','R1'):
        initial=torch.load(path(cell)/'initial.pt',map_location='cpu',weights_only=False)['model']
        for endpoint in ('selected','final'):
            cp=path(cell)/(endpoint+'.pt');cfg=torch.load(cp,map_location='cpu',weights_only=False)
            model=MaskedDetector(arm(cell));model.load_state_dict(cfg['model']);model.eval();snapshot=current_copy(model)
            movements={}
            for group in ('encoder','read','head'):
                v=[(p-initial[n]).square().sum() for n,p in model.state_dict().items() if n.startswith(group+'.') and p.is_floating_point()]
                if v:movements[group]=float(torch.stack(v).sum().sqrt())
            for role in ('fit','select'):
                for d in range(2):
                    panel=src.panel(role,d,128);parts=[];scores=[]
                    with torch.no_grad():
                        for j in range(0,len(panel),4):
                            z=panel[j:j+4]
                            if len(z)<2:continue
                            x=torch.as_tensor(src.windows(d,[v[0] for v in z],[v[1] for v in z],role))
                            torch.manual_seed(770000+d*10000+j)
                            g=torch.Generator().manual_seed(780000+d*10000+j)
                            _,st=term(model,snapshot,x,g,a0,True)
                            parts.append(dict(n=len(x),**st));scores.extend(model.score(x).tolist())
                    total=sum(v['n'] for v in parts)
                    row=dict(cell=cell,endpoint=endpoint,step=cfg['step'],role=role,domain=d,count=total,
                        checkpoint=digest(cp),device='CPU diagnostic only; formal SELECT remains archived GPU L0',
                        score_median=float(np.median(scores)),score_p99=float(np.quantile(scores,.99)),**movements)
                    for key in ('I','T','J','base','mse','distance_over_cap_mean','saturation_fraction'):
                        row[key]=sum(v[key]*v['n'] for v in parts)/total
                    rows.append(row)
    table(out,'source_fixed_panel_diagnostics',rows)

def bank(cell,task,mode):
    if cell in ('M0','R0'):
        oldarm='base' if cell=='M0' else 'full'
        return Path('results/lag_masked_v1')/'banks'/str(SEED)/oldarm/task/mode
    return ROOT/cell/'banks'/str(SEED)/arm(cell)/task/mode

def contrasts(panel):
    out=[('M1_Z','M0_Z'),('R0_Z','M0_Z'),('R1_Z','R0_Z'),('R1_Z','M1_Z')]
    if panel=='query':
        for c in ('M0','M1','R0','R1'):
            out += [(c+'_U',c+'_Z'),(c+'_U',c+'_S')]
        out += [('R1_U','M1_U'),('R1_U','R1_U_copy'),('R1_U','R0_U'),('M1_U','M0_U')]
    return out

def collect():
    spec=jobs();missing=[j['id'] for j in spec if not Path(j['output']).exists()]
    assert not missing,'No label-side evaluation before ALL registered seals: '+str(missing[:12])
    from ..native_fraction.revision_metrics import measure
    from ..native_fraction.measure import labels
    receipts=[];descriptors=[];identities=[]
    for c in ('M0','M1','R0','R1'):
        for task in tasks():
            for mode in (('Z','U','U_copy','S') if c=='R1' else ('Z','U','S')):
                folder=bank(c,task,mode);p=folder/'receipt.json'
                cfg=json.loads(p.read_text());t=Target(task)
                assert cfg['input']['numeric']==t.identity['numeric']
                assert cfg['input']['panels']['query']==t.panels['query']
                assert digest(folder/'scores.npz')==cfg['bank']
                if c in ('M1','R1'):
                    cp=path(c)/'selected.pt' if mode=='Z' else path(c,mode,None if mode=='S' else task)/'final.pt'
                    assert cfg['parent']==digest(cp)
                receipts.append(p);descriptors.append((c,task,mode,folder));identities.append(dict(cell=c,task=task,mode=mode,**cfg))
    with ProcessPoolExecutor(max_workers=6) as pool:list(pool.map(measure,receipts))
    out=ROOT/'published';out.mkdir(parents=True,exist_ok=True);rows=[];events=[];distributions=[]
    source_diagnostics(out)
    for c,task,mode,folder in descriptors:
        q=pd.read_csv(folder/'metrics.csv',dtype={'bank':str,'parent':str});q['model']=c+'_'+mode;q['cell']=c
        rows.append(q)
        if task not in ('PSM','SWAT'):continue
        cfg=json.loads((folder/'receipt.json').read_text());lo,hi=cfg['input']['panels']['query'];lab=labels(task)
        with np.load(folder/'scores.npz') as z:s=z[mode+'_query'].astype(float)
        rank=rankdata(s,method='average')/len(s);ys=lab[lo:hi]
        event_edges=np.diff(np.r_[0,np.asarray(lab,dtype=int),0]);starts=np.where(event_edges==1)[0];stops=np.where(event_edges==-1)[0]
        for i,(a,b) in enumerate(zip(starts,stops)):
            first,last=max(a,lo),min(b,hi)
            if last<=first:continue
            v=s[first-lo:last-lo];rr=rank[first-lo:last-lo]
            events.append(dict(task=task,model=c+'_'+mode,event=i,start=int(a),stop=int(b),query_points=len(v),score_mean=v.mean(),rank_mean=rr.mean(),rank_median=np.median(rr)))
        footprint=np.convolve(np.asarray(lab[max(0,lo-191):hi],dtype=np.int32),np.ones(192,dtype=np.int32),mode='valid')
        assert len(footprint)==len(s)
        for group,which in [('endpoint_normal',ys==0),('full_footprint_normal',footprint==0),('event_endpoint',ys!=0),('normal_endpoint_context_event',(ys==0)&(footprint>0))]:
            v=s[which]
            distributions.append(dict(task=task,model=c+'_'+mode,group=group,count=len(v),mean=v.mean() if len(v) else np.nan,median=np.median(v) if len(v) else np.nan,p99=np.quantile(v,.99) if len(v) else np.nan,rank_mean=rank[which].mean() if len(v) else np.nan))
    entity=pd.concat(rows,ignore_index=True);table(out,'entity',entity);table(out,'events',events);table(out,'normal_event_distributions',distributions)
    entity['domain']=entity.task.where(~entity.task.str.startswith('machine-'),'SMD');absolute=[]
    for (panel,domain,model),g in entity.groupby(['panel','domain','model']):
        expected=28 if domain=='SMD' else 1;assert len(g)==expected
        absolute.append(dict(panel=panel,domain=domain,model=model,seed=SEED,devices=expected,permission='shared normal source Z' if model.endswith('_Z') else ('source-only continuation' if model.endswith('_S') else 'mixed unlabeled U plus normal source replay'),**g[METRICS].mean().to_dict()))
    table(out,'absolute',absolute);pairs=[]
    for (panel,task),g in entity.groupby(['panel','task']):
        indexed=g.set_index('model')
        for left,right in contrasts(panel):
            a,b=indexed.loc[left],indexed.loc[right]
            assert (a.start,a.stop,a.positives)==(b.start,b.stop,b.positives)
            pairs.append(dict(panel=panel,task=task,contrast=left+' - '+right,**{k:a[k]-b[k] for k in METRICS}))
        p=indexed
        pairs.append(dict(panel=panel,task=task,contrast='architecture_x_objective',**{k:(p.loc['R1_Z',k]-p.loc['R0_Z',k])-(p.loc['M1_Z',k]-p.loc['M0_Z',k]) for k in METRICS}))
    pairs=pd.DataFrame(pairs);table(out,'paired_device',pairs);pairs['domain']=pairs.task.where(~pairs.task.str.startswith('machine-'),'SMD')
    paired=[]
    for (panel,domain,contrast),g in pairs.groupby(['panel','domain','contrast']):
        row=dict(panel=panel,domain=domain,contrast=contrast,devices=len(g),**g[METRICS].mean().to_dict())
        for k in METRICS:
            v=g[k].to_numpy();pos=np.maximum(v,0)
            row.update({k+'_device_median':np.median(v),k+'_wins':int((v>1e-12).sum()),k+'_ties':int((np.abs(v)<=1e-12).sum()),k+'_losses':int((v< -1e-12).sum()),k+'_positive_top3_share':np.sort(pos)[-3:].sum()/pos.sum() if pos.sum() else np.nan})
        paired.append(row)
    table(out,'paired_summary',paired)
    mechanisms=[];risks=[];cost=[]
    for cell in ('M1','R1'):
        for p in (ROOT/cell/'mechanisms').rglob('metrics.csv'):
            q=pd.read_csv(p);q['cell']=cell;q['endpoint_name']=p.parent.name;q['family']=np.where(q.noise.eq(.1),'platform','lag_weak');mechanisms.append(q)
        for p in (ROOT/cell/'models').rglob('curve.json'):
            for row in json.loads(p.read_text()):risks.append(dict(cell=cell,**row))
    for p in (ROOT/'queue').glob('*.completed.json'):
        q=json.loads(p.read_text());cost.append(dict(job=q['job']['id'],kind=q['job']['kind'],seconds=q['seconds'],worker=q['worker']))
    table(out,'mechanisms',pd.concat(mechanisms,ignore_index=True));table(out,'normal_source_risks',risks);table(out,'costs',cost)
    write(out/'identities.json',identities);write(out/'completion.json',dict(complete=True,training=94,banks=210,seed=2025,devices=28,no_new_F=True,all_events_retained=True,source_mixture_labels_not_used=True,cost_process_hours=sum(c['seconds'] for c in cost)/3600,postseal=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args()
    if a.wait:
        while not all(Path(j['output']).exists() for j in jobs()):
            if list((ROOT/'queue').glob('*.failed.json')):raise RuntimeError('Repair registered failures before finalizing')
            time.sleep(30)
    collect()
