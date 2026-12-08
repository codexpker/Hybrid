"""Post-seal CPU collection for the registered projection experiment."""
import argparse,json,time,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .retained_results import table
from .external_comparison import sha as digest

# Keep publication from public CSV independent of private training assets.
ROOT=Path('results/lag_masked_projection_v1')
SEED=2025

def arm(cell):return 'base' if cell=='M1' else 'full'

def path(cell,mode='source',task=None):
    return ROOT/cell/'models'/str(SEED)/arm(cell)/(mode+('_'+task if task else ''))

def jobs():
    from .projection_run import jobs as resolve
    return resolve()

def Target(task):
    from .data import Target as resolve
    return resolve(task)

def tasks():
    from .data import tasks as resolve
    return resolve()

def write(file,value):
    file=Path(file);file.parent.mkdir(parents=True,exist_ok=True)
    temporary=file.with_name(file.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temporary,file)

METRICS=['AP','ROC_AUC','VUS_PR','VUS_ROC']

def validate_training():
    """New artifacts only: exact independent Z starts and fresh target Adam."""
    import torch
    from .model import MaskedDetector
    started=time.perf_counter();rows=[]
    calibration=json.loads((ROOT/'calibration.json').read_text())
    for cell in ('M1','R1'):
        parent=path(cell)/'selected.pt';source=torch.load(parent,map_location='cpu',weights_only=False)
        source_done=json.loads((path(cell)/'done.json').read_text())
        curve=json.loads((path(cell)/'curve.json').read_text())
        assert source['step']==min(curve,key=lambda r:r['select'])['step']
        assert source_done['selected_sha']==digest(parent)
        for p in sorted((ROOT/cell/'models'/str(SEED)/arm(cell)).glob('*/done.json')):
            meta=json.loads(p.read_text());initial=torch.load(p.parent/'initial.pt',map_location='cpu',weights_only=False)
            final=torch.load(p.parent/'final.pt',map_location='cpu',weights_only=False)
            source_stage=meta['mode']=='source';budget=4000 if source_stage else 2000
            assert meta['steps']==final['step']==budget and initial['step']==0
            assert meta['seed']==SEED and meta['a0']==calibration['a0'] and not meta['query_labels_read']
            assert not initial['optimizer']['state']
            group=initial['optimizer']['param_groups'];assert len(group)==1
            assert group[0]['lr']==(1e-3 if source_stage else 1e-4) and group[0]['weight_decay']==1e-4
            model=MaskedDetector(arm(cell));model.load_state_dict(initial['model'])
            assert len(group[0]['params'])==len(list(model.parameters()))
            assert sum(v.numel() for v in model.parameters())==meta['parameters']
            assert all(v.requires_grad for v in model.parameters())
            for v in final['model'].values():
                if v.is_floating_point():assert torch.isfinite(v).all()
            if not source_stage:
                assert meta['parent_sha']==digest(parent)
                assert initial['model'].keys()==source['model'].keys()
                assert all(torch.equal(v,source['model'][k]) for k,v in initial['model'].items())
            rows.append(dict(cell=cell,endpoint=p.parent.name,steps=budget,parameters=meta['parameters'],
                initial_sha=digest(p.parent/'initial.pt'),final_sha=digest(p.parent/'final.pt'),
                source_selected_sha=digest(parent),initial_optimizer_empty=True,
                exact_source_start=(not source_stage),all_main_parameters_in_optimizer=True,final_weights_finite=True))
    assert len(rows)==94
    write(ROOT/'training_seal_audit.json',dict(rows=rows,training=94,seed=SEED,
        query_labels_read=False,device='CPU; checkpoint inspection only',seconds=time.perf_counter()-started))
    return len(rows)

def validate_references():
    """No labels: archived banks/weights/plans must still match current inputs."""
    from . import engine
    from .data import Source
    _,plan_sha=Source().schedule(SEED,'adapt',2000,8)
    rows=[]
    for cell,oldarm in [('M0','base'),('R0','full')]:
        source=engine.model_path(SEED,oldarm)/'selected.pt';source_sha=digest(source)
        for task in tasks():
            t=Target(task)
            for mode in ('Z','U','S'):
                folder=bank(cell,task,mode);cfg=json.loads((folder/'receipt.json').read_text())
                expected_panels=t.panels if mode=='Z' else {'query':t.panels['query']}
                assert cfg['input']['panels']==expected_panels
                assert cfg['input']['numeric']==t.identity['numeric'] and cfg['input']['plan']==t.identity['plan']
                assert cfg['window']==192 and cfg['mask_pairs']==5 and not cfg.get('intervention')
                parent=source if mode=='Z' else engine.model_path(SEED,oldarm,mode,None if mode=='S' else task)/'final.pt'
                assert cfg['parent']==digest(parent)
                if mode!='Z':
                    done=json.loads((parent.parent/'done.json').read_text())
                    assert done['steps']==2000 and done['plan']==plan_sha and done['reference_z']==source_sha
                assert cfg['bank']==digest(folder/'scores.npz')
                rows.append(dict(cell=cell,task=task,mode=mode,parent=cfg['parent'],bank=cfg['bank'],input=t.identity['numeric'],plan=t.identity['plan'],panels=expected_panels))
    write(ROOT/'reference_bank_reuse.json',dict(compatible=True,count=len(rows),rows=rows,labels_read=False))
    return rows

def source_diagnostics(out):
    """Fixed FIT/SELECT panel, selected AND final; CPU, no fitting/target input."""
    import torch
    from .projection_run import calibrate,term
    from .projection_contract import current_copy
    from .model import MaskedDetector
    from .data import Source
    torch.set_num_threads(1);src=Source();a0=calibrate()['a0'];rows=[]
    from . import engine
    for cell in ('M0','M1','R0','R1'):
        network_arm='base' if cell.startswith('M') else 'full'
        source_path=(engine.model_path(SEED,network_arm) if cell in ('M0','R0') else path(cell))
        initial=torch.load(source_path/'initial.pt',map_location='cpu',weights_only=False)['model']
        for endpoint in ('selected','final'):
            cp=source_path/(endpoint+'.pt');cfg=torch.load(cp,map_location='cpu',weights_only=False)
            model=MaskedDetector(network_arm);model.load_state_dict(cfg['model']);model.eval();snapshot=current_copy(model)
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
    for cell in ('M1','R1'):
        for p in (ROOT/cell/'models').rglob('done.json'):
            meta=json.loads(p.read_text())
            assert meta['steps']==(4000 if meta['mode']=='source' else 2000)
            assert meta['seed']==SEED and meta['query_labels_read'] is False
            assert meta['a0']==json.loads((ROOT/'calibration.json').read_text())['a0']
    validate_references()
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
                receipts.append(p);descriptors.append((c,task,mode,folder));identities.append(dict(cfg,cell=c,task=task,mode=mode))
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
        absolute.append(dict(panel=panel,domain=domain,model=model,seed=SEED,devices=expected,permission='shared normal source Z' if model.endswith('_Z') else ('source-only continuation' if model.endswith('_S') else 'mixed unlabeled U plus normal source replay'),preprocessing='unchanged frozen preprocessing; original input/scaler binding',availability='W192 window endpoint; five fixed complementary masks',**g[METRICS].mean().to_dict()))
    table(out,'absolute',absolute)
    absolute_frame=pd.DataFrame(absolute)
    table(out,'table1_public',absolute_frame[absolute_frame.panel.eq('public')])
    table(out,'table2_query',absolute_frame[absolute_frame.panel.eq('query')])
    pairs=[]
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
    paired_frame=pd.DataFrame(paired)
    table(out,'table2_query_differences',paired_frame[paired_frame.panel.eq('query')])
    table(out,'table3_source_reading',paired_frame[paired_frame.panel.eq('public')])
    mechanisms=[];risks=[];cost=[];training_parts=[]
    for cell in ('M1','R1'):
        for p in (ROOT/cell/'mechanisms').rglob('metrics.csv'):
            q=pd.read_csv(p);q['cell']=cell;q['endpoint_name']=p.parent.name;q['family']=np.where(q.noise.eq(.1),'platform','lag_weak');mechanisms.append(q)
        for p in (ROOT/cell/'models').rglob('curve.json'):
            for row in json.loads(p.read_text()):risks.append(dict(cell=cell,**row))
        for p in (ROOT/cell/'models').rglob('fit.jsonl'):
            for line in p.read_text().splitlines():
                record=json.loads(line)
                for role in sorted({v['role'] for v in record['parts']}):
                    parts=[v for v in record['parts'] if v['role']==role]
                    row=dict(cell=cell,endpoint=p.parent.name,step=record['step'],seconds=record['seconds'],grad=record['grad'],role=role)
                    for key in sorted(set().union(*(v.keys() for v in parts))-{'role'}):
                        vals=[v[key] for v in parts if v.get(key) is not None]
                        row[key]=float(np.mean(vals)) if vals else np.nan
                    training_parts.append(row)
    # Reuse only extant, version-compatible original mechanisms. Missing archived
    # comparisons stay explicit; they do not create new jobs or substitute banks.
    missing_reference_mechanisms=[]
    for cell,network_arm in [('M0','base'),('R0','full')]:
        base=Path('results/lag_masked_v1/mechanisms')/str(SEED)/network_arm
        expected=['Z','S']+['U_'+t for t in tasks()]
        for tag in expected:
            p=base/tag/'metrics.csv'
            if not p.exists():missing_reference_mechanisms.append(dict(cell=cell,endpoint=tag,reason='no archived mechanism result; no extra job automatically added'));continue
            cfg=json.loads((p.parent/'receipt.json').read_text())
            oldroot=Path('results/lag_masked_v1/models')/str(SEED)/network_arm
            cp=oldroot/'source/selected.pt' if tag=='Z' else oldroot/tag/'final.pt'
            assert cfg['checkpoint']==digest(cp) and cfg['footprint']==192 and cfg['seed']==SEED
            assert cfg['scores']==digest(p.parent/'scores.npz')
            q=pd.read_csv(p);q['cell']=cell;q['endpoint_name']=tag;q['family']=np.where(q.noise.eq(.1),'platform','lag_weak');mechanisms.append(q)
        c=Path('results/lag_masked_v1/models')/str(SEED)/network_arm/'source/curve.json'
        for row in json.loads(c.read_text()):risks.append(dict(cell=cell,**row))
    for p in (ROOT/'queue').glob('*.completed.json'):
        q=json.loads(p.read_text());cost.append(dict(job=q['job']['id'],kind=q['job']['kind'],seconds=q['seconds'],worker=q['worker'],attempt_status='formal_complete'))
    for p in (ROOT/'attempt_history').rglob('*.completed.json'):
        q=json.loads(p.read_text());cost.append(dict(job=q['job']['id'],kind=q['job']['kind'],seconds=q['seconds'],worker=q['worker'],attempt_status='preserved_pre_RNG_alignment'))
    table(out,'mechanisms',pd.concat(mechanisms,ignore_index=True));table(out,'normal_source_risks',risks);table(out,'costs',cost)
    (out/'TABLES.md').write_text(
        '# 四组固定开发表\n\n外部位置首先保留原external_comparison完整方法主表及训练/预处理/可用时间权限；本包内部四臂不替代外部比较。\n\n'
        '1. [公开四臂绝对值](table1_public.md)，原外部主表路径为../external_comparison/README.md。\n'
        '2. [同轴目标学习绝对值](table2_query.md)与[严格配对](table2_query_differences.md)。\n'
        '3. [源目标和读取作用](table3_source_reading.md)，交互仅描述效果，不作AP加法归因。\n'
        '4. [原机制全部分层](mechanisms.md)、[正常源SELECT风险](normal_source_risks.md)、'
        '[固定FIT/SELECT及选中/终点诊断](source_fixed_panel_diagnostics.md)、[训练项轨迹CSV](training_parts.csv)。\n\n'
        '全部表同步CSV/Markdown/LaTeX；SMD逐机后等权28台，单种子无训练种子SD，旧F不改名，已有开发暴露保留。\n',encoding='utf-8')
    pd.DataFrame(training_parts).to_csv(out/'training_parts.csv',index=False)
    write(out/'identities.json',identities);write(out/'completion.json',dict(complete=True,training=94,banks=210,seed=2025,devices=28,no_new_F=True,all_events_retained=True,source_mixture_labels_not_used=True,cost_process_hours=sum(c['seconds'] for c in cost)/3600,postseal=True))
    write(out/'archived_mechanism_coverage.json',dict(missing=missing_reference_mechanisms,no_new_baseline_training_or_matrix=True))
    report=['# 固定核心包整组事实判断（自动生成，待人工复核）','',
        '完整方法的外部位置先见原external_comparison主表；本包没有重训外部方法。以下只报告seed2025、原轴的匹配结果，不补造训练种子标准差。',
        '','## 1．源目标与新增读取','']
    aps=pd.DataFrame(absolute)
    for domain in ('PSM','SWAT','SMD'):
        g=aps[aps.domain.eq(domain)&aps.panel.eq('public')].set_index('model')
        report.append('**'+domain.replace('SWAT','SWaT')+'**：')
        for left,right in [('M1_Z','M0_Z'),('R1_Z','R0_Z'),('R1_Z','M1_Z')]:
            report.append('- '+left+' − '+right+'：'+', '.join(k+' '+format(float(g.loc[left,k]-g.loc[right,k]),'+.6f') for k in METRICS)+'。')
    report.extend(['','## 2．目标数据及学习规则',''])
    for domain in ('PSM','SWAT','SMD'):
        g=aps[aps.domain.eq(domain)&aps.panel.eq('query')].set_index('model')
        report.append('**'+domain.replace('SWAT','SWaT')+'**：')
        for left,right in [('R1_U','R1_Z'),('R1_U','R1_S'),('R1_U','R1_U_copy'),('R1_U','M1_U')]:
            report.append('- '+left+' − '+right+'：'+', '.join(k+' '+format(float(g.loc[left,k]-g.loc[right,k]),'+.6f') for k in METRICS)+'。')
    report.extend(['','## 3．源端选权与解释边界',''])
    for cell in ('M1','R1'):
        d=json.loads((path(cell)/'done.json').read_text())
        report.append('- '+cell+'完成4000步，正常SELECT选中'+str(d['selected'])+'步；完整固定终点与独立源诊断保留，未给终点新增目标矩阵。')
        if d['selected']==0:report.append('  第0步继承已训练的共同warm模型，并非全随机网络；不能把未保留的4000步终点学习归为该Z的收益。')
    report.extend(['','SMD全部28台的中位差、胜平负和正收益集中度见paired_summary；不能用宏平均代替全设备分布。PSM/SWaT所有QUERY事件见events，正常P99不称误报率。',
        '机制见mechanisms：原强度、原bank、全部lag/噪声和已知位置/系统结果分开；旧机制缺项在archived_mechanism_coverage中明确登记，没有挑选有利设备或重命名旧银行。',
        '若U高于普通U但不高于自身Z，只能解释为减轻损害；若高于Z却不高于S，不能把净增量归于混合目标数据。指标交互只是描述，不是AP加法归因。',
        '本包不提供FRFT、正确关系对应或显式lag各自的独立贡献；相同现成约束的MMA必须同时看。旧F不拼接为本版F，单种子和所有目标/旧机制的开发暴露保留。没有因矩阵完成宣称方法成立，不自动追加候选或搜索。'])
    (out/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    result=pd.read_csv(out/'entity.csv',dtype={'bank':str,'parent':str})
    assert len(result)==510 and result.seed.eq(SEED).all()
    assert np.isfinite(result[METRICS]).all().all()
    assert result[result.panel.eq('public')].groupby('model').size().eq(30).all()
    assert result[result.panel.eq('query')].groupby('model').size().eq(30).all()
    for task,n in [('PSM',50),('SWAT',22)]:
        assert pd.DataFrame(events).query('task == @task').groupby('model').size().eq(n).all()
    for cell in ('M1','R1'):
        proof=json.loads((ROOT/cell/'target_update_probe.json').read_text())
        assert proof['parent_sha']==digest(path(cell)/'selected.pt') and not proof['query_labels_read']
    write(out/'publication_ready.json',dict(complete=True,entity_rows=510,public_rows=120,query_rows=390,
        formal_seed=SEED,new_training=94,new_banks=210,no_training_seed_SD=True,
        automatic_report_requires_scientific_review=True,
        files={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!='publication_ready.json'}))

def publication_table(output,name,frame,additional_note="Both new source arms selected step0 of their extension; that step inherits the trained common warm model."):
    # Full-precision numeric CSV remains authoritative; compact paper views
    # retain separate historical/current seed scopes and a permissions appendix.
    table(output,name,frame)
    metadata=['domain','model','mode','permission','training','training_seeds',
              'seed_scope','entities','context','availability','provenance']
    table(output,name+'_permissions',frame[metadata])
    view=frame[['domain','model','mode','permission','training_seeds','entities']].copy()
    view['domain']=view.domain.replace({'SWAT':'SWaT'})
    view['permission']=view.permission.str.replace('; see original per-row training permissions','',regex=False).replace({
        'shared normal source Z':'TEP+HAI normal Z',
        'source-only continuation':'TEP+HAI only S',
        'mixed unlabeled U plus normal source replay':'Mixed target + source replay',
        'target known-normal training':'Target-normal training',
        'pretrained/shared-source frozen':'Pretrained / shared-source frozen',
        'mixed-target context references':'Mixed-target reference (rights differ)'})
    view['training_seeds']=view.training_seeds.map(lambda v:'not recorded' if pd.isna(v) else str(int(v)))
    view['entities']=view.entities.map(lambda v:str(int(v)))
    for key in METRICS:
        view[key]=[f'{v:.6f}'+(f' ± {sd:.6f}' if pd.notna(sd) else '')
                   for v,sd in zip(frame[key],frame[key+'_sd'])]
    view=view.rename(columns={'domain':'Dataset','model':'Method','mode':'Mode',
        'permission':'Training panel','training_seeds':'Training seeds','entities':'Devices',
        'ROC_AUC':'ROC-AUC','VUS_PR':'VUS-PR','VUS_ROC':'VUS-ROC'})
    note=('Absolute metrics [0,1]. ± denotes archived training-seed sample SD only; '
          'current matched seed2025 rows have no seed SD. SMD uses all28 device metrics equally. '
          'The CSV retains full precision and the permissions appendix retains preprocessing, '
          'context, available time and exact historical seed scope. Zero seeds means a deterministic fit. No cross-seed strict pairing. '
          + additional_note + '\n\n')
    (output/(name+'.md')).write_text(note+view.to_markdown(index=False)+'\n',encoding='utf-8')
    (output/(name+'.tex')).write_text('% '+note.strip()+'\n'+view.to_latex(index=False,escape=True),encoding='utf-8')


def publish_from_csv(source,external,output):
    """CSV-only tables; retain original axes, training rights and seed scopes."""
    source,external,output=map(Path,(source,external,output))
    assert source.resolve()!=output.resolve(),'Never overwrite sealed input CSV'
    ready=json.loads((source/'publication_ready.json').read_text())
    assert ready['complete'] and ready['formal_seed']==2025
    # The public package preserves evaluation CSVs and seal JSON. Rendered
    # copies of large per-device tables are optional and can be regenerated.
    for name,sha in ready['files'].items():
        candidate=source/name
        if candidate.suffix in ('.csv','.json') or candidate.exists():
            assert candidate.is_file() and digest(candidate)==sha,name
    entity=pd.read_csv(source/'entity.csv',float_precision='round_trip')
    axes=pd.read_csv(external/'axis_registry.csv',float_precision='round_trip')
    for (panel,task),g in entity.groupby(['panel','task']):
        axis=axes[axes.panel.eq(panel)&axes.task.eq(task)]
        assert len(axis)==1
        for key in ('start','stop','positives'):
            assert g[key].eq(axis.iloc[0][key]).all(),(panel,task,key)
    output.mkdir(parents=True,exist_ok=True)
    for name in ready['files']:
        f=source/name
        if f.suffix!='.csv':continue
        table(output,f.stem,pd.read_csv(f,dtype={'bank':str,'parent':str},float_precision='round_trip'))
    absolutes=pd.read_csv(source/'absolute.csv',float_precision='round_trip')
    names={'M0':'Complete MMA, original objective','R0':'Lag-masked, original objective',
           'M1':'Complete MMA, range constraint','R1':'Lag-masked, range constraint'}
    new=[]
    for row in absolutes.to_dict('records'):
        cell,mode=row['model'].split('_',1)
        new.append(dict(domain=row['domain'],model=names[cell],mode=mode,panel=row['panel'],
            permission=row['permission'],training=row['permission']+'; inherited lawful target-normal scaler statistics; no new target calibration',
            training_seeds=1,seed_scope='Matched development network seed2025',
            entities=row['devices'],context='W192/P16; d64/3; common_channel',availability=row['availability'],
            **{k:row[k] for k in METRICS},**{k+'_sd':np.nan for k in METRICS},
            provenance='This fixed core package, '+row['model']))
    current=pd.DataFrame(new)
    preserved=[]
    for file,rights in [('public_normal.csv','target known-normal training'),
                        ('public_frozen.csv','pretrained/shared-source frozen'),
                        ('mixed_query.csv','mixed-target context references')]:
        f=external/file;v=pd.read_csv(f,float_precision='round_trip')
        keep=['domain','model','mode','panel','training_seeds','seed_scope','entities','context','availability']+sum(([k,k+'_sd'] for k in METRICS),[])
        v=v[keep].copy();v['permission']=rights+'; see original per-row training permissions'
        original=pd.read_csv(f,float_precision='round_trip');v['training']=original['training']
        v['provenance']='Archived external table '+file
        preserved.append(v)
    public=pd.concat([preserved[0],preserved[1],current[current.panel.eq('public')]],ignore_index=True)
    query=pd.concat([preserved[2],current[current.panel.eq('query')]],ignore_index=True)
    publication_table(output,'table1_external_and_core',public)
    publication_table(output,'table2_external_and_core',query)

    mechanism=pd.read_csv(source/'mechanisms.csv',float_precision='round_trip')
    rows=[]
    for (cell,endpoint),g in mechanism.groupby(['cell','endpoint_name']):
        # Compact per-endpoint macro summary. Raw CSV preserves every bank,
        # lag/noise combination and both local/system diagnostics.
        comparison=g['comparison'].mask(g.noise.eq(.1)&g['comparison'].eq('propagated-clean'),'legal-platform-clean')
        for (unit,contrast),part in g.assign(comparison=comparison).groupby(['unit','comparison']):
            rows.append(dict(cell=cell,endpoint=endpoint,unit=unit,comparison=contrast,
                              strata=len(part),AUC_macro=part.AUC.mean(),AUC_min=part.AUC.min(),
                              AUC_max=part.AUC.max()))
    table(output,'table4_mechanism_summary',rows)
    write(output/'csv_publication.json',dict(source_manifest=digest(source/'publication_ready.json'),
        axes=digest(external/'axis_registry.csv'),no_forward_or_training=True,
        external={f:digest(external/f) for f in ['public_normal.csv','public_frozen.csv','mixed_query.csv']},
        note='Historical three-seed rows and current one-seed rows retain separate identities; no strict cross-seed pairing. CATCH native-tail intersection supplements remain separate.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');p.add_argument('--audit-training',action='store_true')
    p.add_argument('--publish-from',type=Path);p.add_argument('--external',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.audit_training:print(validate_training());raise SystemExit(0)
    if a.publish_from:
        if not (a.external and a.output):p.error('CSV publication requires --external and --output')
        publish_from_csv(a.publish_from,a.external,a.output);raise SystemExit(0)
    if a.wait:
        while not all(Path(j['output']).exists() for j in jobs()):
            if list((ROOT/'queue').glob('*.failed.json')):raise RuntimeError('Repair registered failures before finalizing')
            time.sleep(30)
    collect()
