"""Registered seed2025 normal-range experiment. No label imports in training."""
import argparse,contextlib,copy,json,math,time,os,gc,traceback
from pathlib import Path
import numpy as np
import torch
from . import engine as E
from .data import Source,Target,tasks,write,digest
from .model import MaskedDetector,mask_pair
from .projection_contract import (current_copy,refresh_copy,reconstruct,
    source_fourier_proposals,projection_terms)

ROOT=Path('results/lag_masked_projection_v1')
SEED=2025
MICRO=4  # Exact inherited statistical microbatch; never change for throughput.

def arm(cell):return 'base' if cell=='M1' else 'full'
def path(cell,mode='source',task=None):
    return ROOT/cell/'models'/str(SEED)/arm(cell)/(mode+('_'+task if task else ''))

def initialize(cell):
    E.configure(SEED)
    model=MaskedDetector(arm(cell)).cuda()
    warm=E.model_path(SEED,'base','warm')/'selected.pt'
    base,_=E.load(warm)
    missing=model.load_state_dict(base.state_dict(),strict=False)
    assert not missing.unexpected_keys and all(k.startswith('read.') for k in missing.missing_keys)
    return model,warm

def state_equal(a,b):
    return all(torch.equal(v.detach().cpu(),b.state_dict()[k].detach().cpu()) for k,v in a.state_dict().items())

def calibrate():
    dst=ROOT/'calibration.json'
    if dst.exists():return json.loads(dst.read_text())
    start=time.perf_counter();src=Source();m,warm=initialize('M1');m.eval();rows=[];mse=[]
    with torch.no_grad():
        for d in range(2):
            records=src.groups['fit'][d];eligible=[i for i,r in enumerate(records) if len(r)>=192]
            panel=[]
            for j in range(256):
                rec=eligible[j%len(eligible)];r=records[rec]
                # Stratified deterministic selection, exactly 256 per source.
                occurrence=j//len(eligible);total=(255-(j%len(eligible)))//len(eligible)+1
                end=int(np.linspace(191,len(r)-1,total)[occurrence]);panel.append((rec,end))
            for j in range(0,256,MICRO):
                z=panel[j:j+MICRO];x=torch.as_tensor(src.windows(d,[v[0] for v in z],[v[1] for v in z]),device='cuda')
                g=torch.Generator(device='cuda').manual_seed(704100+d*10000+j)
                mask=mask_pair(len(x),x.shape[-1],g,device='cuda')
                r=reconstruct(m,x,mask);v=(x-r).square().flatten(1).mean(1).cpu().tolist()
                mse.extend(v);rows.extend(dict(domain=d,record=a,end=b,mse=c,mask_seed=704100+d*10000+j) for (a,b),c in zip(z,v))
    a0=float(np.median(mse));assert np.isfinite(a0) and a0>=0
    result=dict(a0=a0,cap=max(1.1*a0,1e-6),warm=str(warm),warm_sha=digest(warm),
        count_per_source=256,statistical_microbatch=MICRO,windows=rows,seconds=time.perf_counter()-start,
        permission='normal SOURCE FIT only; common warm model, fixed once')
    write(dst,result);return result

def audit():
    src=Source();cal=calibrate();rows=[]
    for cell,oldarm in [('M1','base'),('R1','full')]:
        m,warm=initialize(cell);old=E.model_path(SEED,oldarm)/'initial.pt'
        initial=torch.load(old,map_location='cpu',weights_only=False)
        assert state_equal(m, type('State',(),{'state_dict':lambda self:initial['model']})())
        _,sha=src.schedule(SEED,'extend',4000,16)
        assert initial['plan']==sha and initial['parent']==str(warm)
        selected=torch.load(E.model_path(SEED,oldarm)/'selected.pt',map_location='cpu',weights_only=False)
        curve=json.loads((E.model_path(SEED,oldarm)/'curve.json').read_text())
        assert selected['step']==min(curve,key=lambda v:v['select'])['step']
        assert (E.model_path(SEED,oldarm)/'done.json').exists()
        for mode in ['U','S']:
            for task in (tasks() if mode=='U' else [None]):
                p=E.model_path(SEED,oldarm,mode,task)/'done.json';q=json.loads(p.read_text())
                assert q['steps']==2000
        rows.append(dict(cell=cell,reference=oldarm,initial_equal=True,source_plan=sha,
            warm_sha=cal['warm_sha'],selected_step=selected['step'],selected_sha=digest(E.model_path(SEED,oldarm)/'selected.pt'),
            old_U_S_complete=True,training_microbatch=MICRO,source_batch=16,
            source_random_rule='2025*100000+step*100+domain*10+micro_start',
            target_random_rule='2025*1000000+step*10; source reset +domain+1',
            source_select='two-source mean L0; every200 including0; strict smaller only',
            score='unchanged model.score, five masks; public/QUERY union'))
    write(ROOT/'reuse_audit.json',dict(rows=rows,new_training=94,new_core_banks=210,calibration=digest(ROOT/'calibration.json')))
    return rows

def term(model,snapshot,x,g,a0,normal,mask=None):
    # For source, sample mask/dropout in the SAME order as original forward.
    if mask is None:mask=mask_pair(len(x),x.shape[-1],device=x.device)
    base=model(x,mask) if normal else None
    z=source_fourier_proposals(x,g) if normal else x
    q=projection_terms(model,snapshot,z,mask,a0)
    if not normal:
        # J is deterministic, but subsequent target masks must follow the exact
        # archived ordinary-forward RNG plan, including its dropout draws.
        from .projection_rng import preserve_normal_dropout_rng
        preserve_normal_dropout_rng(model,x,mask)
    with torch.no_grad():
        distance=(q['first'].detach()-q['second_live'].detach()).abs().flatten(1).mean(1)/q['cap']
        stats=dict(I=float(q['idem'].detach()),T=float(q['tight'].detach()),J=float(q['loss'].detach()),
            distance_over_cap_mean=float(distance.mean()),distance_over_cap_max=float(distance.max()),
            saturation_fraction=float((distance>3).float().mean()),
            base=float(base['loss'].detach()) if base is not None else None,
            mse=float(base['mse'].detach()) if base is not None else None)
    loss=q['loss']+(base['loss'] if base is not None else 0.)
    return loss,stats

def real_checks():
    cal=calibrate();src=Source();rows=[];started=time.perf_counter()
    for cell in ('M1','R1'):
        m,_=initialize(cell);snapshot=current_copy(m);m.train()
        plan,_=src.schedule(SEED,'extend',4000,16)
        for role in ('source0','source1','PSM_U_FIT','SWAT_U_FIT'):
            if role.startswith('source'):
                d=int(role[-1]);x=torch.as_tensor(src.windows(d,plan[f'id{d}'][0,:4],plan[f'end{d}'][0,:4]),device='cuda')
            else:x=Target(role.split('_')[0]).get(Target(role.split('_')[0]).plan['u'][0,:4])
            torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
            torch.manual_seed(7712025);g=torch.Generator(device='cuda').manual_seed(7722025)
            mask=mask_pair(len(x),x.shape[-1],device='cuda');z=source_fourier_proposals(x,g) if role.startswith('source') else x
            q=projection_terms(m,snapshot,z,mask,cal['a0']);base=m(x,mask)['loss'] if role.startswith('source') else None
            params=list(m.parameters());parts={}
            for name,loss in [('I',q['idem']),('T',q['tight']),('J',q['loss'])]+([('normal',base)] if base is not None else []):
                gs=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
                parts[name]=float(torch.stack([v.square().sum() for v in gs if v is not None]).sum().sqrt())
            distance=(q['first'].detach()-q['second_live'].detach()).abs().flatten(1).mean(1)/q['cap']
            assert torch.isfinite(q['loss'])
            # Matched fresh Adam states; only disposable copies receive updates.
            delta={};initial={k:v.detach().clone() for k,v in m.named_parameters()}
            gradients=[]
            for add in (False,True):
                mm=copy.deepcopy(m);ss=current_copy(mm);oo=torch.optim.AdamW(mm.parameters(),lr=1e-3,weight_decay=1e-4)
                torch.manual_seed(7712025)
                if base is not None:
                    gg=torch.Generator(device='cuda').manual_seed(7722025)
                    if add:ll,st=term(mm,ss,x,gg,cal['a0'],True,mask)
                    else:ll=mm(x,mask)['loss']
                else:
                    ll=projection_terms(mm,ss,x,mask,cal['a0'])['loss'] if add else sum(p.sum()*0 for p in mm.parameters())
                ll.backward()
                if base is None:
                    # Identical source replay on both sides: target-J versus
                    # deletion of target-J, not a misleading update-versus-zero.
                    pp,_=src.schedule(SEED,'adapt',2000,8)
                    for d in range(2):
                        torch.manual_seed(SEED*1000000+d+1)
                        for j in range(0,8,MICRO):
                            xx=torch.as_tensor(src.windows(d,pp[f'id{d}'][0,j:j+MICRO],pp[f'end{d}'][0,j:j+MICRO]),device='cuda')
                            gg=torch.Generator(device='cuda').manual_seed(91000000+d*10+j)
                            sl,_=term(mm,ss,xx,gg,cal['a0'],True)
                            (sl*.25).backward()
                torch.nn.utils.clip_grad_norm_(mm.parameters(),1.);oo.step()
                delta[str(add)]={k:v.detach()-initial[k] for k,v in mm.named_parameters()}
            diff=float(torch.stack([(delta['True'][k]-delta['False'][k]).square().sum() for k in initial]).sum().sqrt())
            groups={g:float(torch.stack([(delta['True'][k]-delta['False'][k]).square().sum() for k in initial if k.startswith(g+'.')]).sum().sqrt()) for g in ('encoder','head')}
            if m.read is not None:groups['read']=float(torch.stack([(delta['True'][k]-delta['False'][k]).square().sum() for k in initial if k.startswith('read.')]).sum().sqrt())
            torch.cuda.synchronize()
            rows.append(dict(cell=cell,role=role,shape=list(x.shape),parts=parts,
                I=float(q['idem'].detach()),T=float(q['tight'].detach()),cap=float(q['cap']),
                d_over_a=distance.cpu().tolist(),saturation=float((distance>3).float().mean()),
                actual_update_difference_l2=diff,group_update_differences=groups,
                target_comparison_includes_identical_source_replay=base is None,
                optimizer_state='identical newly created AdamW, zero moments/steps; no historical state claimed',
                peak_bytes=torch.cuda.max_memory_allocated(),seconds=time.perf_counter()-t))
            del q,mm,ss,oo
    write(ROOT/'real_checks.json',dict(rows=rows,calibration=digest(ROOT/'calibration.json'),seconds=time.perf_counter()-started,
        no_probe_update_written_to_training=True,source_label_permissions=True,target_labels_read=False))
    return rows

def training(cell,mode='source',task=None):
    dst=path(cell,mode,task)
    if (dst/'done.json').exists():return
    src=Source();cal=calibrate();a0=cal['a0'];is_source=mode=='source';count=4000 if is_source else 2000
    if is_source:m,warm=initialize(cell);parent=warm
    else:
        E.configure(SEED+44000);parent=path(cell)/'selected.pt';m,_=E.load(parent)
    snapshot=current_copy(m);opt=torch.optim.AdamW(m.parameters(),lr=1e-3 if is_source else 1e-4,weight_decay=1e-4)
    plan,sha=src.schedule(SEED,'extend' if is_source else 'adapt',count,16 if is_source else 8)
    target=Target(task) if task else None;dst.mkdir(parents=True,exist_ok=True)
    begin=0;best=math.inf;curve=[];start=time.perf_counter()
    if (dst/'latest.pt').exists():
        z=torch.load(dst/'latest.pt',map_location='cpu',weights_only=False);assert z['plan']==sha and z['a0']==a0
        m.load_state_dict(z['model']);opt.load_state_dict(z['optimizer']);begin=z['step']
        if is_source:
            curve=json.loads((dst/'curve.json').read_text());best=min(r['select'] for r in curve)
        start-=z.get('elapsed',0.)
    else:E.save(dst/'initial.pt',m,opt,0,parent=str(parent),plan=sha,a0=a0)
    panels=[src.panel('select',d) for d in range(2)]
    for step in range(begin,count+1):
        if is_source and step%200==0:
            m.eval();v=[E.source_loss(m,src,panels[d],d,MICRO) for d in range(2)]
            avg=float(np.mean([a[0] for a in v]));row=dict(step=step,select=avg,
                TEP_loss=float(v[0][0]),HAI_loss=float(v[1][0]),TEP_mse=float(v[0][1]),HAI_mse=float(v[1][1]),seconds=time.perf_counter()-start)
            curve.append(row);write(dst/'curve.json',curve)
            if avg<best:best=avg;E.save(dst/'selected.pt',m,opt,step,parent=str(parent),plan=sha,a0=a0,select=avg)
            E.save(dst/'latest.pt',m,opt,step,parent=str(parent),plan=sha,a0=a0,elapsed=time.perf_counter()-start)
            print(json.dumps(dict(cell=cell,mode=mode,**row)),flush=True)
        if step==count:break
        m.train();refresh_copy(snapshot,m);opt.zero_grad(set_to_none=True);stats=[]
        if target is not None:
            torch.manual_seed(SEED*1000000+step*10)
            x=target.get(target.plan['u'][step])
            for j in range(0,len(x),MICRO):
                v=x[j:j+MICRO]
                if mode=='U_copy':
                    out=m(v);loss=out['loss'];st=dict(base=float(loss.detach()),mse=float(out['mse'].detach()))
                else:
                    g=torch.Generator(device='cuda').manual_seed(90000000+step*100+j)
                    loss,st=term(m,snapshot,v,g,a0,False)
                (loss*len(v)/len(x)).backward();stats.append(dict(role='target',**st))
        for d in range(2):
            n=16 if is_source else 8
            if not is_source:torch.manual_seed(SEED*1000000+step*10+d+1)
            for j in range(0,n,MICRO):
                if is_source:torch.manual_seed(SEED*100000+step*100+d*10+j)
                x=torch.as_tensor(src.windows(d,plan[f'id{d}'][step,j:j+MICRO],plan[f'end{d}'][step,j:j+MICRO]),device='cuda')
                g=torch.Generator(device='cuda').manual_seed(91000000+step*100+d*10+j)
                loss,st=term(m,snapshot,x,g,a0,True)
                (loss*.5*len(x)/n).backward();stats.append(dict(role='source'+str(d),**st))
        assert all(p.grad is None for p in snapshot.parameters())
        grad=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True));opt.step()
        if step==0 or (step+1)%100==0:
            row=dict(step=step+1,seconds=time.perf_counter()-start,grad=grad,parts=stats)
            with (dst/'fit.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(dict(cell=cell,mode=mode,task=task,**row)),flush=True)
            E.save(dst/'latest.pt',m,opt,step+1,parent=str(parent),plan=sha,a0=a0,elapsed=time.perf_counter()-start)
    E.save(dst/'final.pt',m,opt,count,parent=str(parent),plan=sha,a0=a0)
    selected=torch.load(dst/('selected.pt' if is_source else 'final.pt'),map_location='cpu',weights_only=False)
    write(dst/'done.json',dict(cell=cell,mode=mode,task=task,steps=count,selected=selected['step'],
        selected_sha=digest(dst/('selected.pt' if is_source else 'final.pt')),plan=sha,a0=a0,
        parent=str(parent),parent_sha=digest(parent),seconds=time.perf_counter()-start,seed=SEED,
        snapshot='synced once per logical step; input Jacobian live; no optimizer',micro=MICRO,
        score_unchanged=True,query_labels_read=False,parameters=sum(p.numel() for p in m.parameters())))

@contextlib.contextmanager
def routes(cell):
    from . import mechanism
    old=E.run_root;oldm=mechanism.run_root
    E.run_root=lambda update_rule='all':ROOT/cell
    mechanism.run_root=E.run_root
    try:yield
    finally:E.run_root=old;mechanism.run_root=oldm

def jobs():
    rows=[]
    for cell in ('M1','R1'):
        source=str(path(cell)/'done.json')
        rows.append(dict(id=cell+'_source',kind='source',cell=cell,mode='source',task=None,need=[],output=source))
        # Each cell releases downstream tasks as soon as its source is complete.
        for mode in (('S','U','U_copy') if cell=='R1' else ('S','U')):
            for task in ([None] if mode=='S' else tasks()):
                tag=mode+('_'+task if task else '')
                done=str(path(cell,mode,task)/'done.json')
                rows.append(dict(id=cell+'_fit_'+tag,kind='fit',cell=cell,mode=mode,task=task,need=[source],output=done))
                if task:
                    rows.append(dict(id=cell+'_score_'+tag,kind='score',cell=cell,mode=mode,task=task,need=[done],output=str(ROOT/cell/'banks'/str(SEED)/arm(cell)/task/mode/'receipt.json')))
                rows.append(dict(id=cell+'_mechanism_'+tag,kind='mechanism',cell=cell,mode=mode,task=task,need=[done],output=str(ROOT/cell/'mechanisms'/str(SEED)/arm(cell)/tag/'receipt.json')))
        for task in tasks():
            for mode in ('Z','S'):
                done=source if mode=='Z' else str(path(cell,'S')/'done.json')
                rows.append(dict(id=cell+'_score_'+mode+'_'+task,kind='score',cell=cell,mode=mode,task=task,need=[done],output=str(ROOT/cell/'banks'/str(SEED)/arm(cell)/task/mode/'receipt.json')))
        rows.append(dict(id=cell+'_mechanism_Z',kind='mechanism',cell=cell,mode='Z',task=None,need=[source],output=str(ROOT/cell/'mechanisms'/str(SEED)/arm(cell)/'Z'/'receipt.json')))
    # Prioritize both sources, then fits/scores without waiting for target metrics.
    return sorted(rows,key=lambda r:0 if r['kind']=='source' else 1)

def worker(index):
    import fcntl
    from . import mechanism
    q=ROOT/'queue';q.mkdir(parents=True,exist_ok=True);spec=jobs()
    while True:
        selected=None;handle=None
        for job in spec:
            if Path(job['output']).exists() or (q/(job['id']+'.failed.json')).exists():continue
            if not all(Path(v).exists() for v in job['need']):continue
            f=(q/(job['id']+'.lock')).open('a+')
            try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:f.close();continue
            if Path(job['output']).exists():f.close();continue
            selected,handle=job,f;break
        if selected is None:
            if all(Path(v['output']).exists() for v in spec):return
            if list(q.glob('*.failed.json')):return
            time.sleep(15);continue
        job=selected;started=time.perf_counter()
        write(q/f'worker{index}.json',dict(job=job['id'],started=time.time(),pid=os.getpid()))
        try:
            if job['kind'] in ('fit','source'):training(job['cell'],job['mode'],job['task'])
            else:
                with routes(job['cell']):
                    if job['kind']=='score':E.score_target(SEED,arm(job['cell']),job['mode'],job['task'],batch=64)
                    else:mechanism.run(SEED,arm(job['cell']),job['mode'],job['task'])
            assert Path(job['output']).exists()
            write(q/(job['id']+'.completed.json'),dict(job=job,seconds=time.perf_counter()-started,worker=index))
        except Exception:
            write(q/(job['id']+'.failed.json'),dict(job=job,error=traceback.format_exc(),seconds=time.perf_counter()-started));raise
        finally:
            handle.close();gc.collect();torch.cuda.empty_cache()

def status():
    spec=jobs();return dict(total=len(spec),by_kind={k:dict(planned=sum(j['kind']==k for j in spec),complete=sum(j['kind']==k and Path(j['output']).exists() for j in spec)) for k in ('source','fit','score','mechanism')},failed=[str(p) for p in (ROOT/'queue').glob('*.failed.json')])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true');p.add_argument('--check',action='store_true');p.add_argument('--worker',type=int);p.add_argument('--status',action='store_true');a=p.parse_args()
    if a.audit:print(json.dumps(audit()))
    elif a.check:print(json.dumps(real_checks()))
    elif a.status:print(json.dumps(status()))
    elif a.worker is not None:worker(a.worker)
    else:p.error('audit, worker, or status required')
