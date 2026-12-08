"""Disposable same-Z, same-Adam mixed-update counterfactuals. No label access."""
import copy,json,time
import torch
from .projection_run import ROOT,SEED,MICRO,path,arm,term,calibrate,state_equal
from .projection_contract import current_copy,projection_terms
from .data import Source,Target,write,digest
from . import engine as E

def run(cell):
    dst=ROOT/cell/'target_update_probe.json'
    if dst.exists():return
    E.configure(SEED+44000);src=Source();cal=calibrate();parent=path(cell)/'selected.pt';m,_=E.load(parent)
    plan,sha=src.schedule(SEED,'adapt',2000,8);rows=[]
    for task in ('PSM','SWAT'):
        target=Target(task);x=target.get(target.plan['u'][0]);updates={};losses={};grads={}
        initial={n:p.detach().clone() for n,p in m.named_parameters()}
        for add in (False,True):
            mm=copy.deepcopy(m).train();snap=current_copy(mm)
            opt=torch.optim.AdamW(mm.parameters(),lr=1e-4,weight_decay=1e-4)
            torch.manual_seed(SEED*1000000)
            terms=[]
            for j in range(0,len(x),MICRO):
                g=torch.Generator(device='cuda').manual_seed(90000000+j)
                q,st=term(mm,snap,x[j:j+MICRO],g,cal['a0'],False)
                terms.append(q*MICRO/len(x))
            target_loss=sum(terms)
            if add:target_loss.backward()
            for d in range(2):
                torch.manual_seed(SEED*1000000+d+1)
                for j in range(0,8,MICRO):
                    xx=torch.as_tensor(src.windows(d,plan[f'id{d}'][0,j:j+MICRO],plan[f'end{d}'][0,j:j+MICRO]),device='cuda')
                    g=torch.Generator(device='cuda').manual_seed(91000000+d*10+j)
                    q,_=term(mm,snap,xx,g,cal['a0'],True);(q*.25).backward()
            grads[str(add)]={n:p.grad.detach().clone() for n,p in mm.named_parameters() if p.grad is not None}
            norm=float(torch.nn.utils.clip_grad_norm_(mm.parameters(),1.,error_if_nonfinite=True));opt.step()
            updates[str(add)]={n:p.detach()-initial[n] for n,p in mm.named_parameters()}
            losses[str(add)]=dict(target_J=float(target_loss.detach()),preclip_norm=norm,
                snapshot_no_gradient=all(p.grad is None for p in snap.parameters()))
        groups={}
        for group in ('encoder','read','head'):
            names=[n for n in initial if n.startswith(group+'.')]
            if names:groups[group]=float(torch.stack([(updates['True'][n]-updates['False'][n]).square().sum() for n in names]).sum().sqrt())
        a=torch.cat([grads['False'].get(n,torch.zeros_like(p)).flatten() for n,p in m.named_parameters()]);b=torch.cat([grads['True'].get(n,torch.zeros_like(p)).flatten() for n,p in m.named_parameters()]);j=b-a
        rows.append(dict(task=task,losses=losses,update_difference_groups=groups,
            source_gradient_norm=float(a.norm()),target_gradient_norm=float(j.norm()),
            source_target_cosine=float(torch.dot(a,j)/(a.norm()*j.norm()).clamp_min(1e-30)),
            identical_source_plan=sha,identical_target_plan=target.identity['plan'],Adam_lr=1e-4,
            Adam_state='identical fresh zero moments/steps; copies discarded; no formal update replayed'))
    write(dst,dict(cell=cell,parent_sha=digest(parent),rows=rows,no_formal_weights_written=True,query_labels_read=False))

if __name__=='__main__':
    pending={'M1','R1'}
    while pending:
        for cell in sorted(pending.copy()):
            if (path(cell)/'done.json').exists():run(cell);pending.remove(cell)
        if pending:time.sleep(20)
