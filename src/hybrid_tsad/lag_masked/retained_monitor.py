"""Read-only witnesses on fixed panels; never alter adaptation gradients/RNG."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from .data import write,digest
from .model import evaluation_masks
from .retained_model import state_digest


class RetainedMonitor:
    def __init__(self,m,opt,src,target,dst,parent,mode):
        self.m,self.opt,self.dst=m,opt,Path(dst)
        self.parent,self.mode=Path(parent),mode
        self.before=state_digest(m.teacher)
        initial=torch.load(self.dst/"initial.pt",map_location="cpu",weights_only=False)["model"]
        self.start={g:{n:initial["student."+g+"."+n].clone()
                       for n,p in getattr(m.student,g).named_parameters()}
                    for g in ("encoder","head")}
        self.panels={}
        for d,name in enumerate(("TEP","HAI")):
            rows=src.panel("select",d,32)[:4]
            self.panels[name]=torch.as_tensor(src.windows(d,[r[0] for r in rows],
                                [r[1] for r in rows],"select"),device="cuda")
        if target is not None:self.panels["target_U_FIT"]=target.get(target.plan["u"][0,:4])
        self.inputs={n:hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest() for n,x in self.panels.items()}
        ids={id(p) for g in opt.param_groups for p in g["params"]}
        assert all(not p.requires_grad and id(p) not in ids for p in m.teacher.parameters())
        assert all(p.requires_grad and id(p) in ids for p in m.student.parameters())
        self.witness=dict(update_rule="retain_increment",source_sha256=digest(parent),
            teacher_before=self.before,teacher_excluded_from_optimizer=True,
            panel_inputs=self.inputs,target_forward_absent=mode=="S",computation=m.computation_contract())
        self.first_gradient_recorded=False

    def begin(self,step):
        if step==0:
            source=torch.load(self.parent,map_location="cpu",weights_only=False)["model"]
            assert all(torch.equal(v.cpu(),source[n]) for n,v in self.m.teacher.state_dict().items())
            assert all(torch.equal(v.cpu(),source[n]) for n,v in self.m.student.state_dict().items())
            assert not self.opt.state
            self.m.eval()
            with torch.inference_mode():
                x=self.panels["HAI"]
                a=self.m.score(x);b=self.m.teacher.score(x)
                error=float((a-b).abs().max())
                torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
            self.witness.update(fresh_adam=True,initial_student_and_teacher_exact_source=True,
                                zero_step_score_max_error=error)
            self.panel(0)
            write(self.dst/"retained_initial.json",self.witness)
        else:
            self.witness=json.loads((self.dst/"retained_initial.json").read_text())
            assert self.before==self.witness["teacher_before"]

    def before_update(self,step):
        assert not self.m.teacher.training
        assert all(p.grad is None for p in self.m.teacher.parameters())
        if not self.first_gradient_recorded:
            grads={g:float(torch.sqrt(sum(p.grad.square().sum() for p in getattr(self.m.student,g).parameters()
                                         if p.grad is not None))) for g in ("encoder","head")}
            assert all(v>0 for v in grads.values())
            self.witness.update(first_observed_step=step+1,clipped_gradient_norms=grads)
            self.first_gradient_recorded=True

    def after_update(self,step):
        if step+1 in (1,1000,2000):
            assert state_digest(self.m.teacher)==self.before
            self.panel(step+1)

    @torch.inference_mode()
    def panel(self,step):
        was=self.m.training;self.m.eval();values={}
        try:
            for name,x in self.panels.items():
                b,d,s=[],[],[]
                for mask in evaluation_masks(x.shape[-1],x.device):
                    mask=mask[None].expand(len(x),-1,-1)
                    out=self.m(x,mask,details=True,loss=False)
                    one,two=out["views"]
                    base=torch.where(mask[...,None],one["base"],two["base"])
                    delta=torch.where(mask[...,None],one["source_delta"],two["source_delta"])
                    torch.testing.assert_close(base+delta,out["reconstruction"],atol=0,rtol=0)
                    b.append(base[:,:,-1]);d.append(delta[:,:,-1]);s.append(out["score"])
                for field,items in (("b",b),("Delta_Z",d),("score",s)):
                    values[name+"_"+field]=torch.stack(items).mean(0).cpu().numpy()
            path=self.dst/("fixed_panel_"+str(step)+".npz")
            np.savez_compressed(path,**values)
            write(path.with_suffix(".json"),dict(step=step,input=self.inputs,bank=digest(path),
                quantities="Five-mask mean last16 variable base/Delta_Z and original formal score"))
            zero=self.dst/"fixed_panel_0.npz"
            if step:
                with np.load(zero) as z:
                    error=max(float(np.max(np.abs(values[k]-z[k]))) for k in values if k.endswith("Delta_Z"))
                assert error==0,"Frozen source increment changed on the same input/masks"
        finally:self.m.train(was)

    def finish(self,step):
        assert state_digest(self.m.teacher)==self.before
        changes={g:float(torch.sqrt(sum((p.detach().cpu()-self.start[g][n]).square().sum()
                         for n,p in getattr(self.m.student,g).named_parameters()))) for g in ("encoder","head")}
        assert all(v>0 for v in changes.values())
        self.witness.update(teacher_after=state_digest(self.m.teacher),teacher_unchanged=True,
            teacher_gradients_none=True,student_update_l2=changes,steps=step,
            computation=self.m.computation_contract(),fixed_panel_increment_max_error=0)
        write(self.dst/"retained_witness.json",self.witness)
