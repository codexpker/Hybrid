"""Diagnostics for the registered read-parameter permission intervention.

Only the read parameters are frozen; its ordinary forward and backward stay live.
This module never imports QUERY labels or changes the deployed score.
"""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from .data import write,digest,gather
from .model import evaluation_masks

def module_hash(module):
    h=hashlib.sha256()
    for n,v in module.state_dict().items():
        h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def parameter_copy(module):
    return {n:p.detach().cpu().clone() for n,p in module.named_parameters()}

class PermissionMonitor:
    def __init__(self,m,opt,src,target,nfit,nselect,normal_plan,dst,parent,mode):
        self.m,self.opt,self.dst=m,opt,Path(dst)
        self.parent,self.mode=Path(parent),mode
        self.read_hash=module_hash(m.read)
        initial=torch.load(self.dst/"initial.pt",map_location="cpu",weights_only=False)["model"]
        self.start={g:{n:initial[g+"."+n].clone() for n,p in getattr(m,g).named_parameters()} for g in ("encoder","head")}
        self.panels={}
        for d,name in enumerate(("TEP","HAI")):
            rows=src.panel("select",d,32)[:4]
            self.panels[name]=torch.as_tensor(src.windows(d,[r[0] for r in rows],[r[1] for r in rows],"select"),device="cuda")
        if target is not None:
            if nfit is not None:
                self.panels["target_FIT"]=gather(nfit,normal_plan[0,:4])
                ends=np.linspace(191,len(nselect)-1,4).astype("int64")
                self.panels["target_SELECT"]=gather(nselect,ends)
                archived=Path("results/lag_masked_v1/models/2025/full")/("N_"+target.task)/"normal_plan.npy"
                assert np.array_equal(np.load(archived),normal_plan),"Normal exposure changed"
            else:self.panels["target_U_FIT"]=target.get(target.plan["u"][0,:4])
        self.input_hashes={n:hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest() for n,x in self.panels.items()}
        ids={id(p) for g in opt.param_groups for p in g["params"]}
        assert not any(p.requires_grad or id(p) in ids for p in m.read.parameters())
        assert all(id(p) in ids for n,p in m.named_parameters() if not n.startswith("read."))
        self.witness=dict(update_rule="freeze_read",read_parameters=sum(p.numel() for p in m.read.parameters()),
            optimized_parameters=sum(p.numel() for n,p in m.named_parameters() if p.requires_grad),
            read_before=self.read_hash,read_excluded_from_optimizer=True,
            parent=digest(parent),input_hashes=self.input_hashes,target_forward_absent=mode=="S")
        self.gradients=[];self.hook=None

    def begin(self,step):
        if step==0:
            source=torch.load(self.parent,map_location="cpu",weights_only=False)["model"]
            assert all(torch.equal(v.cpu(),source[n]) for n,v in self.m.state_dict().items())
            assert not self.opt.state,"Target Adam must start fresh"
            # The flag/optimizer cannot alter the function. Compare real eval forwards
            # under both flag settings, then restore the registered permission.
            self.m.eval()
            x=self.panels["HAI"]
            with torch.inference_mode():
                frozen=self.m.score(x)
                self.m.read.requires_grad_(True)
                all_params=self.m.score(x)
                self.m.read.requires_grad_(False)
            error=float((frozen-all_params).abs().max())
            assert error<1e-6
            self.witness.update(zero_step_score_error=error,zero_step_all_state_equal=True,fresh_adam=True)
            # Differentiate only read output with respect to its actual encoder
            # input, to distinguish this path from the parallel bypass gradient.
            mask=evaluation_masks(x.shape[-1],x.device)[0][None].expand(len(x),-1,-1)
            patches=x.transpose(1,2).unflatten(-1,(12,16))
            masked=patches.masked_fill(mask[...,None],0)
            hidden=self.m.encoder(masked,output_hidden_states=False).last_hidden_state
            valid=(~mask)[...,None].expand(-1,-1,-1,16).flatten(-2)
            delta=self.m.read(hidden,masked.flatten(-2),valid)
            path_grad=torch.autograd.grad(delta.square().mean(),hidden)[0]
            assert float(path_grad.norm())>0
            self.witness["isolated_read_to_hidden_gradient_norm"]=float(path_grad.norm())
            self.panel(0)
            write(self.dst/"permission_initial.json",self.witness)
        else:
            self.witness=json.loads((self.dst/"permission_initial.json").read_text())
            assert self.witness["read_before"]==self.read_hash
        # The tensor hook observes the real backward *through* read. No detach,
        # no alternate forward and no diagnostic backward on the official trajectory.
        def see(module,args):
            if not torch.is_grad_enabled():return
            hidden=args[0]
            assert hidden.requires_grad
            hidden.register_hook(lambda g:self.gradients.append(float(g.norm())))
        self.hook=self.m.read.register_forward_pre_hook(see)

    def before_update(self,step):
        if self.hook is None:return
        assert self.gradients and max(self.gradients)>0
        assert all(p.grad is None for p in self.m.read.parameters())
        self.witness["gradient_through_read_to_encoder_norms"]=self.gradients
        self.witness["first_observed_step"]=step+1
        self.witness["clipped_group_gradient_norms"]={g:float(torch.sqrt(sum(p.grad.square().sum() for p in getattr(self.m,g).parameters() if p.grad is not None))) for g in ("encoder","head")}
        self.hook.remove();self.hook=None

    def after_update(self,step):
        if step+1 in (1,1000,2000):
            assert module_hash(self.m.read)==self.read_hash
            write(self.dst/("parameter_change_"+str(step+1)+".json"),self.changes())
            self.panel(step+1)

    def changes(self):
        return {g:float(torch.sqrt(sum((p.detach().cpu()-self.start[g][n]).square().sum() for n,p in getattr(self.m,g).named_parameters()))) for g in ("encoder","head")}

    @torch.inference_mode()
    def panel(self,step):
        was=self.m.training;self.m.eval();values={};errors=[]
        frames=[]
        hook=self.m.read.register_forward_pre_hook(lambda module,args:frames.append(args[0]))
        try:
            for name,x in self.panels.items():
                b,delta,scores=[],[],[]
                for mask in evaluation_masks(x.shape[-1],x.device):
                    frames.clear();mask=mask[None].expand(len(x),-1,-1)
                    o=self.m(x,mask,loss=False)
                    bypass=torch.where(mask[...,None],self.m.head(frames[0]),self.m.head(frames[1]))
                    d=o["reconstruction"]-bypass
                    errors.append(float((bypass+d-o["reconstruction"]).abs().max()))
                    b.append(bypass[:,:,-1]);delta.append(d[:,:,-1]);scores.append(o["score"])
                for field,items in (("b",b),("Delta",delta),("score",scores)):
                    values[name+"_"+field]=torch.stack(items).mean(0).cpu().numpy()
            np.savez_compressed(self.dst/("fixed_panel_"+str(step)+".npz"),**values)
            write(self.dst/("fixed_panel_"+str(step)+".json"),dict(step=step,input=self.input_hashes,
                quantities="five-mask mean last16 per-variable b/Delta; original deployed system score",
                max_prediction_identity_error=max(errors),bank=digest(self.dst/("fixed_panel_"+str(step)+".npz"))))
        finally:
            hook.remove();self.m.train(was)

    def finish(self,step):
        assert module_hash(self.m.read)==self.read_hash
        changes=self.changes();assert all(v>0 for v in changes.values())
        self.witness.update(read_after=module_hash(self.m.read),read_unchanged=True,
            encoder_head_l2_changes=changes,steps=step,
            caveat="Frozen read weights do not freeze Delta: encoder inputs and head remain live")
        write(self.dst/"permission_final.json",self.witness)
