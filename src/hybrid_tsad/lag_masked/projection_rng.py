"""Preserve original MMA mask/dropout RNG consumption for eval-mode J.

Only disposable zero tensors replay existing Dropout calls; no data, loss,
trainable parameter, teacher, coefficient or deployment computation is added.
"""
import torch
from torch import nn
from torch.nn import functional as F


def _state(x):
    return torch.cuda.get_rng_state(x.device) if x.is_cuda else torch.get_rng_state()


def _set(x, state):
    if x.is_cuda:torch.cuda.set_rng_state(state,x.device)
    else:torch.set_rng_state(state)


def _replay(plan,x):
    for shape,stride,offset,dtype,p,inplace,grad in plan:
        size=offset+1+sum((n-1)*s for n,s in zip(shape,stride))
        storage=torch.zeros(size,device=x.device,dtype=dtype)
        value=storage.as_strided(shape,stride,offset)
        if grad:value.requires_grad_(True)
        F.dropout(value,p=p,training=True,inplace=inplace)


def preserve_normal_dropout_rng(model,x,mask):
    key=(tuple(x.shape),x.dtype,x.device.type,x.device.index)
    cache=getattr(model,'_projection_dropout_plans',{})
    if key not in cache:
        assert not any(isinstance(m,nn.modules.batchnorm._BatchNorm) for m in model.modules())
        before=_state(x);states=[(m,m.training) for m in model.modules()];plan=[];hooks=[]
        def record(module,args):
            y=args[0]
            if module.training and module.p:
                plan.append((tuple(y.shape),tuple(y.stride()),y.storage_offset(),y.dtype,module.p,module.inplace,y.requires_grad))
        try:
            model.train()
            for module in model.modules():
                if isinstance(module,nn.Dropout):hooks.append(module.register_forward_pre_hook(record))
            # Zero-only trace, not an additional exposure to target observations.
            with torch.enable_grad():unused=model(torch.zeros_like(x),mask,loss=False)
            del unused
            expected=_state(x)
            _set(x,before);_replay(plan,x)
            assert torch.equal(expected,_state(x)), 'Uncaptured RNG operation in ordinary forward'
        finally:
            for hook in hooks:hook.remove()
            for module,state in states:module.training=state
            _set(x,before)
        cache[key]=plan;model._projection_dropout_plans=cache
    _replay(cache[key],x)


def verify(model,x,mask):
    model.train();before=_state(x)
    with torch.enable_grad():out=model(x,mask,loss=False)
    del out
    expected=_state(x);_set(x,before)
    preserve_normal_dropout_rng(model,x,mask)
    actual=_state(x);assert torch.equal(expected,actual)
    _set(x,before)
    return dict(shape=list(x.shape),dropout_calls=len(model._projection_dropout_plans[(tuple(x.shape),x.dtype,x.device.type,x.device.index)]),RNG_state_equal=True)
