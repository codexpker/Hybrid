"""Full-QUERY replay of the original visibility-preserving value rotation."""

from contextlib import contextmanager
import time

import numpy as np
import torch

from .attribution import legal_permutation
from .data import Target, digest, write
from .engine import load
from .model import P, evaluation_masks
from .range_confirmation import ARCHIVED, ROOT
from .range_restoration import read


def plan_indices(read_module, hidden):
    """Compile the previous exact rotation once for this fixed view mask."""
    channels, patches = hidden.shape
    lags = read_module.index.shape[1]
    valid = (~hidden)[..., None].expand(channels, patches, P).flatten(-2)[None]
    visibility = (valid[:, :, read_module.index] &
                  read_module.inside[None, None, :, :, None])
    legal = visibility.any(-1).permute(0, 2, 1, 3).flatten(-2)
    # Distinct integer values expose the exact sender permutation from the
    # already sealed legality routine. No observation enters the plan.
    addresses = torch.arange(channels*lags,device=hidden.device)[None,None,None,:,None]
    addresses = addresses.expand(1,patches,1,-1,1)
    indices, counts = legal_permutation(dict(value=addresses, visibility=visibility, legal=legal))
    assert counts.pop("actual_value_changed_candidates") == counts["permuted_candidates"]
    return indices, counts


class Rotation:
    def __init__(self, model, channels, device):
        self.model=model
        self.mask=evaluation_masks(channels, device)
        self.compiled=[tuple(plan_indices(model.read, m) for m in (mask,~mask)) for mask in self.mask]
        self.view = 0
        self.pairs = None

    def hook(self, _module, _inputs, values):
        indices = self.pairs[self.view][0]
        self.view += 1
        return values.gather(-2,indices.expand_as(values))

    @contextmanager
    def installed(self):
        handle = self.model.read.value.register_forward_hook(self.hook)
        try:
            yield self
        finally:
            handle.remove()

    def batch(self, x):
        scores=[]
        for m,pair in zip(self.mask,self.compiled,strict=True):
            self.pairs=pair
            self.view=0
            scores.append(self.model(x,m[None].expand(len(x),-1,-1),loss=False)["score"])
            assert self.view==2
        return torch.stack(scores).mean(0)

    def group_counts(self):
        return {key:sum(counts[key] for pair in self.compiled for _,counts in pair)
                for key in self.compiled[0][0][1]}


@torch.inference_mode()
def score(task):
    target=Target(task)
    lo,hi=target.panels["query"]
    original=ARCHIVED.bank("C",task,"Z")
    original_meta=read(original/"receipt.json")
    assert original_meta["input"]["panels"]["query"]==[lo,hi]
    assert original_meta["input"]["numeric"]==target.identity["numeric"]
    original_archive=original/"scores.npz"
    assert original_meta["bank"]==digest(original_archive)
    path=ARCHIVED.checkpoint("C","Z")
    assert original_meta["parent"]==digest(path)
    model,_=load(path)
    assert model.restore_range and model.arm=="full"
    model.eval()
    rotation=Rotation(model,target.x.shape[-1],"cuda")
    witness=target.get(np.arange(lo,lo+4))
    historical=model.score(witness,permute_legal_value=True)
    unpermuted=model.score(witness)
    with np.load(original_archive) as saved:
        reference_error=float(np.max(np.abs(unpermuted.cpu().numpy()-saved["Z_query"][:4])))
    assert reference_error<2e-6
    dest=ROOT/"permutation"/task
    dest.mkdir(parents=True, exist_ok=True)
    scores=np.empty(hi-lo,dtype="float32")
    start=time.perf_counter()
    with rotation.installed():
        error=float((rotation.batch(witness)-historical).abs().max())
        assert error==0
        for a in range(lo,hi,64):
            ends=np.arange(a,min(a+64,hi))
            scores[a-lo:a-lo+len(ends)]=rotation.batch(target.get(ends)).cpu().numpy()
            if a>lo and (a-lo)%32768==0:
                print(dict(task=task,windows=a-lo,total=hi-lo,seconds=time.perf_counter()-start),flush=True)
    assert np.isfinite(scores).all()
    np.savez_compressed(dest/"scores.npz",Z_query=scores)
    write(dest/"receipt.json",dict(task=task,seed=2025,variant="legal_value_rotation_diagnostic",
          parent=digest(path),bank=digest(dest/"scores.npz"),reference_bank=original_meta["bank"],
          input=dict(target.identity,panels={"query":[lo,hi]}),window=192,mask_pairs=5,
          available="window endpoint only",compiled_rule="same lag/visibility; rotate legal senders by one",
          groups_per_window=rotation.group_counts(),legacy_witness_max=error,
          native_reference_witness_max=reference_error,seconds=time.perf_counter()-start))
