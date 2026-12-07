"""Fixed source reconstruction increment; only the student's base path learns.

This is an adaptation-function intervention on the existing complete detector,
not a different score or an additional learned detector.  ``teacher`` always
uses eval-mode source weights and its own same-view masked encoder input.
"""
import copy
import hashlib

import torch
from torch import nn

from .model import MaskedDetector, N, P


UPDATE_RULE = "retain_increment"


def state_digest(model):
    """Hash tensor names, dtypes, shapes and bytes, independent of torch ZIP."""
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        h.update(name.encode() + b"\0" + str(value.dtype).encode() + b"\0")
        h.update(str(tuple(value.shape)).encode() + b"\0")
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def source_view_components(model, x, mask, details=False):
    """Eval-only full and bypass reconstructions from one legal masked view.

    The encoder is shared by the two teacher function evaluations.  Both heads
    are evaluated: in eval mode this is exactly the original full/bypass
    function, while avoiding duplicate teacher encoders.  No true hidden patch
    embedding or complementary-view representation is passed into prediction.
    The caller decides gradient permissions; the retained model calls this
    only under no_grad and with a frozen, eval-mode teacher.
    """
    if model.training:
        raise ValueError("Source components require eval mode (teacher dropout disabled)")
    if model.read is None:
        raise ValueError("The frozen source must be the complete read model")
    patches = x.transpose(1, 2).unflatten(-1, (N, P))
    masked = patches.masked_fill(mask[..., None], 0)
    hidden = model.encoder(masked, output_hidden_states=False).last_hidden_state
    visible = masked.flatten(-2)
    valid = (~mask)[..., None].expand(-1, -1, -1, P).flatten(-2)
    out = model.read(hidden, visible, valid, details=details)
    delta, info = out if details else (out, {})
    base = model.head(hidden)
    full = model.head(hidden + delta)
    return dict(base=base, full=full, delta=full-base, info=info)


class RetainedIncrementDetector(MaskedDetector):
    """B_student + stop_gradient(F_Z - B_Z), with the original loss/score.

    ``state_dict`` contains complete ``teacher.*`` and ``student.*`` chains.
    Construct from a fresh ``MaskedDetector('full')`` then load that state to
    restore a checkpoint.  Properties expose the *student* patch embedding to
    inherited ``forward`` and ``score``, so both formal score references and
    reconstruction contrastive loss continue using the learned student.
    """
    def __init__(self, source):
        nn.Module.__init__(self)
        if source.arm != "full" or source.read is None:
            raise ValueError("Expected the fixed complete source full model")
        self.arm = "full"
        self.model_type = "retained_increment"
        self.update_rule = UPDATE_RULE
        self.teacher = copy.deepcopy(source)
        self.teacher.requires_grad_(False)
        self.teacher.eval()
        self.student = copy.deepcopy(source)
        self.student.read = None
        self.student.arm = "base"
        self.student.requires_grad_(True)
        self.forward_counts = dict(student_encoder_views=0, student_head_views=0,
                                   teacher_encoder_views=0, teacher_read_views=0,
                                   teacher_head_views=0)
        self.train(source.training)

    @property
    def encoder(self):
        return self.student.encoder

    @property
    def head(self):
        return self.student.head

    @property
    def read(self):
        # No student read is trained or used to generate the teacher input.
        return None

    def train(self, mode=True):
        nn.Module.train(self, mode)
        self.teacher.eval()
        return self

    def source_parts(self, x, mask, details=False):
        self.teacher.eval()
        with torch.no_grad():
            parts = source_view_components(self.teacher, x, mask, details)
        self.forward_counts["teacher_encoder_views"] += 1
        self.forward_counts["teacher_read_views"] += 1
        self.forward_counts["teacher_head_views"] += 2
        return parts

    def source_increment(self, x, mask, details=False):
        parts = self.source_parts(x, mask, details)
        return (parts["delta"], parts) if details else parts["delta"]

    def view(self, x, mask, details=False, **intervention):
        if intervention:
            raise ValueError("No deployment readout/branch intervention in this fixed update rule")
        base, _ = self.student.view(x, mask)
        self.forward_counts["student_encoder_views"] += 1
        self.forward_counts["student_head_views"] += 1
        parts = self.source_parts(x, mask, details)
        delta = parts["delta"]
        info = dict(parts["info"], base=base, source_base=parts["base"],
                    source_full=parts["full"], source_delta=delta)
        return base + delta, info if details else {}

    def computation_contract(self):
        return dict(update_rule=UPDATE_RULE,
            resident_parameters=sum(p.numel() for p in self.parameters()),
            trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),
            teacher_parameters=sum(p.numel() for p in self.teacher.parameters()),
            student_parameters=sum(p.numel() for p in self.student.parameters()),
            per_mask_pair=dict(student_encoder=2, student_head=2,
                               teacher_encoder=2, teacher_read=2, teacher_head=4),
            per_five_pair_score=dict(student_encoder=10, student_head=10,
                                    teacher_encoder=10, teacher_read=10, teacher_head=20),
            teacher_dropout="Always eval: all teacher dropout disabled, no random draws",
            student_dropout="Original encoder/head p=0.2 during training; eval during scoring",
            teacher_RNG="Deterministic eval computation; independent of and does not advance student RNG",
            score_embedding="Student encoder.patch_embedding for both observed and reconstructed patches",
            teacher_counts=dict(self.forward_counts))
