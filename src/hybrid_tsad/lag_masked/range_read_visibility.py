"""Observe access to the generating sender without changing any scoring view."""

import numpy as np
import pandas as pd
import torch

from . import mechanism
from .data import digest
from .model import LAGS, P, evaluation_masks


class ReadVisibility:
    def __init__(self):
        self.rows = []

    @torch.inference_mode()
    def __call__(self, model, x, senders, receivers, bank, lag, noise, edit):
        systems, locals_ = [], []
        lag_index = LAGS.index(lag)
        for start in range(0, len(x), 16):
            a = x[start:start + 16]
            size, _, channels = a.shape
            row = torch.arange(size, device=x.device)
            sender = torch.as_tensor(senders[start:start + size], device=x.device)
            receiver = torch.as_tensor(receivers[start:start + size], device=x.device)
            key = sender * len(LAGS) + lag_index
            scores, locals_mask, observations = [], [], []
            for mask_id, fixed in enumerate(evaluation_masks(channels, x.device)):
                mask = fixed[None].expand(size, -1, -1)
                result = model(a, mask, loss=False, details=True)
                scores.append(result["score"])
                locals_mask.append(result["local"][:, :, -1, -1])
                # Use the exact decoding view where the receiver endpoint is hidden.
                first = mask[row, receiver, -1]
                visibility_a = (~mask).repeat_interleave(P, dim=-1)
                sample = model.read.index[-1, lag_index]
                visible = visibility_a[row, sender][:, sample] == first[:, None]
                attention, bands, legal = [], [], []
                for detail in result["views"]:
                    attention.append(detail["attention"][row, -1, :, receiver])
                    bands.append(model.read.band_weight(detail["encoded"][row, receiver, -1]).softmax(-1))
                    legal.append(detail["legal"][row, -1, :, receiver])
                direct = torch.where(first[:, None, None], *attention)
                weights = torch.where(first[:, None], *bands)
                allowed = torch.where(first[:, None, None], *legal)
                eligible = allowed[row, 0, key]
                assert torch.equal(eligible, visible.any(-1))
                direct_mass = (direct[row, :, key] * weights).sum(-1)
                top = ((direct.argmax(-1) == key[:, None]) & eligible[:, None]).any(-1)
                # Value coefficients after the shared group mean. Keep the
                # original raw attention as a separate diagnostic for both arms.
                all_visible = visibility_a[:, :, sample] == first[:, None, None]
                group = (all_visible == visible[:, None, :]).all(-1) & eligible[:, None]
                group_mass = ((direct[..., lag_index::len(LAGS)] * group[:, None]).sum(-1) * weights).sum(-1)
                effective = (group_mass / group.sum(-1).clamp_min(1)
                             if model.arm == "group_mean" else direct_mass)
                observations.append(torch.stack((visible[:, -1], visible.sum(-1), eligible,
                                                 direct_mass, top, group.sum(-1), group_mass,
                                                 effective), dim=-1).cpu().numpy())
            for mask_id, values in enumerate(observations):
                for offset, values_row in enumerate(values):
                    exact, count, legal, weight, top, members, group_weight, effect = values_row
                    self.rows.append(dict(bank=bank, lag=lag, noise=noise, edit=edit,
                        record=start+offset, mask=mask_id, sender=int(senders[start+offset]),
                        receiver=int(receivers[start+offset]), sender_at_endpoint_lag_visible=bool(exact),
                        visible_samples=int(count), candidate_legal=bool(legal),
                        attention_mass=float(weight), top_in_any_band=bool(top), group_size=int(members),
                        group_attention_mass=float(group_weight), effective_value_mass=float(effect)))
            systems.append(torch.stack(scores).mean(0).cpu().numpy())
            locals_.append(torch.stack(locals_mask).mean(0).cpu().numpy())
        system, local = np.concatenate(systems), np.concatenate(locals_)
        np.testing.assert_allclose(system, local.mean(-1), atol=2e-6, rtol=2e-6)
        return system, local

    def seal(self, dest):
        path = dest / "visibility.csv.gz"
        pd.DataFrame(self.rows).to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
        return dict(visibility_sha=digest(path), visibility_rows=len(self.rows))


def run(seed, arm, checkpoint, output):
    mechanism.run(seed, arm, checkpoint=checkpoint, output=output, observer=ReadVisibility())
