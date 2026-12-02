"""Independent normal low-noise fitting example and stratified normal evaluation."""

import sys
import json
import numpy as np
import torch
import pandas as pd
from .model import FractionalDensity, nll
from .revision import OUT, parent
from .revision_diagnose import probe, normal
from .revision_tail import evidence, calibrate
from .train import batches, normal_groups, write
from ..normal_agreement_probe import simulate


def synthetic():
    np.random.default_rng(44201)

    def bank(seeds):
        return [simulate(25, 8, i)[0]["clean"][:540].astype("float32") for i in seeds]

    fit = bank(range(550000, 550048))
    test = bank(range(550100, 550132))
    check = next(batches([test], np.random.default_rng(55099), 256))
    out = []
    for split in (False, True):
        torch.manual_seed(8951)
        net = FractionalDensity(aligned_mean=True, split_precision=split).cuda()
        opt = torch.optim.Adam(net.parameters(), lr=0.003)
        gen = np.random.default_rng(44201)
        for i in range(801):
            if i in (0, 800):
                with torch.no_grad():
                    mu, s, p, _ = net.distribution(check[:, :64].transpose(1, 2))
                    err = check[:, 64:].transpose(1, 2) - mu
                    sd = s * torch.linalg.inv(p).diagonal(dim1=-2, dim2=-1).sqrt()
                    rec = slice(12, 24)
                    out.append(
                        dict(
                            split=split,
                            step=i,
                            rmse=err[:, rec].square().mean().sqrt().item(),
                            sd=sd[:, rec].mean().item(),
                            coverage90=(err[:, rec].abs() < 1.6448536 * sd[:, rec])
                            .float()
                            .mean()
                            .item(),
                            nll=nll(net(check)[0])[:, rec].mean().item(),
                            legacy_floor=(s[:, rec] * np.exp(-1.5)).mean().item(),
                        )
                    )
            if i == 800:
                break
            x = next(batches([fit], gen, 32))
            loss = nll(net(x)[0]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
            opt.step()
    pd.DataFrame(out).to_csv(OUT / "low_noise_fit.csv", index=False)


@torch.no_grad()
def diagnostic():
    m, _ = parent("full", 2025)
    normal(m, "full")
    probe(m, "full")
    ref = calibrate("full", 2025, "source", "fresh")
    x = next(
        batches(normal_groups("source")["select"], np.random.default_rng(2224), 64)
    )
    f = m(x)[0].cpu().numpy().astype(float)
    theta = np.array([0.02, -0.01, 0.03, 0.01])
    scores, g = evidence(f, theta, ref, True)
    num = np.stack(
        [
            (evidence(f, theta + d, ref) - evidence(f, theta - d, ref)) / 2e-6
            for d in np.eye(4) * 1e-6
        ],
        axis=-1,
    )
    err = float(np.max(np.abs(num - g)))
    assert err < 3e-5, err
    write(OUT / "gradient_check.json", dict(max_error=err))
    # The system score and edited receiver's own local evidence in the deployed readout.
    from ..normal_agreement_probe import simulate
    from .revision_tail import bucket

    rows = []
    from .train import W

    for c, lag, seed in json.loads(
        (W / "results/normal_agreement_v1/plan.json").read_text()
    )["simulation"]:
        vs, _, (j, r) = simulate(c, lag, seed)
        for edit, series in vs.items():
            w = torch.tensor(
                np.stack(
                    [
                        series[t - 71 : t + 1]
                        for t in range(len(series) - 32, len(series))
                    ]
                ),
                device="cuda",
                dtype=torch.float,
            )
            z = m(w)[0].cpu().numpy()
            med, lo, hi = np.moveaxis(bucket(z, ref), -1, 0)
            u = np.log1p(z[..., 0] / 8) - med
            local = np.where(u > 0, u / hi, -u / lo)
            c - 1 if edit in ("self_lag", "self_input") else r
            rows.append(
                dict(
                    width=c,
                    lag=lag,
                    record=seed,
                    edit=edit,
                    local_cross=local[:, r].mean(),
                    local_self=local[:, -1].mean(),
                    cross_signed_logenergy_gap=u[:, r].mean(),
                    cross_lower_fraction=(u[:, r] < 0).mean(),
                    cross_selected_fraction=(
                        np.argsort(-local, axis=1, kind="stable")[
                            :, : int(np.ceil(np.sqrt(c)))
                        ]
                        == r
                    )
                    .any(axis=1)
                    .mean(),
                    system=evidence(z, np.zeros(4), ref).mean(),
                    raw_system=nll(torch.from_numpy(z)).amax(-1).mean().item(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "controlled.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "synthetic":
        synthetic()
    else:
        diagnostic()
