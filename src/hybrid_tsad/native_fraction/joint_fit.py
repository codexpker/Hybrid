"""Matched source-only fitting and analytical joint-density checks."""

import hashlib
import sys
import time

import numpy as np
import torch
from .joint_trajectory import ARMS, SEEDS, OUT, K, JointTrajectory, dense, conditional
from .revision_tail import groups
from .train import batches, write, digest


def verify(model, x):
    # Small dimension dense comparisons avoid approximations on any receiver.
    x = x[:4, :, :5].double()
    m = JointTrajectory(model.arm).double().to(x.device)
    m.load_state_dict(model.state_dict())
    h = x[:, :64].transpose(1, 2)
    law = m.law(h)
    mean, cov, lp = dense(law)
    y = x[:, 64:].transpose(1, 2).flatten(1)
    dist = torch.distributions.MultivariateNormal(mean, cov)
    direct = torch.logsumexp(lp + dist.log_prob(y[:, None]), -1)
    fast, _, _ = m(x)
    torch.testing.assert_close(fast, direct, atol=1e-6, rtol=1e-8)
    rc = torch.arange(len(x), device=x.device)
    cm, cc, cw = conditional(x, law, rc)
    ix = torch.arange(len(x), device=x.device)
    altered = x.clone()
    altered[ix, 64:, rc] += 5
    for a, b in zip(
        (cm, cc, cw), conditional(altered, m.law(altered[:, :64].transpose(1, 2)), rc)
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    # Joint equals marginal of visible peers times conditional of withheld block.
    idx = torch.arange(y.shape[-1], device=x.device).expand(len(x), -1)
    j = idx[idx // 8 != rc[:, None]].reshape(len(x), -1)
    b = ix[:, None, None, None]
    k = torch.arange(K, device=x.device)[None, :, None, None]
    peers = torch.distributions.MultivariateNormal(
        mean.gather(-1, j[:, None].expand(-1, K, -1)),
        cov[b, k, j[:, None, :, None], j[:, None, None, :]],
    )
    marg = torch.logsumexp(lp + peers.log_prob(y.gather(1, j)[:, None]), -1)
    cond = torch.logsumexp(
        cw
        + torch.distributions.MultivariateNormal(cm, cc).log_prob(
            x[ix, 64:, rc][:, None]
        ),
        -1,
    )
    torch.testing.assert_close(marg + cond, direct, atol=1e-6, rtol=1e-8)
    return dict(
        min_eigen=float(torch.linalg.eigvalsh(cov).min()),
        joint_error=float((fast - direct).abs().max()),
        conditional_error=float((direct - cond - marg).abs().max()),
        hidden_change=0,
        mixture_mass_error=float((lp.exp().sum(-1) - 1).abs().max()),
    )


def cycles(records, rng):
    # Cycle all disjoint start-index strata before repeating; windows stay inside a record.
    cells = [
        (i, s, min(s + 256, len(x) - 71))
        for i, x in enumerate(records)
        for s in range(0, len(x) - 71, 256)
    ]
    seen = set()

    def stream():
        while True:
            for j in rng.permutation(len(cells)):
                i, lo, hi = cells[j]
                seen.add(int(j))
                yield i, int(rng.integers(lo, hi))

    return stream(), seen, len(cells)


def fit(arm, seed):
    path = OUT / "models" / f"{arm}_{seed}"
    if (path / "receipt.json").exists():
        return
    path.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    torch.manual_seed(seed)
    model = JointTrajectory(arm).cuda()
    torch.save(model.state_dict(), path / "initial.pt")
    data = groups("source")
    valid = list(batches(data["select"], np.random.default_rng(88201), 64))
    with torch.no_grad():
        checks = verify(model, valid[0])
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    sam = [
        cycles(rec, np.random.default_rng(seed + 1009 * i))
        for i, rec in enumerate(data["fit"])
    ]
    steps = max(960, max((n + 15) // 16 for _, _, n in sam))
    fp = hashlib.sha256()
    curve = []
    best = np.inf
    for step in range(steps + 1):
        if step % 80 == 0 or step == steps:
            with torch.no_grad():
                losses = [
                    float((-model(x)[0] / (8 * x.shape[-1])).mean()) for x in valid
                ]
                loss = np.mean(losses)
                curve.append([step, *losses])
                if loss < best:
                    best = float(loss)
                    selected = step
                    torch.save(model.state_dict(), path / "selected.pt")
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        for records, (stream, _, _) in zip(data["fit"], sam):
            picks = [next(stream) for _ in range(16)]
            fp.update(np.array(picks, dtype="<i8").tobytes())
            x = torch.as_tensor(
                np.stack([records[i][j : j + 72] for i, j in picks]),
                device="cuda",
                dtype=torch.float32,
            )
            n, _, d = model(x)
            (-n / d).mean().div(len(sam)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3, error_if_nonfinite=True)
        opt.step()
    assert all(len(seen) == n for _, seen, n in sam)
    write(
        path / "receipt.json",
        dict(
            arm=arm,
            seed=seed,
            plan=fp.hexdigest(),
            selected=selected,
            steps=steps,
            coverage=[n for _, _, n in sam],
            curve=curve,
            checks=checks,
            sha256=digest(path / "selected.pt"),
            initial=digest(path / "initial.pt"),
            seconds=time.monotonic() - start,
        ),
    )
    print(arm, seed, selected, flush=True)


if __name__ == "__main__":
    jobs = [(arm, seed) for arm in ARMS for seed in SEEDS]
    for a, s in jobs[int(sys.argv[1]) :: int(sys.argv[2])]:
        fit(a, s)
