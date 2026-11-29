"""Frozen SWaT comparators and prespecified mechanism checks for the history study."""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
import torch

from .external_frozen_bank import DADA_ROOT, DADA_SHA, RCD_CONFIG, dada_model, dada_scores, save_bank
from .left_multisource import target_inputs
from .native_v_conditioning import sha
from .timeradar_history_context import record_window
from .timeradar_history_experiment import model
from .timeradar_history_paper import DEV, read
from .timercd_fixed import detector_from_config, predict_with_cache
from .trajectory_experiment import ROLES, dump, target
from .trajectory_evaluation import save_rows


def swat_externals(w, out, name):
    """Adapt only input plumbing; preserve the authors' pinned weights and scores."""
    domain = "SWAT"
    raw = {r: target(w, domain, r) for r in ("FIT", "SELECT", "TEST")}
    train = np.concatenate([raw["FIT"], raw["SELECT"]])
    start, stop = ROLES[domain]["TEST"]
    assert len(raw["TEST"]) == stop - start and raw["TEST"].shape[1] == 31
    dest = out / "external" / domain
    if (dest / f"{name}.json").is_file():
        return
    started = time.monotonic()
    if name == "DADA":
        launcher = w / DADA_ROOT / "scripts/SWAT/DADA.sh"
        assert "--norm 0" in launcher.read_text() and "--batch_size 32" in launcher.read_text()
        detector, _ = dada_model(w, torch.device("cuda"))
        dada_scores(detector, train, train[:100], (0, 32), "cuda", parity=True)
        values, scaler = dada_scores(detector, train, raw["TEST"], (0, 32), "cuda")
        for key in ("index", "available_index", "window_start_index"):
            values[key] += start
        identity = DADA_SHA["pytorch_model.bin"]
        permission = "Official zero-update, target normal FIT+SELECT scaler, offline W100"
    else:
        cfg = read(w / RCD_CONFIG)
        detector = detector_from_config(w, cfg, 31, torch.device("cuda"))
        fit = np.asarray(raw["FIT"], dtype=np.float64)
        mean, sd = fit.mean(0), fit.std(0)
        scaler = dict(mean=mean.tolist(), std=sd.tolist())
        values, _ = predict_with_cache(detector, raw["TEST"], np.arange(start, stop),
                                       "B_fit_only", mean, sd)
        values["score"] = values["logit"]
        identity = cfg["checkpoint_sha256"]
        permission = "Official zero-update, target FIT-only scaler, offline W5000"
    torch.cuda.synchronize()
    save_bank(dest, name, values, dict(checkpoint_sha256=identity, scaler=scaler, labels_read=False,
              permission=permission, seconds=time.monotonic()-started,
              peak_bytes=torch.cuda.max_memory_allocated(), points=len(values["index"])))


def scores(m, x, ends, bypass):
    out = []
    with torch.no_grad():
        for end in ends:
            h, cur, footprint = record_window(x, int(end) - 99, (0, len(x)), 512)
            copies = m(h, cur, **footprint, bypass=bypass)[1]
            out.append(copies.var(0, correction=1).mean(-1)[0, -1])
    return torch.stack(out).cpu().numpy()


def controlled(w, out, domain, *, source_root=None):
    """Reuse sealed edit streams. Scores on lag probes are evidence of sensitivity."""
    root = w / "results/controlled_complementarity_20261121_v2"
    jobs = read(root / "JOBS.json")
    seals = {item["inputs"]:item["input_sha256"] for item in jobs}
    assert sha(root / "CASES.csv") == read(root / "CPU_GATE.json")["cases_sha256"]
    definition = w/"preparations/controlled_complementarity_20261121_v2/controlled-complementarity-design-20261121.json"
    lo, hi = read(definition)["H3"]["primary_core"]
    with (root / "CASES.csv").open() as stream:
        cases = [r for r in csv.DictReader(stream) if r["domain"]==domain and r["kind"]=="H3"]
    old = w / f"results/native_v_conditioning_20261119_v1/{domain}"
    with np.load(old / "SCALER.npz", allow_pickle=False) as z:
        old_mean, old_sd = z["mean"].copy(), z["std"].copy()
    assert sha(old/"SCALER.npz")==read(old/"TASK.json")["scaler_sha256"]
    _, _, current_scaler, _ = target_inputs(w, domain)
    compare = {}
    for arm in ("native", "history"):
        path = (w / DEV / "source" if source_root is None else source_root) / arm / "selected.pt"
        assert sha(path) == read(path.with_name("receipt.json"))["sha256"]
        net = model(w, arm).eval()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        compare[arm] = (net, sha(path))
    started = time.monotonic()
    rows = []
    for block in sorted({int(r["block"]) for r in cases}):
        path = root / f"{domain}_block{block}.npz"
        assert sha(path) == seals[path.name]
        with np.load(path, allow_pickle=False) as banks:
            names = [str(v) for v in banks["cases"]]
            raw = banks["values"].astype(np.float64) * old_sd + old_mean
            values = np.stack([current_scaler.transform(v) for v in raw]).astype(np.float32)
        for case in (r for r in cases if int(r["block"])==block):
            assert 611 <= lo < hi <= values.shape[1]
            relative = case["case"]
            variants = ("base", relative, relative+"_amp_control")
            if any(k not in names for k in variants):
                continue
            # Fixed stride keeps the same legal score ticks across methods and edits.
            ends = np.arange(lo, hi, 8)
            for arm, (net, identity) in compare.items():
                results = [scores(net, torch.from_numpy(values[names.index(k)]).cuda(), ends,
                                  bypass=arm=="native") for k in variants]
                rows.extend(dict(domain=domain, arm=arm, block=block, lag=relative,
                                 qualified=case["eligible"], offset=int(t), bank_sha256=seals[path.name],
                                 checkpoint_sha256=identity, clean=float(clean), shift=float(lag),
                                 amplitude_control=float(amp))
                            for t, clean, lag, amp in zip(ends, *results))
    assert rows
    save_rows(out/f"controlled_{domain}.csv", rows)
    dump(out/f"controlled_{domain}.json", dict(seconds=time.monotonic()-started,
         panel_definition_sha256=sha(definition), core=[lo, hi], stride=8,
         paired_ticks=len(rows), forwards=len(rows)*3, peak_bytes=torch.cuda.max_memory_allocated()))


def structure_check(w, out):
    """Perturb only other history channels while keeping the scored channel and current fixed."""
    _, _, sc, _ = target_inputs(w, "PSM")
    values = torch.as_tensor(sc.transform(target(w, "PSM", "SELECT")[:612]), dtype=torch.float32).cuda()
    h, x, foot = record_window(values, 512, (0, len(values)), 512)
    edited = h.clone()
    edited[..., 1:] += 3.0
    result = {}
    for arm in ("history", "self_history", "fine_history"):
        path = (w/DEV if arm == "history" else out)/"source"/arm/"selected.pt"
        net = model(w, arm)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        with torch.no_grad():
            a, b = (net(past, x, **foot)[1] for past in (h, edited))
            tokens = net.history(h)[0].shape[1]
        if arm == "self_history":
            torch.testing.assert_close(a[..., 0], b[..., 0], rtol=0, atol=0)
        assert tokens == (16 if arm == "fine_history" else 28)
        result[arm] = dict(own_channel_max_difference=float((a[...,0]-b[...,0]).abs().max()),
            other_channels_max_difference=float((a[...,1:]-b[...,1:]).abs().max()),
            total_parameters=sum(p.numel() for p in net.parameters()),
            trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
            history_tokens_per_channel=tokens, checkpoint_sha256=sha(path))
    dump(out/"structure_check.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("DADA", "TimeRCD", "PSM", "SWAT", "structure"))
    p.add_argument("workspace", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.action in ("DADA", "TimeRCD"):
        swat_externals(a.workspace, a.output, a.action)
    elif a.action == "structure":
        structure_check(a.workspace, a.output)
    else:
        controlled(a.workspace, a.output, a.action)
