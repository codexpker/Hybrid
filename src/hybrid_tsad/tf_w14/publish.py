"""Copy checksums, run costs and fixed cut values, never windows, weights or scores."""

from .plan import read, write, digest, ROOT, OUT, SEEDS
from .common import save


def run():
    jobs = ["public"] + ["full" + str(k) for k in SEEDS]
    rows = []
    cuts = []
    for n in ["lock", "padding", "seal", "complete", "replay"]:
        (OUT / (n + ".json")).write_bytes((ROOT / (n + ".json")).read_bytes())
    for job in jobs + ["replay", "actual", "weak", "diagnose", "mechanisms"]:
        path = (ROOT if job in jobs + ["replay"] else OUT) / (job + ".json")
        d = read(path)
        row = dict(
            task=job,
            sha=digest(path),
            start=d["start"],
            seconds=d["seconds"],
            peak=d.get("peak"),
        )
        if job == "public":
            save("axes", [dict(record=t, **r) for t, r in d["data"].items()])
        if job.startswith("full"):
            part = d["data"]
            row.update(
                max_edits=part["injected"][1],
                max_control=part["controlled"][1],
                max_legacy=max(part["reload"]),
            )
            for m, v in part["cuts"].items():
                cuts.append(
                    dict(
                        seed=job[4:],
                        model=m,
                        source_q95=v,
                        gamma_Z0=part["gamma"][0],
                        gamma_F=part["gamma"][1],
                    )
                )
        rows.append(row)
    save("cost", rows)
    save("cuts", cuts)
    write(
        OUT / "manifest.json",
        {
            f.name: digest(f)
            for f in sorted(OUT.glob("*"))
            if f.is_file() and f.name != "manifest.json"
        },
    )


if __name__ == "__main__":
    run()
