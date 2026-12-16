"""Rebuild the report without private inputs, or run the one frozen readout."""

from argparse import ArgumentParser
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[4] / (
    "docs/experiments/lag_masked/range_restoration/innovation_read/relation_evidence/reference_excess"
)


def main():
    ap = ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    predict = sub.add_parser("infer", help="Scaled B x 192 x C array to a new .npz")
    for name in ("config", "weights", "input", "output"):
        predict.add_argument(name, type=Path)
    for name in ("check", "report"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, default=DEFAULT)
    args = ap.parse_args()
    if not __debug__:
        ap.error("Python assertions are required for identity checks")
    if args.action == "infer":
        import torch
        from .score import infer_file

        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        infer_file(args.config, args.weights, args.input, args.output)
        return
    from .verify import check

    check(args.root)
    if args.action == "report":
        from .publish import build

        build(args.root)


if __name__ == "__main__":
    main()
