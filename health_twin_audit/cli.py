# SPDX-License-Identifier: MIT
"""Command-line entry points for the health-twin audit artifact."""
import argparse
from pathlib import Path

from .io import ROOT, verify
from .report import analyze


def main():
    parser = argparse.ArgumentParser(prog="health-twin-audit")
    sub = parser.add_subparsers(dest="command", required=True)
    replay = sub.add_parser("replay", help="verify inputs and regenerate reports from frozen observations")
    replay.add_argument("--out", default="results/replay", help="output directory")
    replay.add_argument("--resamples", type=int, default=3000)
    replay.add_argument("--person", default=None, help="synthetic subject_ref; defaults to the registered example person")
    fresh = sub.add_parser("fresh", help="rerun inference; requires CUDA, pinned packages, and adapter checkpoints")
    fresh.add_argument("--models", required=True, help="directory containing normal-adapter and control-adapter")
    fresh.add_argument("--cache-dir", default=None, help="Hugging Face model cache")
    fresh.add_argument("--out", default="results/fresh")
    fresh.add_argument("--offline", action="store_true", help="use only a pre-populated model cache")
    args = parser.parse_args()

    integrity = verify()
    print(f"Integrity check passed: {integrity['files_verified']} files; data SHA-256 {integrity['original_data_sha256']}")
    if args.command == "replay":
        result = analyze(ROOT / "observations", Path(args.out), person=args.person, mode="recorded-reanalysis", resamples=args.resamples)
        print(f"Replayed analysis written to {Path(args.out).resolve()}")
        print("This recomputes metrics from frozen observations; it does not run model inference.")
        return result

    from argparse import Namespace
    from .gpu import run
    values = vars(args).copy()
    values["registry"] = None
    return run(Namespace(**values))


if __name__ == "__main__":
    main()
