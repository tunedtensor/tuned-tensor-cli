"""Recompute the tables from archived TT benchmark outcomes."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training/adapter/src"))
from compression_metrics import combined_reports, paired, summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--combined", action="store_true")
    args = p.parse_args()
    names = ["bf16", "packed", "distilled", "ternary-packed", "ternary-distilled"]
    inputs = {name: json.loads((args.directory / f"{name}-replay.json").read_text()) for name in names}
    if args.combined:
        holdout = json.loads((args.directory / "holdout.json").read_text())["reports"]
        inputs = combined_reports(inputs, holdout)
    print(json.dumps(summarize(inputs), indent=2))


if __name__ == "__main__":
    main()
