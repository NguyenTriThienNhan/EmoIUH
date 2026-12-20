#!/usr/bin/env python3
"""
Main script to run the facial expression recognition experiments in Table 4.2.
"""

import subprocess
import sys
import time
from datetime import datetime

from src.utils.cli import EXPERIMENTS, ROOT, parse_args


def run_experiment(slug, args):
    """Run each model in a separate Python process."""
    script = ROOT / "experiments" / f"{slug}_experiment.py"
    command = [
        sys.executable,
        "-B",
        "-u",
        str(script),
        "--data-dir",
        str(args.data_dir),
        "--output-dir",
        str(args.output_dir),
    ]
    if args.dry_run:
        command.append("--dry-run")

    print("\n" + "=" * 60)
    print(f"Starting {EXPERIMENTS[slug]} Experiment")
    print("Running command:", subprocess.list2cmdline(command), flush=True)
    start = time.perf_counter()
    result = subprocess.run(command, cwd=ROOT)
    print(f"Duration: {time.perf_counter() - start:.2f} seconds")
    return result.returncode


def main():
    args = parse_args()
    selected = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    print(f"Starting experiments at {datetime.now():%Y-%m-%d %H:%M:%S}")
    statuses = {name: run_experiment(name, args) for name in selected}

    print("\n" + "=" * 60)
    print("DRY RUN SUMMARY" if args.dry_run else "EXPERIMENT SUMMARY")
    for name, status in statuses.items():
        result = f"FAILED (exit {status})" if status else ("PREVIEW" if args.dry_run else "SUCCESS")
        print(f"  {EXPERIMENTS[name]}: {result}")
    print(f"Output directory: {args.output_dir}")
    return int(any(statuses.values()))


if __name__ == "__main__":
    sys.exit(main())
