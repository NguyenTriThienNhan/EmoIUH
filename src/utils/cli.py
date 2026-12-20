"""Command-line settings shared by the five FER experiments."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = {
    "resnet18": "ResNet-18",
    "vit_b16": "ViT-B/16",
    "apvit": "APViT",
    "poster_v2": "POSTER V2",
    "clip_lora": "CLIP-LoRA",
}


def parse_args(experiment=None):
    """Select an experiment and resolve data and result locations."""
    title = EXPERIMENTS.get(experiment, "all five FER models")
    parser = argparse.ArgumentParser(description=f"Run {title} on RAF-DB and FERPlus.")
    if experiment is None:
        parser.add_argument(
            "--experiment",
            choices=["all", *EXPERIMENTS],
            default="all",
            help="Run one experiment or all five in the order of Table 4.2.",
        )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data",
        help="Root directory containing both datasets (default: data/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results",
        help="Parent directory for model outputs (default: results/).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the selected experiments and paths without loading models or data.",
    )
    args = parser.parse_args()
    args.data_dir = args.data_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def run_single(slug, experiment):
    """Run one experiment directly from its script."""
    args = parse_args(slug)
    print(f"=== {EXPERIMENTS[slug]} Experiment ===")
    print(f"Data directory: {args.data_dir}\nOutput directory: {args.output_dir}")
    if args.dry_run:
        return
    experiment(args.data_dir, args.output_dir)
