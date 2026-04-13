from __future__ import annotations

import argparse
from pathlib import Path

from lobimpact.config import load_config
from lobimpact.pipeline import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LOB impact forecasting pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run the default research pipeline")
    run.add_argument("--config", required=True, help="Path to YAML config")
    run.add_argument("--output-dir", required=True, help="Directory for reports")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "run":
        config = load_config(Path(args.config))
        run_experiment(config, args.output_dir)


if __name__ == "__main__":
    main()
