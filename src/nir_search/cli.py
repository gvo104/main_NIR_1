"""Command-line entrypoint for reproducible offline policy comparisons."""

import argparse
import json

from .comparison import run_comparison
from .config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/search.toml")
    parser.add_argument("--experiment-id", required=True)
    args = parser.parse_args()
    try:
        destination = run_comparison(
            load_config(args.config), experiment_id=args.experiment_id
        )
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Comparison failed: {exc}\n")
    print(json.dumps({"experiment": str(destination), "status": "COMPLETE"}))


if __name__ == "__main__":
    main()
