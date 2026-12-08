"""Command-line interfaces for stage 2 generation and freezing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nir_stage1.prepare import ROOT

from .analysis import analyze_tree
from .config import load_stage2_config
from .pipeline import build_tree
from .tree import freeze_tree, validate_tree


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate = subparsers.add_parser("generate")
    generate.add_argument("--env-file", default="../.env")
    generate.add_argument("--config", default="config/stage2.toml")
    generate.add_argument("--tree-id", required=True)
    generate.add_argument("--retry-planner", metavar="PARENT_ID")
    generate.add_argument(
        "--artifact-root", type=Path, default=ROOT / "artifacts/stage2/runs"
    )
    validate = subparsers.add_parser("validate")
    validate.add_argument("tree", type=Path)
    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("tree", type=Path)
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("tree", type=Path)
    freeze.add_argument(
        "--destination-root", type=Path, default=ROOT / "data/stage2/trees"
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "generate":
        config = load_stage2_config(
            env_file=args.env_file,
            settings_file=args.config,
            repo_root=ROOT,
        )
        tree, path = build_tree(
            config,
            tree_id=args.tree_id,
            artifact_root=args.artifact_root,
            retry_planner=args.retry_planner,
        )
        print(
            json.dumps(
                {
                    "tree": str(path),
                    "pilot_status": tree["pilot_status"],
                    **tree["summary"],
                    **({"resources": tree["resources"]} if "resources" in tree else {}),
                },
                ensure_ascii=False,
            )
        )
    elif args.command == "validate":
        tree = validate_tree(args.tree, repo_root=ROOT)
        print(
            json.dumps(
                {
                    "tree_id": tree["tree_id"],
                    "pilot_status": tree.get("pilot_status"),
                    "nodes": len(tree["nodes"]),
                    "valid": True,
                },
                ensure_ascii=False,
            )
        )
    elif args.command == "analyze":
        print(
            json.dumps(
                analyze_tree(args.tree, repo_root=ROOT),
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        destination = freeze_tree(
            args.tree,
            destination_root=args.destination_root,
            repo_root=ROOT,
        )
        print(f"Frozen tree: {destination}")


if __name__ == "__main__":
    main()
