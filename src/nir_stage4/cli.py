"""Evaluate the frozen Stage 3 selections on the held-out FluSight season."""

import argparse
import fcntl
import re

from .held_out import ROOT, prepare, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "evaluate", "summarize"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", args.run_id) or args.workers < 1:
        parser.error("Invalid run ID or worker count")
    if args.resume and args.command != "evaluate":
        parser.error("--resume requires evaluate")
    directory = ROOT / "artifacts/stage4" / args.run_id
    try:
        if args.command == "prepare":
            prepare(directory)
            return
        with (directory / "manifest.json").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == "evaluate":
                evaluate(directory, workers=args.workers, resume=args.resume)
            else:
                from .summary import summarize

                summarize(directory)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{args.command}: {exc}\n")


if __name__ == "__main__":
    main()
