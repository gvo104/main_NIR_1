"""Run stage 8.11–8.12 from the repository root."""

import argparse
import fcntl

from archive import WORK, context, prepare, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["prepare", "evaluate", "decision", "report", "verify"]
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    name = "decision.lock" if args.command == "decision" else "lock"
    with (WORK / name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trees, data, hashes = context()
        if args.command == "prepare":
            prepare(WORK, trees, data, hashes)
        elif args.command == "evaluate":
            evaluate(WORK, data, hashes, args.workers)
        elif args.command == "decision":
            from decision import calculate

            calculate(trees, WORK)
        else:
            from publish import publish

            publish(trees, data, hashes, args.command == "verify")


if __name__ == "__main__":
    main()
