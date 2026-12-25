"""Run the seven new trees, using one worker per independent experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache

from nir_search import simulator
from nir_search.comparison import run_comparison
from nir_search.config import ROOT, load_config
from nir_search.order_sensitivity import run_sensitivity
from nir_stage2.resources import resource_groups

REGIONS = ("us", "california", "new-york")
SEARCH = ROOT / "artifacts/search"


def experiments():
    for region in REGIONS:
        config = load_config(f"config/search/series-{region}.toml")
        yield f"series-{region}", config, False
        for tree in config.trees:
            yield f"series-orders-{tree.name}", replace(config, trees=(tree,)), True


def run(name, config, orders, resume_from=None):
    # Repeated reveal paths share the same immutable request records. The
    # simulator only reads the resulting totals, so reuse them within a worker.
    cached = lru_cache(maxsize=4096)(resource_groups)
    simulator.resource_groups = lambda p, g: cached(tuple(p), tuple(g))
    try:

        def progress(line):
            print(name, line, flush=True)

        if orders:
            return run_sensitivity(
                config, experiment_id=name, progress=progress, resume_from=resume_from
            )
        return run_comparison(config, experiment_id=name, progress=progress)
    finally:
        simulator.resource_groups = resource_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Finish missing runs and resume interrupted order checks",
    )
    args = parser.parse_args()
    jobs = list(experiments())
    existing = [name for name, _, _ in jobs if (SEARCH / name).exists()]
    if existing and not args.resume:
        parser.error(f"Experiment directories already exist: {existing}")
    pending = []
    for name, config, orders in jobs:
        path = SEARCH / name
        previous = None
        if path.exists():
            from nir_stage2.tree import read_json

            status = read_json(path / "manifest.json")["status"]
            if status == "COMPLETE":
                continue
            if status != "RUNNING" or not orders:
                parser.error(f"Cannot resume {name}: {status}")
            previous = path.with_name(name + "-partial")
            if previous.exists():
                parser.error(f"Backup already exists: {previous}")
        pending.append((name, config, orders, previous))
    with ProcessPoolExecutor(args.workers) as pool:
        futures = []
        for name, config, orders, previous in pending:
            if previous:
                (SEARCH / name).rename(previous)
            futures.append(pool.submit(run, name, config, orders, previous))
        for future in futures:
            print(future.result())


if __name__ == "__main__":
    main()
