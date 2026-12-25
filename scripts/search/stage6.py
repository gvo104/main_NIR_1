"""Stage 6. Run from repository root with the AIDE environment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import fcntl

import numpy as np
import pandas as pd

from nir_stage1.evaluate import evaluate_program
from nir_stage2.tree import atomic_write_json, read_json, sha256_file
from nir_stage4 import held_out as stage4
from nir_stage4.held_out import require, SERIES, ROOT, BUDGETS
from nir_stage4.summary import OUTPUT as HELD_OUT
from nir_search.policies import DETERMINISTIC_POLICIES, POLICY_NAMES
from nir_search.tree_source import load_tree

WORK = ROOT / "artifacts/stage6"
REPORT = ROOT / "docs/results/data/stage6"
SOURCES = read_json(SERIES / "sources.json")
PREVIOUS = read_json(HELD_OUT / "manifest.json")
KEY = ["region", "program_sha256"]
GROUP = ["region", "tree_id", "policy", "budget"]
COLUMNS = [
    "tree_id",
    "order_id",
    "mode",
    "policy",
    "seed",
    "budget",
    "best_node_id",
    "best_mae",
    "actual_budget",
    "first_improvement_step",
]


def inputs():
    for run, entry in SOURCES.items():
        if "orders" not in run:
            continue
        tid, digest = next(iter(entry["trees"].items()))
        directory = ROOT / "artifacts/search" / run
        path = ROOT / "data/stage2/trees" / tid
        tree = load_tree(path)
        require(tree.manifest_sha256 == digest, tid)
        region = next(
            r
            for r, loc in stage4.REGIONS.items()
            if loc == tree.provenance["task"]["location"]
        )
        yield region, tree, path, directory, entry["outputs"]


def prepare():
    WORK.mkdir(exist_ok=True, parents=True)
    if (WORK / "manifest.json").exists():
        existing = checked()
        print("Using frozen selection", len(existing["queue"]), "programs")
        return
    env = stage4.manifest()
    require(all(env[k] == PREVIOUS[k] for k in env), "Stage 4 environment mismatch")
    for name, digest in PREVIOUS["outputs"].items():
        require(sha256_file(HELD_OUT / name) == digest, name)
    reference = pd.read_csv(
        SERIES / "order_sensitivity.csv", float_precision="round_trip"
    )
    known = {(p["region"], p["program_sha256"]) for p in env["queue"]}
    queue = {}
    frames = []
    hashes = {}
    for region, tree, path, folder, outputs in inputs():
        print("Checking", tree.tree_id, flush=True)
        for name, digest in outputs.items():
            require(sha256_file(folder / name) == digest, str(folder / name))
        hashes[tree.tree_id] = outputs
        files = read_json(path / "manifest.json")["files"]
        orders = read_json(folder / "orders.json")["orders"]
        ids = [order["order_id"] for order in orders]
        require(
            ids == ["stored", "reverse"] + [f"shuffled-{i:04d}" for i in range(200)],
            "order IDs",
        )
        frame = pd.read_csv(
            folder / "runs.csv",
            usecols=COLUMNS,
            keep_default_na=False,
            float_precision="round_trip",
        )
        require(
            frame.tree_id.eq(tree.tree_id).all()
            and frame.actual_budget.eq(frame.budget).all(),
            tree.tree_id,
        )
        require(frame["mode"].eq(frame.order_id.str.split("-").str[0]).all(), "mode")
        keys = ["order_id", "policy", "budget", "seed"]
        expected = {
            (o, p, b, s)
            for o, p, b in product(ids, POLICY_NAMES, BUDGETS)
            for s in ([""] if p in DETERMINISTIC_POLICIES else map(str, range(100)))
        }
        require(
            len(frame) == len(expected)
            and set(frame[keys].itertuples(index=False, name=None)) == expected,
            "choice coverage",
        )
        scores = {n: node.mae for n, node in tree.nodes.items()}
        require(
            frame.best_node_id.map(scores).eq(frame.best_mae).all(), "validation MAE"
        )
        means = (
            frame.groupby(["policy", "budget", "order_id"]).best_mae.mean().unstack()
        )
        ref = (
            reference[reference.tree_id == tree.tree_id]
            .set_index(["policy", "budget"])
            .sort_index()
        )
        shuffled = means[ids[2:]]
        for column, values in (
            ("stored", means.stored),
            ("reverse", means.reverse),
            ("shuffled_mean", shuffled.mean(axis=1)),
            ("shuffled_min", shuffled.min(axis=1)),
            ("shuffled_max", shuffled.max(axis=1)),
        ):
            np.testing.assert_allclose(values, ref[column], rtol=0, atol=1e-9)
        frame = frame[frame.order_id != "reverse"].copy()
        frame["region"] = region
        codes = {}
        for node in frame.best_node_id.unique():
            code = path / "nodes" / node / "candidate.py"
            digest = files[str(code.relative_to(path))]
            require(sha256_file(code) == digest, str(code))
            codes[node] = digest
            if (region, digest) not in known:
                queue.setdefault(
                    (region, digest),
                    dict(
                        region=region,
                        program_sha256=digest,
                        program=str(code.relative_to(ROOT)),
                    ),
                )
        frame["program_sha256"] = frame.best_node_id.map(codes)
        frames.append(frame)
    choices = pd.concat(frames, ignore_index=True)
    require(
        len(hashes) == 9 and sum(choices["mode"] == "shuffled") == 2176200,
        "incomplete series",
    )
    require(len(queue) == 113, "unexpected queue size")
    file = WORK / "choices.csv.gz"
    temporary = WORK / "choices.tmp"
    choices.to_csv(
        temporary,
        index=False,
        compression=dict(method="gzip", mtime=0, compresslevel=1),
    )
    temporary.replace(file)
    manifest = dict(
        choices_sha256=sha256_file(file),
        orders=hashes,
        stage4_manifest=sha256_file(HELD_OUT / "manifest.json"),
        queue=list(queue.values()),
        image=env["image"],
        weeks=35,
        policies=list(POLICY_NAMES),
        budgets=list(BUDGETS),
        seeds=list(range(100)),
        orders_per_tree=200,
        weight="equal trees, orders and seeds within order",
        failure="no program MAE, full-season persistence for fallback",
        ties=1e-9,
        validation_summary=sha256_file(SERIES / "order_sensitivity.csv"),
    )
    atomic_write_json(WORK / "manifest.json", manifest)
    print(len(choices), "choices", len(queue), "new programs", 35 * len(queue), "weeks")


def checked():
    manifest = read_json(WORK / "manifest.json")
    require(
        sha256_file(WORK / "choices.csv.gz") == manifest["choices_sha256"],
        "choices changed",
    )
    require(
        sha256_file(HELD_OUT / "manifest.json") == manifest["stage4_manifest"],
        "stage 4 changed",
    )
    require(
        sha256_file(SERIES / "order_sensitivity.csv") == manifest["validation_summary"],
        "validation summary changed",
    )
    for region, tree, path, folder, outputs in inputs():
        require(manifest["orders"][tree.tree_id] == outputs, "order manifest changed")
        for name, digest in outputs.items():
            require(sha256_file(folder / name) == digest, str(folder / name))
    env = stage4.manifest()
    require(
        all(env[k] == PREVIOUS[k] for k in env) and manifest["image"] == env["image"],
        "environment changed",
    )
    for item in manifest["queue"]:
        require(
            sha256_file(ROOT / item["program"]) == item["program_sha256"],
            "program changed",
        )
    return manifest


def evaluate(workers):
    with (WORK / "manifest.json").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = checked()
        datasets = stage4.datasets()

        def execute(item):
            report, _ = evaluate_program(
                ROOT / item["program"],
                datasets[item["region"]],
                split="test",
                image=manifest["image"],
                artifact_root=stage4.program_dir(WORK, item),
                checkpoint=True,
            )
            print(
                item["region"],
                item["program_sha256"][:12],
                report["successful_weeks"],
                flush=True,
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(execute, manifest["queue"]))
        atomic_write_json(
            WORK / "complete.json",
            dict(programs=len(manifest["queue"]), weeks=35 * len(manifest["queue"])),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "evaluate"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.command == "prepare":
        prepare()
    else:
        evaluate(args.workers)
