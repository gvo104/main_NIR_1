"""Reproduce the additional frozen-tree experiments in sections 8.7–8.10."""

import argparse
import fcntl
import json
from hashlib import sha256
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from nir_search.tree_source import load_tree
from stage8 import (
    TREES,
    ROOT,
    DATA,
    OUTPUT as CORE,
    inputs,
    read,
    require,
    sha256_file,
    write_csv,
    atomic_write_json,
)
from structure import controls, depth_rows, shape_rows
from probes import probe_rows

WORK = ROOT / "artifacts/stage8/experiments"
PUBLISHED = DATA / "stage8_experiments"
TABLES = {
    "controls": controls,
    "shapes": shape_rows,
    "depth": depth_rows,
    "probes": probe_rows,
}


def inventory(folder):
    return {
        p.name: sha256_file(p)
        for p in sorted(folder.iterdir())
        if p.is_file() and p.name != "manifest.json"
    }


def context():
    trees, data, sources = inputs()
    manifest = json.loads((CORE / "manifest.json").read_text())
    require(inventory(CORE) == manifest["outputs"], "Core outputs changed")
    for name, digest in manifest["sources"].items():
        require(sha256_file(HERE.parent / name) == digest, name)
    sources.update(
        {
            str(p.relative_to(ROOT)): sha256_file(p)
            for p in [HERE / "structure.py", HERE / "probes.py"]
        }
    )
    sources[str((CORE / "manifest.json").relative_to(ROOT))] = sha256_file(
        CORE / "manifest.json"
    )
    return (
        trees,
        data,
        dict(
            inputs=sources,
            seeds=[0, 199],
            orders=200,
            budgets=[5, 10, 20],
            caps=[8, 9, 10, 11, 12],
        ),
    )


def calculate(task):
    directory, tid, group, region, digest = task
    target = directory / tid
    if (target / "manifest.json").exists():
        if inventory(target) == json.loads((target / "manifest.json").read_text()):
            return
    tree = load_tree(TREES / tid)
    require(tree.manifest_sha256 == digest, tid)
    target.mkdir(exist_ok=True)
    for name, fn in TABLES.items():
        frame = pd.DataFrame(fn(tree))
        frame.insert(0, "tree_id", tid)
        frame.insert(0, "region", region)
        frame.insert(0, "series", group)
        write_csv(frame, target / (name + ".csv.gz"))
    atomic_write_json(target / "manifest.json", inventory(target))
    print("Computed", tid, flush=True)


def run(directory, trees, spec, workers):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "context.json"
    if manifest.exists():
        require(
            json.loads(manifest.read_text()) == spec, "Changed inputs or parameters"
        )
    else:
        atomic_write_json(manifest, spec)
    tasks = [
        (directory, tid, group, region, tree.manifest_sha256)
        for tid, (group, region, tree) in sorted(trees.items())
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(calculate, tasks))


def report(directory, output, trees, data, spec):
    from results import build

    require(
        json.loads((directory / "context.json").read_text()) == spec,
        "Stale calculations",
    )
    for tid in sorted(trees):
        source = directory / tid
        require(
            inventory(source) == json.loads((source / "manifest.json").read_text()), tid
        )
    tables = {
        name: pd.concat(
            [read(directory / tid / (name + ".csv.gz")) for tid in sorted(trees)],
            ignore_index=True,
        )
        for name in TABLES
    }
    build(output, tables, trees, data)
    spec = dict(
        **spec, sources={p.name: sha256_file(p) for p in sorted(HERE.glob("*.py"))}
    )
    atomic_write_json(output / "manifest.json", dict(**spec, outputs=inventory(output)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "report", "verify"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trees, data, spec = context()
        directory = WORK / sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        if args.command == "run":
            run(directory, trees, spec, args.workers)
            return
        with TemporaryDirectory(dir=WORK) as tmp:
            output = Path(tmp) / "published"
            output.mkdir()
            if args.command == "verify":
                directory = Path(tmp) / "rebuild"
                run(directory, trees, spec, args.workers)
            report(directory, output, trees, data, spec)
            if args.command == "verify":
                require(
                    {p.name for p in output.iterdir()}
                    == {p.name for p in PUBLISHED.iterdir()},
                    "Different file list",
                )
                for path in output.iterdir():
                    require(
                        sha256_file(path) == sha256_file(PUBLISHED / path.name),
                        path.name,
                    )
                print("Verified", len(list(output.iterdir())), "files")
            else:
                PUBLISHED.mkdir(parents=True, exist_ok=True)
                for path in sorted(
                    output.iterdir(), key=lambda p: p.name == "manifest.json"
                ):
                    path.replace(PUBLISHED / path.name)


if __name__ == "__main__":
    main()
