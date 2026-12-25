"""Verify the frozen selection, then evaluate each regional program once."""

import csv
import gzip
import json
import math
import platform
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
from pathlib import Path
from threading import Event

from nir_search.policies import DETERMINISTIC_POLICIES, POLICY_NAMES
from nir_stage0.docker_executor import ExecutorLimits
from nir_stage1.data import release_date
from nir_stage1.evaluate import evaluate_program
from nir_stage1.manual_ridge import forecast_manual_ridge
from nir_stage1.prepare import ROOT, DATA_PATH, load_verified_dataset
from nir_stage2.tree import atomic_write_json, read_json, sha256_file

SERIES = ROOT / "docs/results/data/search-series"
REGIONS = {"us": "US", "california": "06", "new-york": "36"}
BUDGETS = (5, 10, 20)
BASELINE = ROOT / "scripts/stage1/baseline.py"
IMAGE = "nir-stage0-executor:latest"
CHOICES = SERIES / "choices.csv.gz"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def datasets():
    result = {}
    for region, loc in REGIONS.items():
        path = DATA_PATH if loc == "US" else DATA_PATH.parent / loc / DATA_PATH.name
        dataset = load_verified_dataset(path)
        folds = dataset.folds("test")
        calendar = read_json(path.parent / "test_manifest.json")
        require(
            dataset.location == loc and calendar["split"] == "test",
            f"Region mismatch: {path}",
        )
        for key in ("target_end_date", "reference_date", "issue_date"):
            require(
                calendar[key + "s"] == [getattr(f, key).isoformat() for f in folds],
                f"Calendar mismatch: {path} {key}",
            )
        require(
            calendar["history_rows"] == [len(f.history) for f in folds],
            f"History mismatch: {path}",
        )
        require(
            all(
                release_date(f.as_of) <= f.issue_date
                and f.history[-1][0] < f.reference_date
                for f in folds
            ),
            f"Invalid history: {path}",
        )
        result[region] = dataset
    return result


def choices():
    with gzip.open(CHOICES, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def selection():
    """Validate all choice identities and their frozen program bytes."""
    source = read_json(SERIES / "choices_manifest.json")
    require(
        source["split"] == "validation"
        and source["file"] == CHOICES.name
        and sha256_file(CHOICES) == source["sha256"],
        f"Checksum mismatch: {CHOICES}",
    )
    trees = {}
    for name, run in read_json(SERIES / "sources.json").items():
        if "orders" in name:
            continue
        for tid, digest in run["trees"].items():
            path = ROOT / "data/stage2/trees" / tid
            require(
                tid not in trees and sha256_file(path / "manifest.json") == digest,
                f"Invalid tree: {path}",
            )
            files = read_json(path / "manifest.json")["files"]
            require(
                sha256_file(path / "tree.json") == files["tree.json"],
                f"Tree metadata mismatch: {path}",
            )
            tree = read_json(path / "tree.json")
            require(
                tree["frozen"]
                and tree["tree_id"] == tid
                and tree["task"]["split"] == "validation",
                f"Invalid tree: {tid}",
            )
            region = next(
                r for r, loc in REGIONS.items() if loc == tree["task"]["location"]
            )
            trees[tid] = (
                region,
                files,
                {n["node_id"]: n["status"] for n in tree["nodes"]},
            )
    require(
        Counter(t[0] for t in trees.values()) == {r: 3 for r in REGIONS},
        "Expected three trees per region",
    )
    expected = {
        (tid, policy, str(budget), seed)
        for tid, policy, budget in product(trees, POLICY_NAMES, BUDGETS)
        for seed in (
            [""] if policy in DETERMINISTIC_POLICIES else map(str, range(1000))
        )
    }
    programs, nodes = {}, {}
    baseline = sha256_file(BASELINE)
    for row in choices():
        tid, node, region = row["tree_id"], row["node_id"], row["region"]
        key = (tid, row["policy"], row["budget"], row["seed"])
        require(key in expected, f"Unexpected or duplicate choice: {key}")
        expected.remove(key)
        tree_region, files, status = trees[tid]
        require(
            tree_region == region and status.get(node) == "PASS",
            f"Invalid region or node: {tid}/{node}",
        )
        if (tid, node) not in nodes:
            rel = f"nodes/{node}"
            path = ROOT / "data/stage2/trees" / tid / rel
            for filename in ("candidate.py", "validation.json"):
                require(
                    sha256_file(path / filename) == files[f"{rel}/{filename}"],
                    f"Checksum mismatch: {path/filename}",
                )
            v = read_json(path / "validation.json")
            require(
                v["split"] == "validation" and v["status"] == "PASS",
                f"Invalid validation: {path}",
            )
            digest = files[f"{rel}/candidate.py"]
            nodes[tid, node] = (digest, v["mae"])
            programs.setdefault(
                (region, digest), str((path / "candidate.py").relative_to(ROOT))
            )
        require(
            nodes[tid, node] == (row["program_sha256"], float(row["validation_mae"])),
            f"Choice mismatch: {tid}/{node}",
        )
    require(
        not expected
        and source["rows"] == 108081
        and len(programs) == source["programs"] == 199,
        "Incomplete frozen choices",
    )
    for region in REGIONS:
        programs[region, baseline] = str(BASELINE.relative_to(ROOT))
    require(
        Counter(r for r, _ in programs) == {"us": 72, "california": 64, "new-york": 64},
        "Unexpected regional program counts",
    )
    return [
        dict(region=r, program_sha256=h, program=path, persistence=h == baseline)
        for (r, h), path in sorted(
            programs.items(), key=lambda item: (item[0][1] != baseline, item[0])
        )
    ]


def manifest():
    datasets()
    queue = selection()
    image = subprocess.check_output(
        ["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"], text=True
    ).strip()
    inputs = [
        CHOICES,
        SERIES / "choices_manifest.json",
        SERIES / "sources.json",
        BASELINE,
    ]
    for loc in REGIONS.values():
        folder = DATA_PATH.parent if loc == "US" else DATA_PATH.parent / loc
        inputs.extend(
            folder / f
            for f in (DATA_PATH.name, "provenance.json", "test_manifest.json")
        )
    sources = [
        ROOT / "src/nir_stage1" / name
        for name in ("data.py", "evaluate.py", "manual_ridge.py", "prepare.py")
    ]
    sources.extend([ROOT / "src/nir_stage0/docker_executor.py", Path(__file__)])
    return dict(
        split="test",
        season="2025/26",
        weeks=35,
        image=image,
        limits=asdict(ExecutorLimits()),
        python=platform.python_version(),
        packages={name: version(name) for name in ("numpy", "scikit-learn", "scipy")},
        inputs={str(p.relative_to(ROOT)): sha256_file(p) for p in inputs + sources},
        queue=queue,
    )


def prepare(directory):
    data = manifest()
    directory.mkdir(parents=True, exist_ok=False)
    atomic_write_json(directory / "manifest.json", data)
    print(f"Prepared {len(data['queue'])} programs, 7000 Docker executions", flush=True)


def program_dir(directory, item):
    return directory / "programs" / item["region"] / item["program_sha256"]


def evaluate(directory, *, workers=2, resume=False):
    data = read_json(directory / "manifest.json")
    require(data == manifest(), "Inputs, execution environment or queue changed")
    require(
        resume or not (directory / "programs").exists(),
        "Run already started. Use --resume",
    )
    regional = datasets()
    stopped = Event()

    def execute(item):
        if stopped.is_set():
            return
        try:
            region = item["region"]
            program = ROOT / item["program"]
            require(
                sha256_file(program) == item["program_sha256"],
                f"Program changed: {program}",
            )
            report, _ = evaluate_program(
                program,
                regional[region],
                split="test",
                image=data["image"],
                artifact_root=program_dir(directory, item),
                checkpoint=True,
            )
            if item["persistence"]:
                expected = [f.history[-1][1] for f in regional[region].folds("test")]
                require(
                    [w["prediction"] for w in report["folds"]] == expected,
                    f"Persistence failed: {region}",
                )
            return report
        except BaseException:
            stopped.set()
            raise

    queue = data["queue"]
    for item in queue[:3]:
        execute(item)
    for region, ds in regional.items():
        ridge = [forecast_manual_ridge(f) for f in ds.folds("test")]
        require(
            len(ridge) == 35 and all(math.isfinite(x) and x >= 0 for x in ridge),
            f"Invalid Ridge: {region}",
        )
        atomic_write_json(directory / "ridge" / f"{region}.json", ridge)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, report in enumerate(pool.map(execute, queue[3:]), 4):
            if report is not None:
                print(
                    f"{index}/200 {report['location']} {report['status']} {report['successful_weeks']}/35",
                    flush=True,
                )
    require(not stopped.is_set(), "Evaluation interrupted")
    atomic_write_json(directory / "complete.json", dict(programs=200, weeks=7000))
