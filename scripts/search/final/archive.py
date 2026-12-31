"""Verified inputs and resumable extension of the six-region test archive."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stage8 import (
    ROOT,
    DATA,
    OUTPUT,
    CODE,
    IMAGE,
    WEEK,
    TEST,
    TREES,
    VALIDATION,
    atomic_write_json,
    evaluate_program,
    inputs,
    prior_weeks,
    read,
    read_json,
    require,
    retry_interrupted,
    series,
    sha256_file,
    write_csv,
)
from stage8_report import score_weeks

WORK = ROOT / "artifacts/stage8/final"
PUBLISHED = DATA / "stage8_final"
POLICIES = ("greedy", "dfs", "futs", "early", "best_branch")
BUDGETS = (5, 10, 20)
TREE = ["series", "region", "tree_id"]
EPS = 1e-9


def inventory(folder):
    return {
        f.name: sha256_file(f)
        for f in sorted(folder.iterdir())
        if f.is_file() and f.name != "manifest.json"
    }


def context():
    trees, data, hashes = inputs()
    for folder, source in [
        (OUTPUT, HERE.parent),
        (DATA / "stage8_experiments", HERE.parent / "experiments"),
    ]:
        manifest = folder / "manifest.json"
        spec = read_json(manifest)
        require(inventory(folder) == spec["outputs"], str(folder))
        for name, digest in spec["sources"].items():
            require(sha256_file(source / name) == digest, name)
        hashes[str(manifest.relative_to(ROOT))] = sha256_file(manifest)
    for name in ("src/nir_stage0/docker_executor.py", "src/nir_stage1/evaluate.py"):
        hashes[name] = sha256_file(ROOT / name)
    return trees, data, hashes


def existing(data):
    previous, _ = prior_weeks()
    weeks = pd.concat([previous, read(OUTPUT / TEST)], ignore_index=True)[WEEK]
    scores = score_weeks(weeks, data)
    old = read(OUTPUT / "programs.csv")
    metrics = ["successful", "test_mae", "test", "last28"]
    merged = scores.merge(old, on=CODE, validate="one_to_one")
    require(
        len(scores) == len(old) == len(merged) == 478 and len(weeks) == 478 * 35,
        "Prior coverage",
    )
    for col in metrics:
        require(
            np.allclose(merged[col + "_x"], merged[col + "_y"], atol=EPS, rtol=0), col
        )
    return weeks, scores


def prepare(folder, trees, data, hashes):
    records = read(OUTPUT / VALIDATION).drop(columns="predictions")
    expected = {
        (tid, k)
        for tid, (_, _, tree) in trees.items()
        for k, n in tree.nodes.items()
        if n.mae is not None
    }
    require(
        len(records) == 1396 and set(zip(records.tree_id, records.node)) == expected,
        "Node coverage",
    )
    metadata = []
    for r in records.itertuples():
        group, region, tree = trees[r.tree_id]
        node = tree.nodes[r.node]
        path = TREES / r.tree_id / "nodes" / r.node / "candidate.py"
        require(region == r.region and sha256_file(path) == r.program_sha256, str(path))
        metadata.append(dict(series=group, depth=node.depth, mae=node.mae))
    nodes = pd.concat([records, pd.DataFrame(metadata)], axis=1)
    _, scores = existing(data)
    unique = nodes.drop_duplicates(CODE)
    joined = unique.merge(scores, on=CODE, how="left", validate="one_to_one")
    queue = joined.loc[joined.test.isna(), CODE + ["tree_id", "node"]].sort_values(CODE)
    require(
        len(unique) == 1387
        and queue.groupby("region").size().to_dict()
        == {
            "california": 189,
            "florida": 138,
            "illinois": 116,
            "new-york": 173,
            "texas": 132,
            "us": 161,
        },
        "Queue changed",
    )
    for name, frame in [("nodes.csv", nodes), ("queue.csv", queue)]:
        write_csv(frame, folder / name)
    spec = dict(
        inputs=hashes,
        image=IMAGE,
        policies=POLICIES,
        budgets=BUDGETS,
        seeds=[0, 199],
        files={name: sha256_file(folder / name) for name in ("queue.csv", "nodes.csv")},
    )
    atomic_write_json(folder / "selection.json", spec)
    print(f"{len(queue)} programs, {len(queue)*35} weeks", flush=True)


def check_selection(folder, hashes):
    spec = read_json(folder / "selection.json")
    require(spec["inputs"] == hashes and spec["image"] == IMAGE, "Inputs changed")
    for name in ("nodes.csv", "queue.csv"):
        require(spec["files"][name] == sha256_file(folder / name), name)
    return sha256_file(folder / "selection.json")


def run_program(row, folder, data):
    path = TREES / row.tree_id / "nodes" / row.node / "candidate.py"
    require(sha256_file(path) == row.program_sha256, str(path))
    directory = folder / "programs" / row.region / row.program_sha256
    retry_interrupted(directory)
    for attempt in range(2):
        report, _ = evaluate_program(
            path,
            data[row.region],
            split="test",
            image=IMAGE,
            artifact_root=directory,
            checkpoint=True,
        )
        retry_interrupted(directory)
        if len(list((directory / "weeks").glob("*.json"))) == 35:
            break
    else:
        raise RuntimeError(f"Interrupted: {directory}")
    require(
        report["program_sha256"] == row.program_sha256 and report["total_weeks"] == 35,
        str(path),
    )
    return [dict(region=row.region, **fold) for fold in report["folds"]]


def evaluate(folder, data, hashes, workers):
    selection = check_selection(folder, hashes)
    require(series.image_id() == IMAGE, "Docker image mismatch")
    checkpoint = folder / "context.json"
    if checkpoint.exists():
        require(read_json(checkpoint) == selection, "Different checkpoint inputs")
    else:
        require(not (folder / "programs").exists(), "Unverified checkpoints")
        atomic_write_json(checkpoint, selection)
    queue = read(folder / "queue.csv")
    pilot = queue.groupby("region").head(2)
    started = monotonic()
    rows = []
    errors = 0
    for batch in (pilot, queue.drop(pilot.index)):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for program in pool.map(
                lambda row: run_program(row, folder, data), batch.itertuples()
            ):
                rows.extend(program)
                errors += sum(r["status"] != "PASS" for r in program)
                elapsed = monotonic() - started
                remaining = elapsed * (len(queue) * 35 - len(rows)) / len(rows)
                print(
                    f"{len(rows)//35}/{len(queue)} {program[0]['region']} {len(rows)} weeks "
                    f"errors={errors} elapsed={elapsed:.1f}s ETA={remaining/60:.1f}min",
                    flush=True,
                )
        checked = score_weeks(pd.DataFrame(rows), data)
        require(len(checked) == len(rows) // 35, "Invalid batch")
        if batch is pilot:
            require(
                len(checked) == 12 and checked.region.nunique() == 6, "Pilot coverage"
            )
            print("Pilot checked", flush=True)
    weeks = (
        pd.DataFrame(rows).reindex(columns=WEEK).sort_values(CODE + ["target_end_date"])
    )
    write_csv(weeks, folder / TEST)
    atomic_write_json(
        folder / "evaluation.json",
        dict(selection=selection, image=IMAGE, forecasts=sha256_file(folder / TEST)),
    )
