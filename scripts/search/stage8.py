"""Stage 8. Prepare frozen choices, evaluate missing forecasts, report and verify."""

import argparse
import fcntl
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from nir_search import stage7_series as series
from nir_search.stage7 import DATA, ROOT, TREES, development_trees, write_csv
from nir_stage1.data import release_date
from nir_stage1.evaluate import evaluate_program
from nir_stage2.plot_forecasts import _aligned_predictions
from nir_stage2.tree import atomic_write_json, read_json, sha256_file
from nir_stage4.held_out import datasets, require
from stage6_mechanisms import parent_pairs
from stage8_search import KEY, aggregate, search

WORK = ROOT / "artifacts/stage8"
OUTPUT = DATA / "stage8"
S7 = DATA / "stage7"
NEW = S7 / "independent"
VALIDATION = "validation.csv.gz"
TEST = "extra_weeks.csv.gz"
CHOICES = "choices.csv.gz"
CODE = ["region", "program_sha256"]
FIELDS = ["target_end_date", "issue_date", "reference_date", "as_of"]
WEEK = CODE + FIELDS + ["status", "prediction", "error_type"]
IMAGE = read_json(NEW / "test/manifest.json")["image"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip", keep_default_na=False)


def hashes(files):
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(files)}


def load_datasets(spec):
    data = datasets()
    data.update({r: series.dataset(loc) for r, loc in spec["locations"].items()})
    return data


def inputs():
    spec = series.protocol()
    series.check_selection(spec)
    trees = {t.tree_id: ("development", r, t) for r, t in development_trees()}
    trees.update(
        {
            tid: ("new", r, series.verified_tree(spec, tid))
            for tid, r in spec["trees"].items()
        }
    )
    require(
        len(trees) == 15 and all(len(t.nodes) == 94 for _, _, t in trees.values()),
        "Tree count",
    )
    require(
        sum(n.mae is not None for _, _, t in trees.values() for n in t.nodes.values())
        == 1396,
        "Validation coverage",
    )
    files = [ROOT / "config/stage7/protocol.json", NEW / "validation/selection.json"]
    for folder in (DATA / "held-out", DATA / "stage6", S7, NEW / "test"):
        manifest = folder / "manifest.json"
        files.append(manifest)
        info = read_json(manifest)
        if "image" in info:
            require(info["image"] == IMAGE, "Different executor image")
        for name, digest in info.get("outputs", info.get("files", {})).items():
            file = folder / name
            require(sha256_file(file) == digest, str(file))
            files.append(file)
        if folder == S7:
            require(
                info["trees"]
                == {
                    k: t.manifest_sha256
                    for k, (s, r, t) in trees.items()
                    if s == "development"
                },
                "Development trees",
            )
    files.extend(TREES / tid / "manifest.json" for tid in trees)
    files.extend((ROOT / "data/stage1").rglob("*vintages.csv"))
    files.extend((ROOT / "data/stage1").rglob("test_manifest.json"))
    files.extend([Path(__file__), Path(__file__).with_name("stage8_search.py")])
    files.extend(
        [
            ROOT / "scripts/search/stage6_mechanisms.py",
            ROOT / "scripts/search/stage6.py",
        ]
    )
    files.extend((ROOT / "src/nir_search").rglob("*.py"))
    files.extend(ROOT / name for name in spec["inputs"])
    return trees, load_datasets(spec), hashes(files)


def forecast_archive(trees, data, source=None):
    """Use the original JSON numeric representation to preserve forecast hashes."""
    saved = {}
    if source:
        for row in read(source).itertuples():
            key = row.tree_id, row.node
            require(key not in saved, f"Duplicate: {key}")
            saved[key] = row
    vectors = {}
    records = []
    missing = []
    for tid, (_, region, tree) in sorted(trees.items()):
        folds = data[region].folds("validation")
        for node in tree.nodes.values():
            if node.mae is None:
                continue
            key = tid, node.node_id
            folder = TREES / tid / "nodes" / node.node_id
            digest = sha256_file(folder / "candidate.py")
            if source:
                row = saved.pop(key)
                require(row.program_sha256 == digest and row.region == region, str(key))
                values = json.loads(row.predictions)
                require(len(values) == len(folds), str(key))
                report = dict(
                    status="PASS",
                    split="validation",
                    program_sha256=digest,
                    folds=[
                        dict(
                            **{k: getattr(f, k).isoformat() for k in FIELDS},
                            status="PASS",
                            prediction=v,
                        )
                        for f, v in zip(folds, values, strict=True)
                    ],
                )
            else:
                reports = list(
                    (ROOT / "artifacts/stage2/runs" / tid / "raw" / node.node_id).glob(
                        "*/report.json"
                    )
                )
                if len(reports) != 1:
                    missing.append(key)
                    continue
                report = read_json(reports[0])
            values = _aligned_predictions(
                report,
                folds,
                code_sha256=digest,
                validation=read_json(folder / "validation.json"),
            )
            vectors[key] = values
            records.append(
                dict(
                    region=region,
                    tree_id=tid,
                    node=node.node_id,
                    program_sha256=digest,
                    predictions=json.dumps(values, separators=(",", ":")),
                )
            )
    require(not missing and not saved, f"Missing: {missing}, extra: {list(saved)}")
    require(len(records) == 1396, "Validation archive coverage")
    return pd.DataFrame(records), vectors


def scenarios(tree, ds, vectors):
    folds = ds.folds("validation")
    first = ds.folds("test")[0].issue_date
    before = max(a for a in ds.ordered_vintages if release_date(a) < first)
    on_day = max(a for a in ds.ordered_vintages if release_date(a) <= first)
    latest = ds.ordered_vintages[-1]
    require(
        tuple(map(str, (before, on_day, latest)))
        == ("2025-09-03", "2025-09-24", "2026-11-04"),
        "Vintage mismatch",
    )
    for date, drop in [(latest, None), (before, None), (on_day, None)] + [
        (latest, i) for i in range(32)
    ]:
        label = "original" if date == latest else str(date)
        if drop is not None:
            label = "window_" + str(folds[drop].target_end_date)
        truth = [ds.snapshots[date][f.target_end_date] for f in folds]
        keep = [i for i in range(35) if drop is None or not drop <= i < drop + 4]
        nodes = dict(tree.nodes)
        for key, node in tree.nodes.items():
            if node.mae is None:
                continue
            pred = vectors[tree.tree_id, key]
            mae = math.fsum(abs(pred[i] - truth[i]) for i in keep) / len(keep)
            if label == "original":
                require(mae == node.mae, f"Original MAE: {tree.tree_id} {key}")
            nodes[key] = replace(node, mae=mae, score=-mae)
        yield label, replace(tree, nodes=nodes), sum(
            f.truth != t for f, t in zip(folds, truth)
        )


def prior_weeks():
    files = [
        DATA / "held-out/weeks.csv.gz",
        DATA / "stage6/extra_weeks.csv.gz",
        NEW / "test/weeks.csv.gz",
    ]
    weeks = pd.concat([read(p) for p in files], ignore_index=True)
    scores = pd.concat(
        [read(p) for p in (DATA / "stage6/programs.csv", NEW / "test/programs.csv")]
    )
    require(
        len(scores) == 471 and not scores.duplicated(CODE).any(),
        "Published program counts",
    )
    return weeks, scores


def queue(choices, prior):
    needed = choices[(choices.scenario == "original") & (choices["unit"] == "requests")]
    keys = set(map(tuple, prior[CODE].values))
    rows = needed.drop_duplicates(CODE)
    return rows.loc[
        [tuple(k) not in keys for k in rows[CODE].values], CODE + ["tree_id", "node"]
    ].sort_values(CODE)


def prepare(folder, archive=None):
    trees, data, inputs_hash = inputs()
    records, vectors = forecast_archive(trees, data, archive)
    write_csv(records, folder / VALIDATION)
    choices, pairs, versions = [], [], []
    for tid, (group, region, tree) in sorted(trees.items()):
        print("Search", tid, flush=True)
        meta = dict(series=group, region=region, tree_id=tid)
        for label, replay, changed in scenarios(tree, data[region], vectors):
            versions.append(dict(**meta, scenario=label, weeks_changed=changed))
            if not label.startswith("window_"):
                for pair in parent_pairs(replay):
                    pairs.append(
                        dict(series=group, region=region, scenario=label, **pair)
                    )
            choices.extend(aggregate(replay, search(replay, meta, label), TREES / tid))
    frame = pd.DataFrame(choices)
    write_csv(frame, folder / CHOICES)
    write_csv(pd.DataFrame(pairs), folder / "pairs.csv")
    write_csv(pd.DataFrame(versions), folder / "versions.csv")
    _, scores = prior_weeks()
    pending = queue(frame, scores)
    write_csv(pending, folder / "queue.csv")
    print(f"{len(pending)} programs, {len(pending)*35} weeks", flush=True)
    atomic_write_json(
        folder / "selection.json",
        dict(
            inputs=inputs_hash,
            image=IMAGE,
            files={
                p.name: sha256_file(p) for p in sorted(folder.iterdir()) if p.is_file()
            },
        ),
    )


def checked(folder):
    spec = read_json(folder / "selection.json")
    for name, digest in spec["inputs"].items():
        require(sha256_file(ROOT / name) == digest, name)
    for name, digest in spec["files"].items():
        require(sha256_file(folder / name) == digest, name)
    require(spec["image"] == IMAGE, "Image mismatch")
    return spec


def retry_interrupted(folder):
    for path in folder.glob("weeks/*.json"):
        row = read_json(path)
        if row.get("error_type") == "ContainerExecutionError":
            logs = sorted(
                (folder / "folds").glob(path.stem + "*/stdout_stderr.txt"),
                key=lambda p: p.stat().st_mtime_ns,
            )
            if logs and "Container exited with status 130." in logs[-1].read_text():
                path.rename(path.with_suffix(".interrupted"))


def evaluate(folder, workers):
    selection = checked(folder)
    require(series.image_id() == IMAGE, "Unexpected Docker image")
    context = dict(
        queue=sha256_file(folder / "queue.csv"),
        image=selection["image"],
        inputs={
            name: digest
            for name, digest in selection["inputs"].items()
            if name.startswith(("data/stage1/", "src/nir_stage0/", "src/nir_stage1/"))
        },
    )
    checkpoint = folder / "context.json"
    if checkpoint.exists():
        require(read_json(checkpoint) == context, "Checkpoint mismatch")
    else:
        require(not (folder / "programs").exists(), "Unverified checkpoints")
        atomic_write_json(checkpoint, context)
    pending = read(folder / "queue.csv")
    spec = series.protocol()
    data = {r: series.dataset(loc) for r, loc in spec["locations"].items()}

    def run(row):
        path = TREES / row.tree_id / "nodes" / row.node / "candidate.py"
        require(sha256_file(path) == row.program_sha256, str(path))
        directory = folder / "programs" / row.region / row.program_sha256
        retry_interrupted(directory)
        report, _ = evaluate_program(
            path,
            data[row.region],
            split="test",
            image=IMAGE,
            artifact_root=directory,
            checkpoint=True,
        )
        require(
            report["program_sha256"] == row.program_sha256
            and report["total_weeks"] == 35,
            str(path),
        )
        retry_interrupted(directory)
        require(
            len(list((directory / "weeks").glob("*.json"))) == 35,
            "Interrupted execution, resume evaluate",
        )
        print(row.region, row.tree_id[-3:], row.node, report["status"], flush=True)
        return [dict(region=row.region, **fold) for fold in report["folds"]]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = [r for group in pool.map(run, pending.itertuples()) for r in group]
    write_csv(pd.DataFrame(rows).reindex(columns=WEEK), folder / TEST)
    atomic_write_json(
        folder / "evaluation.json",
        dict(
            selection=sha256_file(folder / "selection.json"),
            image=IMAGE,
            forecasts=sha256_file(folder / TEST),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "evaluate", "report", "verify"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "prepare":
            with TemporaryDirectory(dir=WORK) as tmp:
                folder = Path(tmp)
                archive = (
                    OUTPUT / VALIDATION if (OUTPUT / VALIDATION).exists() else None
                )
                prepare(folder, archive)
                if (WORK / "context.json").exists():
                    require(
                        read_json(WORK / "context.json")["queue"]
                        == sha256_file(folder / "queue.csv"),
                        "Queue changed, preserve previous run in a separate directory",
                    )
                for file in sorted(
                    folder.iterdir(), key=lambda p: p.name == "selection.json"
                ):
                    file.replace(WORK / file.name)
        elif args.command == "evaluate":
            evaluate(WORK, args.workers)
        else:
            from stage8_report import publish

            publish(args.command == "verify")


if __name__ == "__main__":
    main()
