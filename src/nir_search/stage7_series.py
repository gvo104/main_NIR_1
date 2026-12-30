"""Preflight, generation and independent validation/test for the stage 7 protocol."""

import argparse
import fcntl
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

import pandas as pd

from nir_stage1.evaluate import evaluate_program
from nir_stage1.manual_ridge import forecast_manual_ridge
from nir_stage1.prepare import ROOT, DATA_PATH, REGION_NAMES, load_verified_dataset
from nir_stage2.analysis import analyze_tree
from nir_stage2.config import load_stage2_config
from nir_stage2.pipeline import build_tree
from nir_stage2.planning import planner_protocol
from nir_stage2.prompts import (
    build_data_overview,
    task_contract,
    prompt_template,
    RESPONSE_CONTRACTS,
)
from nir_stage2.tree import (
    atomic_write_json,
    freeze_tree,
    read_json,
    sha256_file,
    sha256_bytes,
)

from .stage7 import BUDGETS, ORDERS, TREES, analyze, paired, write_csv
from .tree_source import load_tree

CONFIG = ROOT / "config/stage7"
PROTOCOL = CONFIG / "protocol.json"
WORK = ROOT / "artifacts/stage7/independent"
VALIDATION = WORK / "validation"
IMAGE = "nir-stage0-executor:latest"
CODES = ["region", "program_sha256"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def protocol():
    spec = read_json(PROTOCOL)
    for name, digest in spec["inputs"].items():
        require(sha256_file(ROOT / name) == digest, f"Protocol input changed: {name}")
    require(
        spec["budgets"] == list(BUDGETS) and spec["orders"] == ORDERS,
        "Search settings changed",
    )
    return spec


def image_id():
    return subprocess.check_output(
        ["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"], text=True
    ).strip()


def dataset(loc):
    path = DATA_PATH.parent / loc / DATA_PATH.name
    data = load_verified_dataset(path)
    require(data.location == loc, "Region mismatch")
    folds = data.folds("test")
    calendar = read_json(path.parent / "test_manifest.json")
    require(len(data.folds("validation")) == len(folds) == 35, "Incomplete seasons")
    for field in ("target_end_date", "reference_date", "issue_date"):
        require(
            [getattr(f, field).isoformat() for f in folds] == calendar[field + "s"],
            field,
        )
    require(
        [len(f.history) for f in folds] == calendar["history_rows"], "History mismatch"
    )
    return data


def preflight(spec, env_file):
    print("Docker", image_id())
    configs = {}
    for region, loc in spec["locations"].items():
        config = load_stage2_config(
            env_file=env_file, settings_file=CONFIG / f"{region}.toml", repo_root=ROOT
        )
        require(config.location == loc and config.llm.executor_image == IMAGE, region)
        overview = build_data_overview(
            dataset(loc),
            include_lag_counts=True,
            include_control_cases=True,
            include_root_analysis=True,
        )
        require(REGION_NAMES[loc] + " influenza" in task_contract(overview), region)
        template = prompt_template(
            profile=config.prompt.profile,
            data_overview=overview,
            revision=config.prompt.revision,
            response_contract=RESPONSE_CONTRACTS[config.prompt.revision],
        )
        require(
            sha256_bytes(template.encode()) == spec["templates"][region],
            "Template mismatch",
        )
        require(
            planner_protocol(config) == spec["profile"]["planning"], "Planner mismatch"
        )
        configs[region] = config
        print(region, loc, "validation/test calendars OK, prompt OK")
    for tid in spec["trees"]:
        print(tid, "frozen" if (TREES / tid).exists() else "pending")
    return configs


def verified_tree(spec, tid):
    tree = load_tree(TREES / tid)
    region = spec["trees"][tid]
    require(
        tree.tree_id == tid
        and tree.provenance["task"]["location"] == spec["locations"][region],
        tid,
    )
    metadata = read_json(TREES / tid / "tree.json")
    for key in ("generator", "planning", "limits"):
        require(metadata[key] == spec["profile"][key], f"{tid} {key} mismatch")
    require(
        metadata["task"]["baseline_sha256"]
        == sha256_file(ROOT / "scripts/stage1/baseline.py"),
        tid,
    )
    require(
        metadata["prompt"]["revision"] == "root-analysis"
        and metadata["prompt"]["template_sha256"] == spec["templates"][region],
        tid,
    )
    return tree


def generate(spec, args):
    configs = preflight(spec, args.env_file)
    require(not args.retry_planner or args.tree, "Specify --tree with --retry-planner")
    if args.tree:
        require(args.tree in spec["trees"], "Unknown tree")
    for tid, region in spec["trees"].items():
        if args.tree and tid != args.tree:
            continue
        if not (TREES / tid).exists():
            print("Building", tid, flush=True)
            _, path = build_tree(
                configs[region], tree_id=tid, retry_planner=args.retry_planner
            )
            analyze_tree(path)
            # Publish only a complete frozen tree, including its manifest.
            with TemporaryDirectory(dir=TREES) as tmp:
                frozen = freeze_tree(path, destination_root=tmp)
                frozen.rename(TREES / tid)
        verified_tree(spec, tid)
        print("Verified", tid, flush=True)


def selection(paths, trees, policies):
    subset = paths[paths.step.isin(BUDGETS)].copy()
    keys = ["tree_id", "policy", "step", "order"]
    expected = pd.MultiIndex.from_product(
        [list(trees), policies, BUDGETS, range(-1, ORDERS)], names=keys
    )
    actual = pd.MultiIndex.from_frame(subset[keys])
    require(
        actual.is_unique and actual.sort_values().equals(expected.sort_values()),
        "Invalid selection coverage",
    )
    programs = {}
    for tid, (region, tree) in trees.items():
        directory = TREES / tid
        for nid in sorted(
            set(subset.loc[subset.tree_id == tid, "best"]) | {tree.root_id}
        ):
            node = tree.nodes[nid]
            require(node.mae is not None, "Invalid selected program")
            program = directory / "nodes" / nid / "candidate.py"
            programs[tid, nid] = (
                region,
                sha256_file(program),
                str(program.relative_to(ROOT)),
                node.mae,
            )
    rows = pd.DataFrame(
        [
            dict(
                tree_id=k[0],
                best=k[1],
                region=r,
                program_sha256=h,
                program=p,
                expected_mae=v,
            )
            for k, (r, h, p, v) in programs.items()
        ]
    )
    chosen = subset.merge(
        rows, on=["tree_id", "best", "region"], how="left", validate="m:1"
    )
    require(chosen.expected_mae.eq(chosen.mae).all(), "Validation score mismatch")
    return (
        chosen[keys + ["region", "best", "mae", "program_sha256"]],
        rows.drop_duplicates(CODES)[CODES + ["program"]],
    )


def compare(spec):
    trees = {
        tid: (region, verified_tree(spec, tid)) for tid, region in spec["trees"].items()
    }
    output = VALIDATION
    if (output / "selection.json").exists():
        check_selection(spec)
        print("Reusing frozen validation choices")
        return
    analyze(trees.values(), spec["policies"], [spec["candidate"]], output)
    paths = pd.read_csv(output / "paths.csv.gz", float_precision="round_trip")
    choices, programs = selection(paths, trees, spec["policies"])
    write_csv(choices, output / "choices.csv.gz")
    write_csv(programs, output / "programs.csv")
    atomic_write_json(
        output / "selection.json",
        dict(
            protocol=sha256_file(PROTOCOL),
            trees={tid: t.manifest_sha256 for tid, (_, t) in trees.items()},
            files={
                p.name: sha256_file(p)
                for p in sorted(output.iterdir())
                if p.is_file()
                and p.suffix in (".csv", ".gz", ".json")
                and p.name != "selection.json"
            },
        ),
    )
    print(
        len(choices),
        "choices;",
        len(programs),
        "programs including persistence;",
        35 * len(programs),
        "Docker weeks",
    )


def check_selection(spec):
    frozen = read_json(VALIDATION / "selection.json")
    require(
        frozen["protocol"] == sha256_file(PROTOCOL), "Protocol changed after selection"
    )
    require(set(frozen["trees"]) == set(spec["trees"]), "Tree set changed")
    for tid, digest in frozen["trees"].items():
        require(verified_tree(spec, tid).manifest_sha256 == digest, tid)
    require(
        {"choices.csv.gz", "programs.csv", "paths.csv.gz"} <= frozen["files"].keys(),
        "Incomplete selection manifest",
    )
    for file, digest in frozen["files"].items():
        require(sha256_file(VALIDATION / file) == digest, file)


def summarize_test(choices, scores, baseline, target, output):
    joined = choices.merge(scores, on=CODES, validate="m:1", how="left")
    require(joined.status.isin(["PASS", "ERROR"]).all(), "Missing evaluation")
    joined["mode"] = joined.order.map(
        lambda seed: "stored" if seed == -1 else "shuffled"
    )
    joined["success"] = joined.status.eq("PASS")
    require(joined.success.eq(joined.test_mae.notna()).all(), "Inconsistent status")
    joined["fallback_mae"] = joined.test_mae.fillna(joined.region.map(baseline))
    joined["gain"] = 100 * (1 - joined.fallback_mae / joined.region.map(baseline))
    keys = ["mode", "step", "policy"]
    tree = (
        joined.groupby(keys + ["region", "tree_id"])[
            ["success", "test_mae", "fallback_mae", "gain"]
        ]
        .mean()
        .reset_index()
    )
    overall = tree.groupby(keys)[["success", "gain"]].mean().reset_index()
    write_csv(tree, output / "tree.csv")
    write_csv(overall, output / "overall.csv")
    write_csv(paired(tree, ["mode", "step"], [target]), output / "paired.csv")
    print(
        overall.pivot(index="policy", columns=["mode", "step"], values="gain").round(3)
    )


def evaluate(spec, workers):
    check_selection(spec)
    choices = pd.read_csv(VALIDATION / "choices.csv.gz")
    programs = pd.read_csv(VALIDATION / "programs.csv")
    output = WORK / "test"
    context = {
        "selection": sha256_file(VALIDATION / "selection.json"),
        "image": image_id(),
    }
    if (output / "context.json").exists():
        require(
            read_json(output / "context.json") == context, "Test checkpoint mismatch"
        )
    else:
        atomic_write_json(output / "context.json", context)
    datasets = {r: dataset(loc) for r, loc in spec["locations"].items()}

    def run(row):
        path = ROOT / row.program
        require(sha256_file(path) == row.program_sha256, row.program)
        report, _ = evaluate_program(
            path,
            datasets[row.region],
            split="test",
            image=IMAGE,
            artifact_root=WORK / "programs" / row.region / row.program_sha256,
            checkpoint=True,
        )
        require(
            report["program_sha256"] == row.program_sha256
            and report["total_weeks"] == 35,
            row.program,
        )
        return report

    scores = []
    weeks = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (row, report) in enumerate(
            zip(
                programs.itertuples(), pool.map(run, programs.itertuples()), strict=True
            ),
            1,
        ):
            ident = dict(region=row.region, program_sha256=row.program_sha256)
            scores.append(
                dict(
                    **ident,
                    status=report["status"],
                    test_mae=report["mae"],
                    successful=report["successful_weeks"],
                )
            )
            weeks.extend({**f, **ident} for f in report["folds"])
            print(i, len(programs), row.region, report["status"], flush=True)
    scores = pd.DataFrame(scores)
    write_csv(scores, output / "programs.csv")
    write_csv(pd.DataFrame(weeks), output / "weeks.csv.gz")
    refs = []
    for region, data in datasets.items():
        for f in data.folds("test"):
            refs.append(
                dict(
                    region=region,
                    date=f.target_end_date,
                    truth=f.truth,
                    persistence=f.history[-1][1],
                    ridge=forecast_manual_ridge(f),
                )
            )
    refs = pd.DataFrame(refs)
    write_csv(refs, output / "references.csv")
    baseline = (
        (refs.truth - refs.persistence).abs().groupby(refs.region).mean().to_dict()
    )
    digest = sha256_file(ROOT / "scripts/stage1/baseline.py")
    for region, mae in baseline.items():
        saved = scores[(scores.region == region) & (scores.program_sha256 == digest)]
        require(
            mae > 0 and len(saved) == 1 and math.isclose(saved.test_mae.iloc[0], mae),
            region,
        )
    ridge = (refs.truth - refs.ridge).abs().groupby(refs.region).mean()
    comparators = pd.DataFrame({"persistence_mae": baseline, "ridge_mae": ridge})
    comparators["ridge_gain"] = 100 * (
        1 - comparators.ridge_mae / comparators.persistence_mae
    )
    write_csv(comparators.rename_axis("region").reset_index(), output / "baselines.csv")
    summarize_test(choices, scores, baseline, spec["candidate"], output)
    atomic_write_json(
        output / "manifest.json",
        dict(
            **context,
            files={
                p.name: sha256_file(p)
                for p in sorted(output.iterdir())
                if p.suffix in (".csv", ".gz")
            },
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "generate"):
        sub = commands.add_parser(name)
        sub.add_argument("--env-file")
        if name == "generate":
            sub.add_argument("--tree")
            sub.add_argument("--retry-planner")
    commands.add_parser("compare")
    test = commands.add_parser("evaluate")
    test.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    spec = protocol()
    if args.command == "check":
        preflight(spec, args.env_file)
        return
    WORK.mkdir(exist_ok=True, parents=True)
    with (WORK / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "generate":
            generate(spec, args)
        elif args.command == "compare":
            compare(spec)
        else:
            evaluate(spec, args.workers)


if __name__ == "__main__":
    main()
