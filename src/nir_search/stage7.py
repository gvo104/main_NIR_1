"""Paired validation study of deterministic root probes on frozen trees."""

import argparse
import gzip
import io
from dataclasses import replace
from random import Random
from statistics import mean
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from nir_stage1.prepare import ROOT
from nir_stage2.tree import atomic_write_json, read_json, sha256_file
from .child_order import reorder_children
from .models import SearchState
from .policies import make_policy
from .policies.switch import SWITCH_OPTIONS
from .simulator import simulate
from .tree_source import load_tree

DATA = ROOT / "docs/results/data"
TREES = ROOT / "data/stage2/trees"
PILOT = ("greedy", "futs", *SWITCH_OPTIONS)
BUDGETS = (5, 10, 20)
ORDERS = 200
KEY = ["region", "tree_id", "root_hit", "policy"]


def exact_gain(tree, name, budget=5):
    """Integrate over the next unseen child, independent and uniform per parent."""
    if name not in PILOT:
        raise ValueError("Exact integration requires a deterministic stage 7 policy")
    policy = make_policy(name)
    root = tree.observation(tree.root_id, 0)
    rng = Random(0)

    def visit(nodes, best):
        if len(nodes) == budget + 1:
            return 100 * (1 - best / root.mae)
        state = SearchState(
            nodes, tree.branch_factor, tree.max_depth, tree.root_branch_factor, budget
        )
        by_id = {n.node_id: n for n in nodes}
        parent = policy.select_parent(state, rng)
        unseen = [n for n in tree.nodes[parent].children if n not in by_id]
        cursor = parent
        while cursor is not None:
            node = by_id[cursor]
            by_id[cursor] = replace(
                node,
                visits=node.visits + 1,
                revealed_children=node.revealed_children + int(cursor == parent),
            )
            cursor = node.parent_id
        outcomes = []
        for child in unseen:
            new = replace(tree.observation(child, len(nodes)), visits=1)
            outcomes.append(
                visit(
                    (*by_id.values(), new),
                    best if new.mae is None else min(best, new.mae),
                )
            )
        return mean(outcomes)

    return visit((root,), root.mae)


def trajectories(tree, policies, orders=ORDERS):
    root = tree.nodes[tree.root_id]
    hit = any(
        tree.nodes[n].mae is not None and tree.nodes[n].mae < root.mae
        for n in root.children
    )
    for seed in range(-1, orders):
        source = (
            tree if seed < 0 else reorder_children(tree, mode="shuffled", seed=seed)
        )
        for name in policies:
            events = simulate(
                source,
                make_policy(name),
                budget=max(BUDGETS),
                rng=Random(0),
                diagnostics=False,
            )["events"]
            if len(events) != max(BUDGETS) + 1:
                raise ValueError(f"short trajectory: {tree.tree_id}")
            for e in events:
                usage = e["resources"]["total"]
                yield dict(
                    tree_id=tree.tree_id,
                    root_hit=hit,
                    policy=name,
                    order=seed,
                    step=e["step"],
                    node=e["revealed_node"]["node_id"],
                    best=e["best_node_id"],
                    mae=e["best_mae"],
                    gain=100 * (1 - e["best_mae"] / root.mae),
                    depth=e["revealed_node"]["depth"],
                    planning=e["resources"]["planning"]["requests"],
                    requests=usage["requests"],
                    known_tokens=usage["known_input_tokens"]
                    + usage["known_output_tokens"],
                    missing_input=usage["requests"] - usage["input_tokens_coverage"],
                    missing_output=usage["requests"] - usage["output_tokens_coverage"],
                )


def paired(frame, keys, targets, metric="gain"):
    """Pair policies within a tree before averaging or omitting any region."""
    rows = []
    for group, part in frame.groupby(keys):
        wide = part.pivot(index=["region", "tree_id"], columns="policy", values=metric)
        for target in targets:
            for ref in wide.columns:
                if target == ref:
                    continue
                diff = wide[target] - wide[ref]
                if diff.isna().any():
                    raise ValueError("unpaired policies")
                omit = {
                    f"without_{reg}": diff.drop(reg, level=0).mean()
                    for reg in sorted(set(diff.index.get_level_values(0)))
                }
                rows.append(
                    dict(
                        zip(keys, group),
                        policy=target,
                        reference=ref,
                        mean=diff.mean(),
                        median=diff.median(),
                        minimum=diff.min(),
                        maximum=diff.max(),
                        wins=(diff > 1e-9).sum(),
                        ties=(diff.abs() <= 1e-9).sum(),
                        losses=(diff < -1e-9).sum(),
                        **omit,
                        **{tid: v for (_, tid), v in diff.items()},
                    )
                )
    return pd.DataFrame(rows)


def write_csv(frame, path):
    if path.suffix == ".gz":
        with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as stream:
            with io.TextIOWrapper(stream, encoding="utf-8", newline="") as out:
                frame.to_csv(out, index=False)
    else:
        frame.to_csv(path, index=False)


def plot_contrasts(exact, path):
    """Show the paired five-step differences, including ties on each tree."""
    import matplotlib as mpl
    from matplotlib.figure import Figure

    rows = exact.pivot(
        index=["region", "tree_id", "root_hit"], columns="policy", values="gain"
    )
    regions = {"us": "США", "california": "Калифорния", "new-york": "Нью-Йорк"}
    ids = sorted(rows.index, key=lambda x: (x[2], list(regions).index(x[0]), x[1][-3:]))
    labels = [regions[r] + " " + t[-3:] for r, t, _ in ids]
    with mpl.rc_context(
        {"svg.hashsalt": "stage7", "svg.fonttype": "none", "font.family": "DejaVu Sans"}
    ):
        fig = Figure(figsize=(11, 5.6), layout="constrained")
        axes = fig.subplots(1, 2, sharey=True)
        for ax, ref in zip(axes, ("greedy", "dfs")):
            data = (rows.best_branch - rows[ref]).reindex(ids)
            ax.barh(
                labels, data, color=["#11796e" if v > 0 else "#bc5036" for v in data]
            )
            for i, v in enumerate(data):
                ax.text(
                    v + (0.4 if v >= 0 else -0.4),
                    i,
                    f"{v:+.2f}".replace(".", ",") if abs(v) > 1e-9 else "0",
                    va="center",
                    ha="left" if v >= 0 else "right",
                    fontsize=10,
                )
            ax.set_xlim(-16.5, 16.5)
            ax.axvline(0, color="#35485d", linewidth=0.9)
            ax.axhline(
                sum(not hit for _, _, hit in ids) - 0.5,
                color="#aaa",
                ls="--",
                linewidth=0.9,
            )
            ax.set_title("По сравнению с " + ("Greedy" if ref == "greedy" else "DFS"))
            ax.set_xlabel("Разность улучшений, п. п.")
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="y", length=0)
        axes[0].invert_yaxis()
        fig.suptitle(
            "Выигрыш best_branch на пятом шаге · точное ожидание на validation",
            fontsize=15,
        )
        fig.savefig(path, metadata={"Date": None})


def analyze(trees, policies, targets, output, *, pilot=False):
    frames, exact, hashes = [], [], {}
    for region, tree in trees:
        if tree.tree_id in hashes:
            raise ValueError("duplicate tree")
        hashes[tree.tree_id] = tree.manifest_sha256
        frame = pd.DataFrame(trajectories(tree, policies))
        frame.insert(0, "region", region)
        frames.append(frame)
        for name in policies:
            exact.append(
                dict(
                    region=region,
                    tree_id=tree.tree_id,
                    root_hit=frame.root_hit.iloc[0],
                    policy=name,
                    step=5,
                    mode="exact",
                    gain=exact_gain(tree, name),
                )
            )
        print("Analyzed", tree.tree_id, flush=True)
    data = pd.concat(frames, ignore_index=True)
    shuffled = data[data.order >= 0]
    metrics = [
        "mae",
        "gain",
        "depth",
        "planning",
        "requests",
        "known_tokens",
        "missing_input",
        "missing_output",
    ]
    curves = shuffled.groupby(KEY + ["step"])[metrics].mean().reset_index()
    budgets = curves[curves.step.isin(BUDGETS)].copy()
    budgets["mode"] = "shuffled"
    stored = data[(data.order < 0) & data.step.isin(BUDGETS)][
        KEY + ["step"] + metrics
    ].copy()
    stored["mode"] = "stored"
    summary = pd.concat([budgets, stored, pd.DataFrame(exact)], ignore_index=True)
    overall = (
        summary.groupby(["mode", "step", "policy"])[metrics[1:]].mean().reset_index()
    )
    if pilot:
        ref = pd.read_csv(DATA / "stage6/depth.csv")
        ref = ref[ref.policy.isin(["greedy", "dfs", "futs"])].rename(
            columns={"budget": "step"}
        )
        check = ref.merge(
            budgets, on=["tree_id", "step", "policy", "region"], validate="1:1"
        )
        if len(check) != 81 or (check.gain_x - check.gain_y).abs().max() > 1e-9:
            raise ValueError("stage 6 baselines differ")
    caps = []
    for limit in (10, 20, 30):
        last = shuffled[shuffled.requests <= limit].groupby(KEY + ["order"]).tail(1)
        result = last.groupby(KEY)[["step", *metrics]].mean().reset_index()
        result["limit"] = limit
        caps.append(result)
    files = {
        "curves.csv": curves,
        "by_signal.csv": summary.groupby(["mode", "step", "root_hit", "policy"])
        .gain.agg(["size", "mean", "median", "min", "max"])
        .reset_index(),
        "tree.csv": summary,
        "overall.csv": overall,
        "paired.csv": paired(summary, ["mode", "step"], targets),
        "caps.csv": pd.concat(caps, ignore_index=True),
        "paths.csv.gz": data,
    }
    output.mkdir(parents=True, exist_ok=True)
    for file, frame in files.items():
        write_csv(frame, output / file)
    if pilot:
        plot_contrasts(summary[summary["mode"] == "exact"], output / "contrasts.svg")
        files["contrasts.svg"] = None
    atomic_write_json(
        output / "manifest.json",
        dict(
            trees=hashes,
            policies=list(policies),
            budgets=list(BUDGETS),
            order_seeds=[0, ORDERS - 1],
            stored_order=-1,
            exact_budget=5,
            split="validation",
            sources={
                str(path.relative_to(ROOT)): sha256_file(path)
                for path in sorted((ROOT / "src/nir_search").rglob("*.py"))
            },
            outputs={f: sha256_file(output / f) for f in files},
        ),
    )
    print(
        overall.pivot(index="policy", columns=["mode", "step"], values="gain").round(4)
    )


def development_trees():
    table = pd.read_csv(DATA / "stage6/structure.csv")
    sources = read_json(DATA / "search-series/sources.json")
    hashes = {
        tid: digest
        for key, v in sources.items()
        if "orders" in key
        for tid, digest in v["trees"].items()
    }
    if len(hashes) != 9 or set(hashes) != set(table.tree_id):
        raise ValueError("expected the nine development trees")
    for row in table.itertuples():
        tree = load_tree(TREES / row.tree_id)
        if tree.manifest_sha256 != hashes[row.tree_id]:
            raise ValueError(row.tree_id)
        baseline = tree.nodes[tree.root_id]
        hits = sum(
            tree.nodes[n].mae is not None and tree.nodes[n].mae < baseline.mae
            for n in baseline.children
        )
        if hits != row.root_better:
            raise ValueError(f"stage 6 first level mismatch: {tree.tree_id}")
        yield row.region, tree


def pilot_run(output):
    analyze(
        development_trees(),
        PILOT,
        ("full_switch", "early", "temporary", "best_branch", "best_temporary"),
        output,
        pilot=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    directory = DATA / "stage7"
    if parser.parse_args().verify:
        with TemporaryDirectory() as tmp:
            pilot_run(Path(tmp))
            for path in Path(tmp).iterdir():
                if path.read_bytes() != (directory / path.name).read_bytes():
                    raise ValueError(f"Rebuild mismatch: {path.name}")
            print("Rebuilt all stage 7 pilot outputs byte-for-byte")
    else:
        pilot_run(directory)
