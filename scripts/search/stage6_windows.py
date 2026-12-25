"""Validation stability and resource accounting on saved trajectories."""

import gzip
import json
import re
from collections import defaultdict
import numpy as np
import pandas as pd

from nir_stage2.plot_forecasts import _aligned_predictions
from nir_stage2.resources import summarize_usage
from stage6 import (
    inputs,
    WORK,
    ROOT,
    SOURCES,
    BUDGETS,
    stage4,
    sha256_file,
    read_json,
    require,
)
from stage6_mechanisms import run_tasks

EVENT = re.compile(rb'"revealed_node":\{"node_id":"n(\d+)"')
BEST = re.compile(rb'"best_node_id":"n(\d+)"')


def window_scores(tree, folder, folds):
    errors = np.full((len(tree.nodes), 35), np.inf)
    for name, node in tree.nodes.items():
        if node.mae is None:
            continue
        path = folder / "nodes" / name
        (report,) = (ROOT / "artifacts/stage2/runs" / tree.tree_id / "raw" / name).glob(
            "*/report.json"
        )
        values = _aligned_predictions(
            read_json(report),
            folds,
            code_sha256=sha256_file(path / "candidate.py"),
            validation=read_json(path / "validation.json"),
        )
        errors[int(name[1:])] = np.abs(np.array(values) - [f.truth for f in folds])
    keep = np.ones((32, 35), bool)
    for i in range(32):
        keep[i, i : i + 4] = False
    scores = np.stack([errors[:, mask].mean(axis=1) for mask in keep], axis=1)
    return scores


def resources(tree):
    out = np.zeros((len(tree.nodes), 2, 5), dtype=np.int64)
    for n, node in tree.nodes.items():
        for k, requests in enumerate(
            (
                tree.generation_usage.get(n, ()),
                tree.planning_usage.get(node.parent_id, ()),
            )
        ):
            usage = summarize_usage(requests)
            out[int(n[1:]), k] = [
                usage[field]
                for field in (
                    "requests",
                    "known_input_tokens",
                    "known_output_tokens",
                    "input_tokens_coverage",
                    "output_tokens_coverage",
                )
            ]
    return out


def unpack(stream, tid, main):
    for line in stream:
        header = json.loads(line.split(b'"events":', 1)[0].rstrip(b",") + b"}")
        if header["tree_id"] != tid or header.get("mode") == "reverse":
            continue
        nodes = tuple(map(int, EVENT.findall(line)))
        winners = tuple(map(int, BEST.findall(line)))
        require(len(nodes) == len(winners) and len(nodes) in (6, 11, 21), "events")
        yield (
            ("main" if main else header["mode"]),
            header["policy"],
            len(nodes) - 1,
        ), nodes, winners


def process(tid):
    region, tree, path, folder, _ = next(
        item for item in inputs() if item[1].tree_id == tid
    )
    folds = stage4.datasets()[region].folds("validation")
    scores = window_scores(tree, path, folds)
    usage = resources(tree)
    loss = np.array(
        [
            (
                tree.nodes[f"n{i:03d}"].mae
                if tree.nodes[f"n{i:03d}"].mae is not None
                else np.inf
            )
            for i in range(len(tree.nodes))
        ]
    )
    parent = np.array(
        [int(n.parent_id[1:]) if n.parent_id else -1 for n in tree.nodes.values()]
    )
    original = next(
        name
        for name, v in SOURCES.items()
        if "orders" not in name and tid in v["trees"]
    )
    source = ROOT / "artifacts/search" / original / "trajectories.jsonl"
    require(
        sha256_file(source) == SOURCES[original]["outputs"][source.name], str(source)
    )
    groups = defaultdict(list)
    with source.open("rb") as stream:
        for key, seq, winners in unpack(stream, tid, True):
            groups[key].append((seq, winners))
    with gzip.open(folder / "trajectories.jsonl.gz", "rb") as stream:
        for key, seq, winners in unpack(stream, tid, False):
            groups[key].append((seq, winners))
    windows = []
    curves = []
    caps = []
    for (mode, policy, length), paths in groups.items():
        seq, winners = map(np.array, zip(*paths))
        require(
            len(seq)
            == (
                1
                if policy in ["greedy", "futs", "bg_mcts"]
                else 1000 if mode == "main" else 100
            )
            * (200 if mode == "shuffled" else 1),
            "trajectory count",
        )
        baseline = loss[0]
        gains = 100 * (1 - loss[winners] / baseline)
        require(
            np.array_equal(np.minimum.accumulate(loss[seq], axis=1), loss[winners]),
            "best-so-far",
        )
        common = dict(
            tree_id=tid, region=region, mode=mode, policy=policy, trajectories=len(seq)
        )
        for b in BUDGETS:
            if b > length or (policy == "bg_mcts" and length != b):
                continue
            prefix = seq[:, : b + 1]
            changed = np.zeros((len(seq), 32), dtype=bool)
            delta = np.zeros((len(seq), 32))
            for start in range(0, len(seq), 2000):
                batch = prefix[start : start + 2000]
                values = scores[batch]
                idx = values.argmin(axis=1)
                chosen = batch[np.arange(len(batch))[:, None], idx]
                changed[start : start + len(batch)] = (
                    chosen != winners[start : start + len(batch), b, None]
                )
                delta[start : start + len(batch)] = 100 * (
                    1 - values.min(axis=1) / scores[0]
                )
            for i in range(32):
                windows.append(
                    dict(
                        **common,
                        budget=b,
                        window=i + 1,
                        start=folds[i].target_end_date,
                        end=folds[i + 3].target_end_date,
                        changed=changed[:, i].mean(),
                        gain=delta[:, i].mean(),
                        persistence=scores[0, i],
                    )
                )
        if length != 20:
            continue
        costs = usage[seq, :, :]
        parents = parent[seq]
        for j in range(1, 21):
            already = (parents[:, 1:j] == parents[:, j, None]).any(axis=1)
            costs[already, j, 1] = 0
        total = costs.sum(axis=2).cumsum(axis=1)
        for j in range(21):
            req, inp, out, inc, outc = total[:, j].mean(axis=0)
            curves.append(
                dict(
                    **common,
                    step=j,
                    gain=gains[:, j].mean(),
                    requests=req,
                    input_tokens=inp,
                    output_tokens=out,
                    input_coverage=inc / req if req else 1,
                    output_coverage=outc / req if req else 1,
                )
            )
        for limit in (10, 20, 30):
            last = (total[:, :, 0] <= limit).sum(axis=1) - 1
            x = total[np.arange(len(seq)), last]
            caps.append(
                dict(
                    **common,
                    limit=limit,
                    gain=gains[np.arange(len(seq)), last].mean(),
                    steps=last.mean(),
                    requests=x[:, 0].mean(),
                    known_tokens=x[:, 1:3].sum(axis=1).mean(),
                    input_coverage=x[:, 3].sum() / x[:, 0].sum(),
                    output_coverage=x[:, 4].sum() / x[:, 0].sum(),
                )
            )
    for name, rows in [("windows", windows), ("curves", curves), ("caps", caps)]:
        pd.DataFrame(rows).to_csv(WORK / f"{name}-{tid}.csv", index=False)
    print("windows and resources", tid, flush=True)


if __name__ == "__main__":
    run_tasks(process, 2)
