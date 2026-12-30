"""Verify the published stage 7 series offline, without executing candidate code."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from nir_search import stage7_series as series
from nir_stage1.evaluate import write_fold_inputs
from nir_stage2.tree import read_json, sha256_file

DATA = series.ROOT / "docs/results/data/stage7/independent"
VALIDATION = DATA / "validation"
TEST = DATA / "test"
KEY = series.CODES


def verify_selection(spec, output):
    """Repeat the search in a fresh directory, bypassing cached choices."""
    original = series.VALIDATION
    try:
        series.VALIDATION = output
        series.compare(spec)
    finally:
        series.VALIDATION = original
    selection = VALIDATION / "selection.json"
    if (output / selection.name).read_bytes() != selection.read_bytes():
        raise ValueError("Rebuilt selection differs from the published manifest")
    for name, digest in read_json(selection)["files"].items():
        if sha256_file(VALIDATION / name) != digest:
            raise ValueError(name)
    manifest = read_json(TEST / "manifest.json")
    if manifest["selection"] != sha256_file(selection):
        raise ValueError("Test used a different selection")
    for name, digest in manifest["files"].items():
        if sha256_file(TEST / name) != digest:
            raise ValueError(name)


def diagnostics(choices, results, candidate):
    """Rebuild the post-hoc contrasts with the original validation choices."""
    paths = pd.read_csv(VALIDATION / "paths.csv.gz")
    trials = choices[choices.order >= 0]
    keys = ["tree_id", "order", "policy"]
    fourth = paths.loc[paths.step == 4, keys + ["node"]]
    selected = trials[(trials.policy == candidate) & (trials.step == 20)]
    branches = (
        selected.merge(fourth, on=keys, validate="1:1")
        .groupby(["tree_id", "node", "best"])
        .size()
        .rename("orders")
        .reset_index()
    )
    yield "fourth_step.csv", branches

    weeks = results.assign(base=(results.truth - results.persistence).abs())
    periods = []
    for label, part in [("full", weeks), ("last28", weeks[weeks.date > "2025-11-15"])]:
        totals = part.groupby(KEY)[["error", "base"]].sum()
        gain = (100 * (1 - totals.error / totals.base)).rename(label)
        periods.append(
            trials.join(gain, on=KEY)
            .groupby(["tree_id", "policy", "step"])[label]
            .mean()
        )
    yield "sensitivity.csv", pd.concat(periods, axis=1).reset_index()


def verify_test(spec, output):
    refs = []
    folds = {}
    for region, location in spec["locations"].items():
        for fold in series.dataset(location).folds("test"):
            date = fold.target_end_date.isoformat()
            folds[region, date] = fold
            refs.append(
                dict(
                    region=region,
                    date=date,
                    truth=fold.truth,
                    persistence=fold.history[-1][1],
                    ridge=series.forecast_manual_ridge(fold),
                )
            )
    refs = pd.DataFrame(refs)
    pd.testing.assert_frame_equal(refs, pd.read_csv(TEST / "references.csv"))
    baseline = pd.DataFrame(
        {
            f"{method}_mae": (refs.truth - refs[method])
            .abs()
            .groupby(refs.region)
            .mean()
            for method in ["persistence", "ridge"]
        }
    )
    baseline["ridge_gain"] = 100 * (1 - baseline.ridge_mae / baseline.persistence_mae)
    pd.testing.assert_frame_equal(
        baseline.reset_index(), pd.read_csv(TEST / "baselines.csv")
    )

    programs = pd.read_csv(VALIDATION / "programs.csv")
    weeks = pd.read_csv(TEST / "weeks.csv.gz").rename(
        columns={"target_end_date": "date"}
    )
    expected = programs[KEY].merge(refs, on="region")
    results = expected.merge(
        weeks, on=KEY + ["date"], how="outer", validate="1:1", indicator=True
    )
    if not results["_merge"].eq("both").all() or not results.status.eq("PASS").all():
        raise ValueError("Incomplete test coverage")
    results["error"] = (results.truth - results.prediction).abs()
    np.testing.assert_allclose(results.error, results.absolute_error)
    scores = (
        results.groupby(KEY).error.agg(test_mae="mean", successful="size").reset_index()
    )
    scores["status"] = "PASS"
    saved = pd.read_csv(TEST / "programs.csv")
    pd.testing.assert_frame_equal(
        scores.set_index(KEY).sort_index(),
        saved[scores.columns].set_index(KEY).sort_index(),
    )
    choices = pd.read_csv(VALIDATION / "choices.csv.gz")
    series.summarize_test(
        choices, scores, baseline.persistence_mae.to_dict(), spec["candidate"], output
    )
    for name in ["tree.csv", "overall.csv", "paired.csv"]:
        pd.testing.assert_frame_equal(
            pd.read_csv(output / name), pd.read_csv(TEST / name)
        )
    for name, table in diagnostics(choices, results, spec["candidate"]):
        pd.testing.assert_frame_equal(table, pd.read_csv(DATA / name))
    for item in read_json(DATA / "retries.json"):
        _, region, digest, _, date = Path(item["folder"]).parts
        if not (
            (weeks.region == region)
            & (weeks.program_sha256 == digest)
            & (weeks.date == date)
        ).any():
            raise ValueError(item["folder"])
        folder = output / digest / date
        write_fold_inputs(folds[region, date], folder)
        for name in ["history.csv", "task.json"]:
            if sha256_file(folder / "input" / name) != item[name]:
                raise ValueError(name)
    print(
        f"Verified {len(choices)} choices, {len(scores)} programs, {len(weeks)} weeks"
    )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        spec = series.protocol()
        verify_selection(spec, Path(tmp) / "validation")
        verify_test(spec, Path(tmp))
