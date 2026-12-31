"""Decompose the fixed five-reveal comparison into weekly forecast errors."""

import numpy as np
import pandas as pd

from stage8 import CODE, OUTPUT, TREES, read, require, sha256_file, prior_weeks, TEST
from stage8_report import score_weeks

POLICIES = ["early", "greedy", "dfs", "best_branch"]
TREE = ["series", "region", "tree_id"]


def transfer(trees, data):
    choices = read(OUTPUT / "choices.csv.gz").query(
        "scenario=='original' and mode=='exact' and unit=='reveals' and budget==5 and policy in @POLICIES"
    )
    require(len(choices.groupby(TREE + ["policy"])) == 60, "Missing policies")
    require(
        np.allclose(
            choices.groupby(TREE + ["policy"]).probability.sum(), 1, atol=1e-10, rtol=0
        ),
        "Choice probabilities",
    )
    for row in choices.itertuples():
        path = TREES / row.tree_id / "nodes" / row.node / "candidate.py"
        require(
            sha256_file(path) == row.program_sha256
            and trees[row.tree_id][1] == row.region,
            str(path),
        )
    prior, _ = prior_weeks()
    weeks = pd.concat([prior, read(OUTPUT / TEST)], ignore_index=True)
    unique = choices[CODE].drop_duplicates()
    chosen = unique.merge(weeks, on=CODE, how="left", validate="one_to_many")
    require(
        len(unique) == 456 and len(chosen) == 15960 and chosen.status.eq("PASS").all(),
        "Incomplete test data",
    )
    scores = score_weeks(chosen, data)
    require(len(scores) == 456, "Missing scores")
    facts = []
    for region, ds in data.items():
        for i, fold in enumerate(ds.folds("test")):
            facts.append(
                dict(
                    region=region,
                    target_end_date=str(fold.target_end_date),
                    week=i + 1,
                    truth=fold.truth,
                    persistence=fold.history[-1][1],
                )
            )
    joined = choices.merge(chosen, on=CODE, validate="many_to_many").merge(
        pd.DataFrame(facts), on=["region", "target_end_date"], validate="many_to_one"
    )
    joined["error"] = (joined.prediction - joined.truth).abs()
    joined["base_error"] = (joined.persistence - joined.truth).abs()
    joined["weighted_error"] = joined.error * joined.probability
    key = TREE + ["week", "target_end_date", "truth", "persistence", "base_error"]
    weekly = (
        joined.groupby(key + ["policy"]).weighted_error.sum().unstack().reset_index()
    )
    require(
        len(weekly) == 15 * 35 and not weekly.isna().any().any(),
        "Missing weekly errors",
    )
    reference = read(OUTPUT / "policies.csv").query(
        "scenario=='original' and mode=='exact' and unit=='reveals' and budget==5 and policy in @POLICIES"
    )
    ref = reference.pivot(
        index=TREE, columns="policy", values=["test", "last28", "gain"]
    )
    rows = []
    for period, part in [("test", weekly), ("last28", weekly[weekly.week > 7])]:
        total = part.groupby(TREE)[["base_error", *POLICIES]].sum()
        gains = 100 * (1 - total[POLICIES].div(total.base_error, axis=0))
        require(
            np.allclose(
                gains, ref[period][gains.columns].astype(float), rtol=0, atol=1e-8
            ),
            period,
        )
        for rival in POLICIES[1:]:
            detail = part[key].copy()
            detail["period"] = period
            detail["rival"] = rival
            detail["early_error"] = part.early
            detail["rival_error"] = part[rival]
            detail["denominator"] = part.groupby(TREE).base_error.transform("sum")
            detail["contribution"] = (
                100 * (part[rival] - part.early) / detail.denominator
            )
            require(
                np.allclose(
                    detail.groupby(TREE).contribution.sum(),
                    gains.early - gains[rival],
                    rtol=0,
                    atol=1e-8,
                ),
                rival,
            )
            rows.append(detail)
    contributions = pd.concat(rows, ignore_index=True)
    contrasts = []
    for rival in POLICIES[1:]:
        item = ref.index.to_frame(index=False)
        item["rival"] = rival
        for period in ("gain", "test", "last28"):
            item[period] = (
                ref[period].early.astype(float) - ref[period][rival].astype(float)
            ).values
        contrasts.append(item)
    differences = pd.concat(contrasts, ignore_index=True)
    series = (
        contributions.groupby(["series", "rival", "period", "week", "target_end_date"])
        .contribution.mean()
        .reset_index()
    )
    series["absolute"] = series.contribution.abs()
    biggest = (
        series.sort_values(["absolute", "week"], ascending=[False, True])
        .groupby(["series", "rival", "period"])
        .head(3)
    )
    leaders = joined[
        [
            "series",
            "region",
            "tree_id",
            "policy",
            "node",
            "program_sha256",
            "week",
            "target_end_date",
            "prediction",
            "truth",
            "probability",
            "weighted_error",
        ]
    ]
    return dict(
        transfer=differences,
        weekly=contributions,
        weekly_series=series,
        largest=biggest,
        program_errors=leaders,
        coverage=unique.merge(scores, on=CODE, validate="one_to_one"),
    )
