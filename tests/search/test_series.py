from collections import Counter
from types import SimpleNamespace

import pytest

from nir_search.config import ROOT


@pytest.fixture
def series_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/search"))
    import series
    import series_forecasts

    return series, series_forecasts


def test_tied_selection_and_shared_baseline(series_modules):
    series, forecasts = series_modules
    assert series.modal_node(Counter({"n010": 2, "n004": 2})) == "n004"
    from matplotlib.figure import Figure
    from datetime import date

    ax = Figure().subplots()
    folds = [SimpleNamespace(target_end_date=date(2025, 1, 1))]
    chosen = [
        dict(policy=p, node_id="n000" if p == "greedy" else "n001", total_runs=1)
        for p in ("greedy", "futs", "bg_mcts")
    ]
    values = dict(
        truth=[10], baseline=[7], manual_ridge=[6], greedy=[7], futs=[9], bg_mcts=[9]
    )
    forecasts.draw(ax, folds, values, chosen)
    assert len(ax.lines) == 4
    assert "Greedy" in ax.lines[1].get_label()
    assert "FUTS" in ax.lines[-1].get_label() and "BG-MCTS" in ax.lines[-1].get_label()


def test_regional_mean_weights_trees_not_experiments(series_modules):
    series, _ = series_modules
    rows = []
    for region in series.REGIONS:
        for i, score in enumerate((0, 30, 30)):
            for policy in series.LABELS:
                for budget in series.BUDGETS:
                    rows.append(
                        dict(
                            region=region,
                            tree_id=f"{region}-{i}",
                            policy=policy,
                            budget=budget,
                            best_mae=score,
                            improvement_pct=score,
                            oracle_gap=score,
                            beats_baseline=1,
                            beats_ridge=1,
                            reaches_oracle=0,
                            error_rate=0,
                            planning_requests=0,
                            generation_requests=0,
                            total_known_input_tokens=0,
                            total_known_output_tokens=0,
                            total_input_tokens_coverage=0,
                            total_output_tokens_coverage=0,
                        )
                    )
    regional, overall = series.aggregate(rows)
    assert len(regional) == 63 and len(overall) == 21
    assert all(r["best_mae"] == 20 for r in regional)
    assert all(r["improvement_pct"] == 20 for r in overall)
    with pytest.raises(ValueError, match="weights"):
        series.aggregate(rows + [rows[0]])
