"""Small, dependency-free result writers."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pressure(value):
    return "—" if value is None else f"{value:.2%}"


def write_report(path: Path, experiment_id: str, summary: list[dict]) -> None:
    lines = [
        f"# Сравнение политик: {experiment_id}",
        "",
        "Для BG-MCTS каждый бюджет имеет собственные траектории; для остальных политик срезы получены из префиксов. Root входит в best-so-far и не расходует бюджет.",
        "",
        "| Политика | Бюджет | Средний MAE | Oracle gap | P(лучше baseline) | P(оптимум) | Давление глубины | Давление ширины |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        if row["scope"] != "overall":
            continue
        lines.append(
            f"| {row['policy']} | {row['budget']} | {row['best_mae_mean']:.4f} | "
            f"{row['oracle_gap_mean']:.4f} | {row['beats_baseline_mean']:.2%} | "
            f"{row['found_optimum_mean']:.2%} | {pressure(row['depth_pressure_mean'])} | "
            f"{pressure(row['width_pressure_mean'])} |"
        )
    lines.extend(
        [
            "",
            "## Расход раскрытой траектории",
            "",
            "Планирование начисляется один раз при первом расширении родителя, генерация — при раскрытии кандидата. Reasoning входит в выходные токены. При неполном usage суммы известных значений являются нижней оценкой; CSV содержит полноту учёта. Денежная стоимость без подтверждённых данных провайдера не вычисляется.",
            "",
            "| Политика | Бюджет | Запросы планирования | Запросы генерации | Известные входные токены | Известные выходные токены |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary:
        if row["scope"] == "overall":
            lines.append(
                f"| {row['policy']} | {row['budget']} | {row['planning_requests_mean']:.2f} | {row['generation_requests_mean']:.2f} | {row['total_known_input_tokens_mean']:.2f} | {row['total_known_output_tokens_mean']:.2f} |"
            )
    lines.extend(
        [
            "",
            "## Интерпретация",
            "",
            "Greedy, FUTS и BG-MCTS детерминированы. Для стохастических политик частоты оцениваются по seeds; повторы одного дерева не являются независимыми деревьями исследования.",
            "",
            "Давление ограничения — средняя вероятность выбрать недоступный узел при снятии маски доступности на наблюдаемом состоянии. Глубина относится к листьям, ширина — к внутренним узлам с исчерпанными продолжениями. Эти показатели не доказывают, каким был бы результат с дополнительными LLM-продолжениями.",
            "",
            "Средние сначала рассчитаны внутри каждого дерева, затем объединены с равным весом деревьев. При одном дереве выводы условны для этой реализации генерации; ранжирование политик не считается универсальным.",
            "",
            "Решение о сохранении глубины 5 или новой серии принимается отдельно. Тестовый период не оценивался.",
            "",
            "Полные best-so-far кривые, посещения и первые шаги влияния ограничений находятся в trajectories.jsonl и runs.csv.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
