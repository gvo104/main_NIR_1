"""Rebuild results from the frozen trees and the five test archives."""

from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import pandas as pd
from archive import (
    CODE,
    DATA,
    HERE,
    IMAGE,
    OUTPUT,
    PUBLISHED,
    TEST,
    WEEK,
    WORK,
    atomic_write_json,
    check_selection,
    existing,
    inventory,
    prepare,
    read,
    read_json,
    require,
    score_weeks,
    sha256_file,
    write_csv,
)
from decision import calculate
from losses import analyze, freeze
from plots import plot


def combine(folder, data):
    extra = read(folder / TEST)
    queue = read(folder / "queue.csv")
    require(len(extra) == 31815 and list(extra) == WEEK, "New archive count")
    require(
        set(map(tuple, extra[CODE].values)) == set(map(tuple, queue[CODE].values)),
        "New archive keys",
    )
    old, _ = existing(data)
    weeks = pd.concat([old, extra], ignore_index=True)
    require(
        len(weeks) == 48545 and not weeks.duplicated(CODE + ["target_end_date"]).any(),
        "Week coverage",
    )
    scores = score_weeks(weeks, data)
    require(len(scores) == 1387, "Program count")
    scores["source"] = "previous"
    keys = pd.MultiIndex.from_frame(queue[CODE])
    scores.loc[pd.MultiIndex.from_frame(scores[CODE]).isin(keys), "source"] = "new"
    write_csv(scores, folder / "programs.csv")
    return weeks, scores


def build(folder, source, trees, data, hashes):
    prepare(folder, trees, data, hashes)
    key = check_selection(folder, hashes)
    require(key == check_selection(source, hashes), "Selection changed")
    for name in (TEST, "evaluation.json"):
        shutil.copyfile(source / name, folder / name)
    require(
        read_json(folder / "evaluation.json")
        == dict(image=IMAGE, selection=key, forecasts=sha256_file(folder / TEST)),
        "Evaluation inputs",
    )
    paths = freeze(trees, folder)
    calculate(trees, folder)
    weeks, scores = combine(folder, data)
    tables = analyze(folder, paths, read(folder / "nodes.csv"), scores, weeks, data)
    plot(folder, *tables)
    sources = {p.name: sha256_file(p) for p in sorted(HERE.glob("*.py"))}
    archives = [
        DATA / "held-out/weeks.csv.gz",
        DATA / "stage6" / TEST,
        DATA / "stage7/independent/test/weeks.csv.gz",
        OUTPUT / TEST,
        folder / TEST,
    ]
    provenance = {
        str(
            (PUBLISHED if p.parent == folder else p.parent).relative_to(DATA) / p.name
        ): sha256_file(p)
        for p in archives
    }
    atomic_write_json(
        folder / "manifest.json",
        dict(sources=sources, archives=provenance, outputs=inventory(folder)),
    )


def publish(trees, data, hashes, verify):
    with TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp)
        build(folder, PUBLISHED if verify else WORK, trees, data, hashes)
        if verify:
            require(
                {p.name for p in folder.iterdir()}
                == {p.name for p in PUBLISHED.iterdir()},
                "Inventory",
            )
            for path in folder.iterdir():
                require(
                    sha256_file(path) == sha256_file(PUBLISHED / path.name), path.name
                )
            print("Verified", len(list(folder.iterdir())), "files")
        else:
            PUBLISHED.mkdir(exist_ok=True)
            for path in sorted(
                folder.iterdir(), key=lambda p: p.name == "manifest.json"
            ):
                path.replace(PUBLISHED / path.name)
            print("Published", PUBLISHED)
