"""Export the verified pilot inputs needed by the series analysis."""

import csv
import gzip
import io
import json

from nir_stage2.tree import sha256_file
from nir_search.reporting import write_json
from series import PILOT_DATA, ROOT, SEARCH, inputs, verify_run


def project_csv(source, destination, columns, *, tree_only=False):
    with source.open(newline="") as file:
        reader = csv.DictReader(file)
        writer = csv.DictWriter(destination, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in reader:
            if not tree_only or row["scope"] == "tree":
                writer.writerow(row)


def project_paths(source, destination):
    with source.open() as file:
        for line in file:
            run = json.loads(line)
            events = [
                {key: event[key] for key in ("step", "parent_id", "best_mae")}
                | {"revealed_node": {"node_id": event["revealed_node"]["node_id"]}}
                for event in run["events"]
            ]
            compact = {
                key: run[key]
                for key in ("tree_id", "policy", "seed", "planned_budget")
                if key in run
            }
            destination.write(
                json.dumps({**compact, "events": events}, separators=(",", ":")) + "\n"
            )


def pack(name, config, orders):
    manifest = verify_run(name, config, orders, original=True)
    target = PILOT_DATA / name
    target.mkdir(parents=True, exist_ok=True)
    manifest["compact_outputs"] = {}
    settings = manifest["settings"]["config"] if orders else manifest["config"]
    settings["trees"] = [str(path.relative_to(ROOT)) for path in config.trees]
    run_columns = (
        "tree_id order_id mode order_seed policy seed budget actual_budget"
        if orders
        else "tree_id policy seed budget actual_budget best_node_id best_mae error_attempts error_rate best_depth "
        "planning_requests generation_requests total_requests total_known_input_tokens total_known_output_tokens "
        "total_input_tokens_coverage total_output_tokens_coverage total_cost_rub"
    )
    for filename in (
        "runs.csv",
        "order_summary.csv" if orders else "trajectories.jsonl",
    ):
        source = SEARCH / name / filename
        path = target / (filename + ".gz")
        with (
            path.open("wb") as file,
            gzip.GzipFile(fileobj=file, mode="wb", mtime=0, filename="") as compressed,
            io.TextIOWrapper(compressed, encoding="utf-8", newline="") as out,
        ):
            if filename == "runs.csv":
                project_csv(source, out, run_columns.split())
            elif orders:
                project_csv(
                    source,
                    out,
                    "scope tree_id policy budget order_id run_count best_mae_mean".split(),
                    tree_only=True,
                )
            else:
                project_paths(source, out)
        manifest["compact_outputs"][path.name] = sha256_file(path)
    write_json(target / "manifest.json", manifest)


if __name__ == "__main__":
    for name, config, orders in inputs():
        if name.startswith("adaptive-"):
            pack(name, config, orders)
