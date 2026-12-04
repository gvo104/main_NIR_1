#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo_root"

env_file=../.env
settings_file=config/stage2.toml
tree_id=
retry_args=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-file)
            env_file=$2
            shift 2
            ;;
        --config)
            settings_file=$2
            shift 2
            ;;
        --tree-id)
            tree_id=$2
            shift 2
            ;;
        --retry-planner)
            retry_args=(--retry-planner "$2")
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "$tree_id" ]]; then
    echo "--tree-id is required." >&2
    exit 2
fi
if [[ ! -x .venvs/aide/bin/python ]]; then
    echo "AIDE virtual environment is missing; run scripts/stage0/bootstrap.sh first." >&2
    exit 1
fi
if [[ ! -f data/stage1/us_hospital_admissions_vintages.csv ]]; then
    echo "Stage 1 data is missing; run scripts/stage1/prepare.sh first." >&2
    exit 1
fi
if [[ ! -f "$settings_file" ]]; then
    echo "Settings file is missing: $settings_file" >&2
    exit 1
fi

executor_image=$(.venvs/aide/bin/python -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["runtime"]["executor_image"])' "$settings_file")
if ! docker image inspect "$executor_image" >/dev/null 2>&1; then
    echo "Executor image is missing; run scripts/stage0/run_offline.sh first." >&2
    exit 1
fi

.venvs/aide/bin/python -m nir_stage2.cli generate \
    --env-file "$env_file" \
    --config "$settings_file" \
    --tree-id "$tree_id" "${retry_args[@]}"
