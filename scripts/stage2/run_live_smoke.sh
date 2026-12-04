#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo_root"

env_file=../.env
settings_file=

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
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "$settings_file" ]]; then
    echo "--config is required." >&2
    exit 2
fi
if [[ ! -x .venvs/aide/bin/python ]]; then
    echo "AIDE virtual environment is missing; run scripts/stage0/bootstrap.sh first." >&2
    exit 1
fi
if [[ ! -f "$env_file" ]]; then
    echo "Environment file is missing: $env_file" >&2
    exit 1
fi
if [[ ! -f "$settings_file" ]]; then
    echo "Settings file is missing: $settings_file" >&2
    exit 1
fi

RUN_LIVE_LLM=1 \
NIR_ENV_FILE="$env_file" \
NIR_SETTINGS_FILE="$settings_file" \
PYTHONDONTWRITEBYTECODE=1 \
    .venvs/aide/bin/python -m pytest \
    tests/stage2/test_stage2_live.py -m live_llm -o addopts=
