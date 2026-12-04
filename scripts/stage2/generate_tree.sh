#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

exec "$repo_root/scripts/stage2/generate_pilot.sh" \
    --config config/stage2-main.toml \
    "$@"
