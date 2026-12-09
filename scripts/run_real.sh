#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# != 1 || $1 == lo ]]; then
    echo "Usage: $0 ROBOT_FACING_INTERFACE" >&2
    exit 2
fi
export G1_DDS_INTERFACE=$1
exec docker compose -p g1-depth-real -f compose.yaml run --rm --no-deps --pull never deploy
