#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export G1_DDS_INTERFACE=lo
compose=(docker compose -p g1-depth-local -f compose.yaml -f compose.sim.yaml --profile sim)
if [[ ${1:-} == --viewer ]]; then
    compose+=(-f compose.viewer.yaml)
    shift
fi
if [[ $# != 0 ]]; then
    echo "Usage: $0 [--viewer]" >&2
    exit 2
fi

trap '"${compose[@]}" down' EXIT
"${compose[@]}" up -d --no-build --pull never simulator
"${compose[@]}" run --rm --no-deps --pull never deploy
