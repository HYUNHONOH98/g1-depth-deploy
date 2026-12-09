#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -lt 1 || $# -gt 2 || $1 == lo || ( $# == 2 && $2 != --record && $2 != --notion ) ]]; then
    echo "Usage: $0 ROBOT_FACING_INTERFACE [--record | --notion]" >&2
    exit 2
fi
export G1_DDS_INTERFACE=$1
compose=(docker compose -p g1-depth-real -f compose.yaml)
if [[ $# == 2 ]]; then
    source scripts/recording.sh
    enable_recording "${G1_TRACE_SOURCE:-real}"
    if [[ $2 == --notion ]]; then
        run_with_notion
        exit
    fi
fi
exec "${compose[@]}" run --rm --no-deps --pull never deploy
