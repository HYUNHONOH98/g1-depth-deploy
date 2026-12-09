#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export G1_DDS_INTERFACE=lo
compose=(docker compose -p g1-depth-local -f compose.yaml -f compose.sim.yaml --profile sim)
record=false
notion=false
for option in "$@"; do
    case "$option" in
        --viewer) compose+=(-f compose.viewer.yaml) ;;
        --record) record=true ;;
        --notion) record=true; notion=true ;;
        *) echo "Usage: $0 [--viewer] [--record | --notion]" >&2; exit 2 ;;
    esac
done
if $record; then
    source scripts/recording.sh
    enable_recording sim
fi

trap '"${compose[@]}" down' EXIT
"${compose[@]}" up -d --no-build --pull never simulator
if $notion; then
    run_with_notion local-sim
else
    "${compose[@]}" run --rm --no-deps --pull never deploy
fi
