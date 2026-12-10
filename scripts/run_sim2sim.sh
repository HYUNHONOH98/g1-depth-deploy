#!/usr/bin/env bash
set -euo pipefail

export G1_DDS_INTERFACE=lo
compose=(docker compose -p g1-depth-local -f compose.yaml -f compose.sim.yaml --profile sim)
record=false
notion=false
start=gantry
reset_state=
usage() {
    echo "Usage: $0 [--viewer] [--record | --notion] [--start gantry|training] [--reset-state FILE.json]" >&2
    exit 2
}
while (($#)); do
    case "$1" in
        --viewer) compose+=(-f compose.viewer.yaml) ;;
        --record) record=true ;;
        --notion) record=true; notion=true ;;
        --start) [[ $# -ge 2 ]] || usage; start=$2; shift ;;
        --reset-state) [[ $# -ge 2 ]] || usage; reset_state=$2; shift ;;
        *) usage ;;
    esac
    shift
done
[[ $start == gantry || $start == training ]] || usage
export G1_SIM_START=$start
export G1_SIM_START_ID= G1_SIM_RESET_JSON=
if [[ $start == training ]]; then
    read -r G1_SIM_START_ID </proc/sys/kernel/random/uuid
    if [[ -n $reset_state ]]; then
        [[ -f $reset_state ]] || usage
        G1_SIM_RESET_JSON=$(<"$reset_state")
        [[ -n $G1_SIM_RESET_JSON ]] || usage
    fi
elif [[ -n $reset_state ]]; then
    usage
fi

cd "$(dirname "$0")/.."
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
