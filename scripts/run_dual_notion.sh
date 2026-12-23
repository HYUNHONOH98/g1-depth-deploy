#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 027

usage() {
    printf 'Usage: %s MODELS_DIRECTORY ROBOT_INTERFACE torso|pelvis\n' "$0" >&2
    printf '       %s --sync-only | --sync-once\n' "$0" >&2
    exit 2
}
if [[ $# == 1 && ( $1 == --sync-only || $1 == --sync-once ) ]]; then
    action=$1
elif [[ $# == 3 && $2 != lo && ( $3 == torso || $3 == pelvis ) ]]; then
    action=run
    models=$(realpath -e -- "$1")
    [[ -f "$models/dual_manifest.json" ]] || usage
    interface=$2
    imu_frame=$3
else
    usage
fi
[[ -r .notion.env ]] || { echo 'Set up the Notion connection in .notion.env first.' >&2; exit 2; }
export G1_SYNC_UID G1_SYNC_GID G1_NOTION_SPOOL
G1_SYNC_UID=$(id -u)
G1_SYNC_GID=$(id -g)
G1_NOTION_SPOOL=${G1_NOTION_SPOOL:-./rollouts/notion-pending}
mkdir -p -- "$G1_NOTION_SPOOL"
G1_NOTION_SPOOL=$(realpath -- "$G1_NOTION_SPOOL")

compose=(docker compose -p g1-dual-notion -f compose.dual.yaml -f compose.dual-notion.yaml)
if [[ $action == --sync-once ]]; then
    exec "${compose[@]}" run --rm --no-deps --pull never notion-sync /notion-pending --once
fi
"${compose[@]}" up -d --no-deps --no-build --pull never notion-sync
if [[ $action == --sync-only ]]; then
    exit 0
fi
read -r suffix </proc/sys/kernel/random/uuid
export G1_TRACE_RUN_ID
G1_TRACE_RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-${suffix%%-*}"
exec "${compose[@]}" run --rm --no-deps --pull never \
    -v "$models:/opt/dual-models:ro" dual --models /opt/dual-models --real --interface "$interface" --imu-frame "$imu_frame"
