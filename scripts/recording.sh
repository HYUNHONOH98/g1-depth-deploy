#!/usr/bin/env bash

enable_recording() {
    export G1_TRACE_SOURCE=$1
    if [[ $G1_TRACE_SOURCE != real && $G1_TRACE_SOURCE != sim ]]; then
        echo 'G1_TRACE_SOURCE must be real or sim' >&2
        return 2
    fi
    local suffix
    read -r suffix </proc/sys/kernel/random/uuid
    export G1_TRACE_RUN_ID
    G1_TRACE_RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-${suffix%%-*}"
    local root=${G1_ROLLOUTS_DIR:-./rollouts}
    mkdir -p -- "$root"
    run_path="$(realpath -- "$root")/$G1_TRACE_RUN_ID"
    compose+=(-f compose.record.yaml)
    printf '[Rollout] Host output %s\n' "$run_path"
}

run_with_notion() {
    local status=0
    trap ':' INT
    "${compose[@]}" run --rm --no-deps --pull never deploy || status=$?
    trap - INT
    if [[ ${1:-} == local-sim ]]; then
        "${compose[@]}" down
        trap - EXIT
    fi
    if [[ $status == 0 || $status == 130 ]]; then
        bash scripts/replay.sh --notion "$run_path"
    else
        return "$status"
    fi
}
