#!/usr/bin/env bash
set -euo pipefail

mode=view
case ${1:-} in
    --export) mode=export; shift ;;
    --notion) mode=publish; shift ;;
    --download) mode=download; shift ;;
esac
usage() {
    printf 'Usage: %s [--export | --notion] ROLLOUT_DIRECTORY\n' "$0" >&2
    printf '       %s --download NOTION_ROLLOUT_PAGE [DOWNLOAD_ROOT]\n' "$0" >&2
    exit 2
}

repo=$(cd "$(dirname "$0")/.." && pwd)
args=(--user "$(id -u):$(id -g)")
if [[ $mode == download ]]; then
    [[ $# == 1 || $# == 2 ]] || usage
    output=${2:-${G1_ROLLOUTS_DIR:-$repo/rollouts}/notion}
    mkdir -p -- "$output"
    output=$(realpath -- "$output")
    args+=(--mount "type=bind,source=$output,target=/download")
    command=(download "$1" /download)
else
    [[ $# == 1 && -f $1/manifest.json ]] || usage
    rollout=$(realpath -- "$1")
    command=("$mode" /trace)
fi

cd "$repo"
if [[ $mode == publish || $mode == download ]]; then
    if [[ -f .notion.env ]]; then
        args+=(--env-file .notion.env)
    fi
    for variable in NOTION_TOKEN G1_NOTION_PAGE_ID; do
        if [[ -v $variable ]]; then
            args+=(--env "$variable")
        fi
    done
fi

case $mode in
    view)
        port=${G1_REPLAY_PORT:-8080}
        printf '[Replay] http://127.0.0.1:%s\n' "$port"
        args+=(-p "127.0.0.1:$port:8080" --mount "type=bind,source=$rollout,target=/trace,readonly")
        ;;
    export)
        args+=(--network none --mount "type=bind,source=$rollout,target=/trace")
        ;;
    publish)
        args+=(--mount "type=bind,source=$rollout,target=/trace")
        ;;
esac

run=(docker run --rm --init --pull never "${args[@]}" --entrypoint python g1-depth-sim:php-d435i -m replay "${command[@]}")
if [[ $mode == download ]]; then
    run_id=$("${run[@]}")
    printf '[Notion] %s\n' "$output/$run_id"
    printf 'bash %q %q\n' "$repo/scripts/replay.sh" "$output/$run_id"
else
    exec "${run[@]}"
fi
