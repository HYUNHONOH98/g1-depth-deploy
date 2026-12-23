#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 || ! $1 =~ ^[0-9]+$ || ! $2 =~ ^[0-9]+$ || $1 == "$2" ]]; then
    echo "Usage: $0 UPPER_D435_SERIAL LOWER_D435_SERIAL" >&2
    exit 2
fi
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
export ROS_LOCALHOST_ONLY=0
profile=${G1_DUAL_DEPTH_PROFILE:-640x480x60}

start_camera() {
    local name=$1 serial=$2
    ros2 launch realsense2_camera rs_launch.py \
        camera_namespace:=g1 camera_name:="$name" serial_no:="_$serial" \
        enable_depth:=true enable_color:=false enable_infra1:=false enable_infra2:=false \
        align_depth.enable:=false depth_module.depth_profile:="$profile" &
    camera_pids+=("$!")
}
camera_pids=()
cleanup() {
    if (("${#camera_pids[@]}")); then
        kill -INT "${camera_pids[@]}" 2>/dev/null || true
        wait "${camera_pids[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
start_camera upper "$1"
start_camera lower "$2"
wait -n "${camera_pids[@]}"
