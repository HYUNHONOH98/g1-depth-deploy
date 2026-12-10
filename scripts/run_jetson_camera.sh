#!/usr/bin/env bash
set -euo pipefail

export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
export ROS_LOCALHOST_ONLY=0
width=${G1_DEPTH_WIDTH:-424}
height=${G1_DEPTH_HEIGHT:-240}
rgbd=false
if [[ ${G1_TRACE_RGBD:-0} == 1 ]]; then
    rgbd=true
fi

exec ros2 launch realsense2_camera rs_launch.py \
    camera_namespace:=camera camera_name:=camera \
    enable_depth:=true enable_color:="$rgbd" align_depth.enable:="$rgbd" enable_sync:="$rgbd" \
    rgb_camera.color_profile:="${G1_RGB_PROFILE:-640x480x30}" \
    depth_module.depth_profile:="${width}x${height}x30" \
    "$@"
