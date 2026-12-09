#!/usr/bin/env bash
set -euo pipefail

export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
export ROS_LOCALHOST_ONLY=0
width=${G1_DEPTH_WIDTH:-424}
height=${G1_DEPTH_HEIGHT:-240}

exec ros2 launch realsense2_camera rs_launch.py \
    camera_namespace:=camera camera_name:=camera \
    enable_depth:=true enable_color:=false align_depth.enable:=false \
    depth_module.depth_profile:="${width}x${height}x30" \
    "$@"
