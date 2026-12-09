#!/usr/bin/env bash
set -euo pipefail

headless=${G1_SIM_HEADLESS:-True}
publish_odom=False
if [[ ${G1_SIM_PUBLISH_ODOM:-0} == 1 ]]; then
    publish_odom=True
fi
viewer_args=()
if [[ $headless == True ]]; then
    export MUJOCO_GL=${MUJOCO_GL:-egl}
    export EGL_PLATFORM=${EGL_PLATFORM:-surfaceless}
    viewer_args=(--viewer-dt 3600)
fi

exec python -m holosoma.run_sim \
    simulator:mujoco robot:g1-29dof terrain:terrain-load-step \
    sensor.d435i_front_depth:g1-d435i-front-depth \
    plugin.depth:ros2-image plugin.gantry:gantry_control \
    --training.headless "$headless" \
    --robot.asset.xml-file g1/g1_29dof_halfspherehand.xml \
    --simulator.config.sim.fps 500 \
    --simulator.config.bridge.enabled True \
    --simulator.config.bridge.interface "${G1_DDS_INTERFACE:-lo}" \
    --simulator.config.bridge.publish-odom "$publish_odom" \
    --sensor.d435i_front_depth.width "${G1_DEPTH_WIDTH:-424}" \
    --sensor.d435i_front_depth.height "${G1_DEPTH_HEIGHT:-240}" \
    --sensor.d435i_front_depth.update-decimation '<30Hz' \
    --plugin.depth.routes.head.camera d435i_front_depth \
    --plugin.depth.routes.head.modality depth \
    --plugin.depth.routes.head.format "${G1_DEPTH_ENCODING:-16UC1}" \
    --plugin.depth.routes.head.topic "${G1_DEPTH_TOPIC:-/camera/camera/depth/image_rect_raw}" \
    "${viewer_args[@]}" \
    "$@"
