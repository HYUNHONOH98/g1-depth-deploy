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
color_route=()
if [[ ${G1_TRACE_RGBD:-0} == 1 ]]; then
    color_route=(
        plugin.rgb:ros2-image
        --plugin.rgb.node-name g1_rgb_egress
        --plugin.rgb.publish-camera-info False
        --plugin.rgb.routes.head.camera d435i_front_depth
        --plugin.rgb.routes.head.modality rgb
        --plugin.rgb.routes.head.format rgb8
        --plugin.rgb.routes.head.topic "${G1_RGB_TOPIC:-/camera/camera/color/image_raw}"
        --sensor.d435i_front_depth.data-types "['depth','rgb']"
    )
fi
case ${G1_SIM_START:-gantry} in
    gantry)
        runner=(-m holosoma.run_sim)
        gantry=(plugin.gantry:gantry_control)
        ;;
    training)
        runner=(/app/sim/training_start.py)
        gantry=(--simulator.config.virtual-gantry.enabled False)
        ;;
    *)
        echo 'G1_SIM_START must be gantry or training' >&2
        exit 2
        ;;
esac

exec python "${runner[@]}" \
    simulator:mujoco robot:g1-29dof terrain:terrain-load-step \
    sensor.d435i_front_depth:g1-d435i-front-depth \
    plugin.depth:ros2-image \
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
    "${gantry[@]}" \
    "${color_route[@]}" \
    "${viewer_args[@]}" \
    "$@"
