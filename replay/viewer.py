import asyncio
import time
from functools import partial

import numpy as np
import plotly.graph_objects as go
import viser
import yourdfpy
from scipy.spatial.transform import Rotation
from viser.extras import ViserUrdf

from replay.dashboard import WINDOW_TICKS, JointDashboard, window_start
from replay.depth_cloud import camera_streams
from replay.telemetry import Measurements, joint_limits
from replay.trace import Trace, robot_asset

COLORS = ("#276cbb", "#008575", "#c66d0a", "#8351ae", "#ac4a4a", "#546979")
POLICY_INPUT = "Policy input"
CAMERA_RGBD = "Camera RGB-D"


def _plot(gui, seconds, values, title):
    # Keep missing values in recorded columns, and omit entirely unavailable curves from the plot.
    items = [(label, column) for label, column in values.items() if np.isfinite(column).any()]
    if not items:
        gui.add_markdown(f"**{title}** · No samples in this rollout.")
        return None, (seconds,)
    figure = go.Figure()
    for index, (label, _) in enumerate(items):
        figure.add_scatter(name=label, mode="lines", connectgaps=False, line=dict(color=COLORS[index % len(COLORS)]))
    figure.update_layout(
        template="plotly_white", title=dict(text=title, x=0.04, font=dict(size=13)),
        margin=dict(l=50, r=16, t=30, b=37), font=dict(size=10),
        xaxis=dict(ticksuffix=" s"), legend=dict(orientation="h", y=-0.26),
        hovermode="x unified",
    )
    data = (seconds, *(column for _, column in items))
    _set_data(figure, *(column[:WINDOW_TICKS] for column in data))
    handle = gui.add_plotly(figure, aspect=0.62, config=dict(displayModeBar=False))
    return handle, data


def _set_data(figure, seconds, *columns):
    x = seconds.tolist()
    for curve, column in zip(figure.data, columns, strict=True):
        curve.x = x
        curve.y = column.tolist()
        curve.mode = "lines+markers" if np.count_nonzero(np.isfinite(column)) == 1 else "lines"


def _update_plot(plot, *columns):
    figure = plot.figure
    _set_data(figure, *columns)
    plot.figure = figure


def _value(value, suffix, digits=2):
    return f"{value:.{digits}f}{suffix}" if np.isfinite(value) else "—"


class _CloudScene:
    def __init__(self, server, camera):
        self.server = server
        self.camera = camera
        self.last = None
        path = camera.name or "optical"
        label = camera.name.title() if camera.name else "Camera"
        self.cloud = server.scene.add_point_cloud(
            f"/capture/{path}", np.zeros((1, 3), np.float32), (76, 175, 202),
            point_size=0.012, point_shape="square", point_shading="flat", visible=False,
        )
        self.rgb_image = server.gui.add_image(np.zeros((2, 2, 3), np.uint8), label=f"{label} RGB",
                                             format="jpeg", visible=False)
        self.policy_image = server.gui.add_image(np.zeros((2, 2), np.uint8), label=f"{label} policy depth",
                                                format="png", visible=False)

    def show(self, frame, mount_at):
        has_image = frame is not None and frame.image is not None
        policy = frame is not None and frame.source == "Policy depth"
        if frame is not None and frame is not self.last:
            position, orientation = mount_at(self.camera, frame.pose_index)
            with self.server.atomic():
                self.cloud.position = position
                self.cloud.wxyz = np.roll(Rotation.from_matrix(orientation).as_quat(), 1)
                self.cloud.points = frame.points
                self.cloud.colors = frame.colors
                self.cloud.point_size = 0.022 if policy else 0.012
                if has_image:
                    handle = self.policy_image if policy else self.rgb_image
                    handle.image = frame.image
        self.last = frame
        self.cloud.visible = frame is not None and bool(len(frame.points))
        self.policy_image.visible = has_image and policy
        self.rgb_image.visible = has_image and not policy
        if frame is None:
            return ""
        label = self.camera.name.title() if self.camera.name else frame.source
        return f"{label} · {len(frame.points):,} points"


def serve(trace: Trace) -> None:
    server = viser.ViserServer(host="127.0.0.1", port=0, label="G1 rollout diagnostics")
    try:
        asyncio.run(_serve(trace, server))
    finally:
        server.stop()


async def _serve(trace, server):
    data = Measurements(trace)
    server.gui.configure_theme(control_layout="fixed", control_width="large", show_share_button=False)
    server.initial_camera.position = (1.25, -4.7, 2.1)
    server.initial_camera.look_at = (1.1, 0.0, 0.8)
    server.scene.add_grid("/floor", width=12.0, height=12.0, cell_size=0.25)
    root = server.scene.add_frame("/g1", show_axes=False)
    model_path = robot_asset("main_mesh_collision_halfspherehand.urdf")
    robot = yourdfpy.URDF.load(model_path, filename_handler=partial(yourdfpy.filename_handler_magic, dir=model_path.parent))
    urdf = ViserUrdf(server, robot, root_node_name="/g1")
    joint_order = [trace.joints.index(name) for name in urdf.get_actuated_joint_names()]
    limits_source, limits = joint_limits(trace, robot)

    play = server.gui.add_checkbox("Play", initial_value=False, disabled=len(trace) == 1)
    seek = server.gui.add_slider("Recorded frame", min=0, max=max(1, len(trace) - 1), step=1, initial_value=0,
                                 disabled=len(trace) == 1)
    show_cloud = server.gui.add_checkbox("Camera point cloud", initial_value=True)
    cameras = camera_streams(trace)
    first = trace.frame(0)
    has_policy = "policy_depth" in first or f"backbone_in_{trace.depth_input}" in first
    has_camera = any(camera.frames for camera in cameras)
    default_depth = (POLICY_INPUT if has_policy and (trace.manifest.get("records_policy_tensors") or not has_camera)
                     else CAMERA_RGBD)
    depth_source = (server.gui.add_dropdown("Depth source", (POLICY_INPUT, CAMERA_RGBD), initial_value=default_depth)
                    if has_policy and has_camera else None)
    telemetry = server.gui.add_markdown("")
    clouds = [_CloudScene(server, camera) for camera in cameras]

    seconds = trace.seconds
    with server.gui.add_folder("Execution timing"):
        plots = [_plot(server.gui, seconds, data.control_delay, "Control delay (ms)"),
                 _plot(server.gui, seconds, data.frequency, "Execution frequency (Hz)")]
    with server.gui.add_folder("Depth and inference delay", expand_by_default=False):
        plots.extend([_plot(server.gui, seconds, data.depth_delay, "Depth path (ms)"),
                      _plot(server.gui, seconds, data.inference_delay, "Inference detail (ms)")])
    dashboard = JointDashboard(trace, data, limits, limits_source, server.get_port(), seek, play)

    def mount_at(camera, index):
        pos, quat, q = trace.pose(trace.frame(index))
        robot.update_cfg(q[joint_order])
        torso = robot.get_transform(camera.parent_link)
        rotation = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
        torso_pos = pos + rotation @ torso[:3, 3]
        return camera.mount_pose(torso_pos, rotation @ torso[:3, :3])

    def display(index, depth_visible, policy):
        frame = trace.frame(index)
        root.position, root.wxyz, q = trace.pose(frame)
        summaries = []
        for cloud in clouds:
            sample = None
            if depth_visible:
                sample = (cloud.camera.sample_policy(index, frame, preview=True) if policy
                          else cloud.camera.sample(index, frame))
            summaries.append(cloud.show(sample, mount_at))
        depth = " · ".join(filter(None, summaries))
        urdf.update_cfg(q[joint_order])
        rate = _value(data.frequency["Control loop"][index], " Hz", 1)
        send = _value(data.control_delay["Tick → SDK"][index], " ms")
        pose = "Odometry position" if frame["odom_valid"] else "Fixed root position"
        telemetry.content = (
            f"**{trace.manifest['source']} · {seconds[index]:.3f} s · {frame['mode']}**  \n"
            f"Tick {frame['tick_index']} · {rate} · {send} to SDK  \n"
            f"{pose}" + (f" · {depth}" if depth else "")
        )

    last = -1
    last_window = 0
    last_cloud = None
    anchor = None
    async with dashboard.listen():
        print(f"[Replay] {len(trace)} recorded frames, {seconds[-1]:.2f} s. Ready on port 8080.", flush=True)
        while True:
            index = int(seek.value)
            policy = (depth_source.value if depth_source is not None else default_depth) == POLICY_INPUT
            if play.value:
                if anchor is None or index != last:
                    if index == len(trace) - 1:
                        index = 0
                    anchor = time.monotonic() - seconds[index]
                due = trace.at_time(time.monotonic() - anchor)
                index = max(index, min(due, index + 1)) if policy else due
                seek.value = index
                if index == len(trace) - 1:
                    play.value = False
            else:
                anchor = None
            depth_state = show_cloud.value, policy
            if (index, depth_state) != (last, last_cloud):
                display(index, *depth_state)
                start = window_start(index, len(trace))
                if start != last_window:
                    window = slice(start, start + WINDOW_TICKS)
                    for plot, series in plots:
                        if plot is not None:
                            _update_plot(plot, *(column[window] for column in series))
                last, last_window, last_cloud = index, start, depth_state
            await asyncio.sleep(1 / 50)
