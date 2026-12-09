import time
from functools import partial

import numpy as np
import plotly.graph_objects as go
import viser
import yourdfpy
from scipy.spatial.transform import Rotation
from viser.extras import ViserUrdf

from replay.depth_rays import DepthRays
from replay.telemetry import Measurements, joint_limit_hits, joint_limits
from replay.trace import Trace, robot_asset

COLORS = ("#276cbb", "#008575", "#c66d0a", "#8351ae", "#ac4a4a", "#546979")
LIMIT_COLOR = "#bb4545"


def _plot(gui, seconds, values, title, dashed=(), keep_empty=False):
    # Keep missing values in recorded columns, and omit entirely unavailable curves from the plot.
    items = [(label, column) for label, column in values.items() if keep_empty or np.isfinite(column).any()]
    if not items:
        gui.add_markdown(f"**{title}** · No samples in this rollout.")
        return None, (seconds,)
    figure = go.Figure()
    for index, (label, _) in enumerate(items):
        line = dict(color=LIMIT_COLOR, dash="dash") if label in dashed else dict(color=COLORS[index % len(COLORS)])
        figure.add_scatter(name=label, mode="lines", connectgaps=False, line=line)
    figure.update_layout(
        template="plotly_white", title=dict(text=title, x=0.04, font=dict(size=13)),
        margin=dict(l=50, r=16, t=30, b=37), font=dict(size=10),
        xaxis=dict(ticksuffix=" s"), legend=dict(orientation="h", y=-0.26),
        hovermode="x unified",
    )
    data = (seconds, *(column for _, column in items))
    _set_data(figure, *(column[:750] for column in data))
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


class _RayScene:
    def __init__(self, scene, robot, model):
        self.robot = robot
        self.model = model
        path = "/g1/depth_camera"
        self.mount = scene.add_frame(path, show_axes=False)
        self.frustum = scene.add_line_segments(f"{path}/frustum", model.frustum(model.fallback), (52, 78, 103),
                                               thickness=1.2, thickness_units="screen")
        self.rays = scene.add_line_segments(f"{path}/rays", np.zeros((1, 2, 3), np.float32), (95, 169, 173),
                                            thickness=0.7, thickness_units="screen", visible=False)
        self.hits = scene.add_point_cloud(f"{path}/hits", np.zeros((1, 3), np.float32), (7, 111, 118),
                                          point_size=0.022, point_shape="circle", precision="float32", visible=False)

    def show(self, frame, depth, visible):
        self.mount.visible = visible
        if not visible:
            return "Hidden"
        torso = self.robot.get_transform(self.model.parent_link)
        self.mount.position = torso[:3, 3] + torso[:3, :3] @ self.model.offset
        rotation = Rotation.from_matrix(torso[:3, :3] @ self.model.orientation)
        self.mount.wxyz = np.roll(rotation.as_quat(), 1)
        intrinsics, calibration = self.model.calibration(frame)
        self.frustum.points = self.model.frustum(intrinsics)
        points = self.model.hits(depth, intrinsics) if depth is not None else np.empty((0, 3))
        self.rays.visible = self.hits.visible = bool(len(points))
        if len(points):
            self.hits.points = points
            self.rays.points = np.stack((np.zeros_like(points), points), axis=1)
        return f"{len(points)} hits within {self.model.far:g} m · {calibration}"


def serve(trace: Trace) -> None:
    data = Measurements(trace)
    camera_model = DepthRays(trace.manifest.get("camera"))
    server = viser.ViserServer(host="0.0.0.0", port=8080, label="G1 rollout diagnostics")
    server.gui.configure_theme(control_layout="fixed", control_width="large", show_share_button=False)
    server.initial_camera.position = (1.25, -4.7, 2.1)
    server.initial_camera.look_at = (1.1, 0.0, 0.8)
    server.scene.add_grid("/floor", width=12.0, height=12.0, cell_size=0.25)
    root = server.scene.add_frame("/g1", show_axes=False)
    model_path = robot_asset("main_mesh_collision_halfspherehand.urdf")
    robot = yourdfpy.URDF.load(model_path, filename_handler=partial(yourdfpy.filename_handler_magic, dir=model_path.parent))
    urdf = ViserUrdf(server, robot, root_node_name="/g1")
    joint_order = [trace.joints.index(name) for name in urdf.get_actuated_joint_names()]
    rays = _RayScene(server.scene, robot, camera_model)
    limits_source, limits = joint_limits(trace, robot)

    play = server.gui.add_checkbox("Play", initial_value=False, disabled=len(trace) == 1)
    seek = server.gui.add_slider("Recorded frame", min=0, max=max(1, len(trace) - 1), step=1, initial_value=0,
                                 disabled=len(trace) == 1)
    show_rays = server.gui.add_checkbox("Depth rays", initial_value=True)
    telemetry = server.gui.add_markdown("")

    seconds = trace.seconds
    with server.gui.add_folder("Execution timing"):
        plots = [_plot(server.gui, seconds, data.control_delay, "Control delay (ms)"),
                 _plot(server.gui, seconds, data.frequency, "Execution frequency (Hz)")]
    with server.gui.add_folder("Depth and inference delay", expand_by_default=False):
        plots.extend([_plot(server.gui, seconds, data.depth_delay, "Depth path (ms)"),
                      _plot(server.gui, seconds, data.inference_delay, "Inference detail (ms)")])
    with server.gui.add_folder("Joint limits"):
        joint = server.gui.add_dropdown("Joint", tuple(trace.joints), initial_value=trace.joints[0])
        joint_state = server.gui.add_markdown("")
        position_plot = _plot(server.gui, seconds, {"Measured": data.q[:, 0], "SDK target": data.target[:, 0],
                                                   "Lower": np.full(len(trace), limits[0, 0]),
                                                   "Upper": np.full(len(trace), limits[0, 1])},
                              "Joint position (rad)", dashed=("Lower", "Upper"), keep_empty=True)[0]
        velocity_plot = _plot(server.gui, seconds, {"Measured": data.dq[:, 0], "−Limit": np.full(len(trace), -limits[0, 2]),
                                                   "+Limit": np.full(len(trace), limits[0, 2])},
                              "Joint velocity (rad/s)", dashed=("−Limit", "+Limit"), keep_empty=True)[0]

    def display(index, selected, depth_visible):
        frame = trace.frame(index)
        root.position, root.wxyz, q = trace.pose(frame)
        urdf.update_cfg(q[joint_order])
        depth = rays.show(frame, trace.depth_tensor(frame), depth_visible)
        rate = _value(data.frequency["Control loop"][index], " Hz", 1)
        send = _value(data.control_delay["Tick → SDK"][index], " ms")
        pose = "Odometry position" if frame["odom_valid"] else "Fixed root position"
        telemetry.content = (
            f"**{trace.manifest['source']} · {seconds[index]:.3f} s · {frame['mode']}**  \n"
            f"Tick {frame['tick_index']} · {rate} · {send} to SDK  \n"
            f"{pose} · Depth rays: {depth}"
        )
        dof = trace.joints.index(selected)
        lo, hi, speed = limits[dof]
        q, dq = data.q[index, dof], data.dq[index, dof]
        hits = joint_limit_hits(q, dq, limits[dof])
        alerts = [name for name, exceeded in zip(("position", "velocity"), hits, strict=True) if exceeded]
        flag = f"  \n**Limit exceeded: {', '.join(alerts)}**" if alerts else ""
        joint_state.content = (
            f"q {_value(q, ' rad', 3)} · target {_value(data.target[index, dof], ' rad', 3)}  \n"
            f"Position limits [{_value(lo, '', 2)}, {_value(hi, '', 2)}] rad  \n"
            f"dq {_value(dq, ' rad/s', 3)} · limit ±{_value(speed, ' rad/s', 2)}  \n"
            f"_{limits_source}_{flag}"
        )
        return dof

    def display_curves(dof, window, refresh_timing):
        if refresh_timing:
            for plot, series in plots:
                if plot is not None:
                    _update_plot(plot, *(column[window] for column in series))
        x = seconds[window]
        lo, hi, speed = limits[dof]
        if position_plot is not None:
            _update_plot(position_plot, x, data.q[window, dof], data.target[window, dof],
                         np.full_like(x, lo), np.full_like(x, hi))
        if velocity_plot is not None:
            _update_plot(velocity_plot, x, data.dq[window, dof], np.full_like(x, -speed), np.full_like(x, speed))

    last = -1
    selected = None
    last_window = 0
    last_rays = None
    anchor = None
    print(f"[Replay] {len(trace)} recorded frames, {seconds[-1]:.2f} s. Ready on port 8080.", flush=True)
    while True:
        index = int(seek.value)
        if play.value:
            if anchor is None or index != last:
                if index == len(trace) - 1:
                    index = 0
                anchor = time.monotonic() - seconds[index]
            index = trace.at_time(time.monotonic() - anchor)
            seek.value = index
            if index == len(trace) - 1:
                play.value = False
        else:
            anchor = None
        joint_name = joint.value
        depth_visible = show_rays.value
        if (index, joint_name, depth_visible) != (last, selected, last_rays):
            dof = display(index, joint_name, depth_visible)
            start = min(max(0, (index // 250 - 1) * 250), max(0, len(trace) - 750))
            if start != last_window or joint_name != selected:
                display_curves(dof, slice(start, start + 750), refresh_timing=start != last_window)
            last, selected, last_window, last_rays = index, joint_name, start, depth_visible
        time.sleep(1 / 50)
