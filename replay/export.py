import os
import subprocess
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from replay.depth_cloud import camera_streams
from replay.telemetry import Measurements, joint_limit_hits, joint_limits
from replay.trace import Trace, robot_asset


VIDEO_RENDER_VERSION = "4"


def build_artifacts(trace: Trace, diagnostics=None) -> tuple[Path, Path]:
    if trace.manifest["status"] != "complete" or trace.manifest["written_ticks"] != len(trace):
        raise ValueError("Export requires a finalized rollout with all written chunks")
    archive = trace.path / "rollout.zip"
    video = trace.path / "replay.mp4"
    version = trace.path / ".replay-renderer"
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        with ZipFile(partial, "w", compression=ZIP_STORED) as bundle:
            for file in [trace.path / "manifest.json", *trace.chunks, *trace.camera_frames]:
                bundle.write(file, file.name)
        partial.replace(archive)
    if not video.is_file() or not version.is_file() or version.read_text().strip() != VIDEO_RENDER_VERSION:
        _render_video(trace, video, diagnostics if diagnostics is not None else Measurements(trace))
        version.write_text(VIDEO_RENDER_VERSION + "\n")
    return archive, video


def _render_video(trace: Trace, output: Path, diagnostics: Measurements) -> None:
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    import mujoco
    from imageio_ffmpeg import get_ffmpeg_exe
    from PIL import Image, ImageDraw, ImageFont

    spec = mujoco.MjSpec.from_file(str(robot_asset("g1_29dof_halfspherehand.xml")))
    spec.worldbody.add_light(pos=(0, -2, 4), dir=(0, 0.4, -1), type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.3),
                            rgba=(0.24, 0.27, 0.31, 1))
    model = spec.compile()
    data = mujoco.MjData(model)
    camera_data = mujoco.MjData(model)
    cameras = camera_streams(trace)
    _, limits = joint_limits(trace)
    root = int(model.joint("floating_base_joint").qposadr[0])
    addresses = [int(model.joint(name).qposadr[0]) for name in trace.joints]
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 76, -18, 4.5
    width, height, robot_width, fps = 1280, 640, 820, 25
    model.vis.global_.offwidth = robot_width
    model.vis.global_.offheight = height
    panel = "#101c2b"
    text_font = ImageFont.load_default(size=16)
    small_font = ImageFont.load_default(size=14)
    sections = (
        ("Execution frequency", diagnostics.frequency, "Hz"),
        ("Control delay", diagnostics.control_delay, "ms"),
        ("Depth path", diagnostics.depth_delay, "ms"),
        ("Inference detail", diagnostics.inference_delay, "ms"),
    )
    partial = output.with_suffix(".mp4.part")
    command = [
        get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(partial),
    ]
    print(f"[Replay] Rendering {trace.seconds[-1]:.2f} s to {output.name}", flush=True)
    with mujoco.Renderer(model, height=height, width=robot_width) as renderer:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            last = [None] * len(cameras)
            world = [None] * len(cameras)
            try:
                for n in range(int(np.ceil(trace.seconds[-1] * fps)) + 1):
                    index = trace.at_time(n / fps)
                    frame = trace.frame(index)
                    position, quat, q = trace.pose(frame)
                    data.qpos[root : root + 3] = position
                    data.qpos[root + 3 : root + 7] = quat
                    data.qpos[addresses] = q
                    mujoco.mj_forward(model, data)
                    camera.lookat[:] = (position[0] + 0.9, position[1], max(position[2] - 0.1, 0.5))
                    renderer.update_scene(data, camera=camera)
                    scene_rgb = renderer.render()
                    captures = [camera.sample(index, frame) for camera in cameras]
                    points, colors = [], []
                    for i, (stream, captured) in enumerate(zip(cameras, captures, strict=True)):
                        if captured is None or not len(captured.points):
                            continue
                        if captured is not last[i]:
                            camera_frame = trace.frame(captured.pose_index)
                            camera_pos, camera_quat, camera_q = trace.pose(camera_frame)
                            camera_data.qpos[root : root + 3] = camera_pos
                            camera_data.qpos[root + 3 : root + 7] = camera_quat
                            camera_data.qpos[addresses] = camera_q
                            mujoco.mj_forward(model, camera_data)
                            link = camera_data.body(stream.parent_link)
                            origin, rotation = stream.mount_pose(link.xpos, link.xmat.reshape(3, 3))
                            world[i] = captured.points @ rotation.T + origin
                        points.append(world[i])
                        colors.append(captured.colors)
                    if points:
                        renderer.enable_depth_rendering()
                        scene_depth = renderer.render()
                        renderer.disable_depth_rendering()
                        view = mujoco.mjv_averageCamera(*renderer.scene.camera)
                        _overlay(scene_rgb, scene_depth, view, np.concatenate(points), np.concatenate(colors))
                    last = captures
                    image = Image.new("RGB", (width, height), panel)
                    image.paste(Image.fromarray(scene_rgb), (0, 0))
                    draw = ImageDraw.Draw(image)
                    label = "MuJoCo" if trace.manifest["source"] == "sim" else "Real"
                    labels = [f"{cam.name.title() if cam.name else sample.source} · {len(sample.points):,} points"
                              for cam, sample in zip(cameras, captures, strict=True) if sample is not None]
                    if labels:
                        draw.text((18, 18), "  |  ".join(labels),
                                  fill="white", font=small_font, stroke_width=2, stroke_fill=panel)
                    _camera_previews(image, draw, cameras, captures, robot_width, small_font, panel)
                    left, right = robot_width + 20, width - 20
                    draw.text((left, 18), f"{label}  |  {trace.seconds[index]:.2f} s  |  {frame['mode']}",
                              fill="white", font=text_font)
                    pose = "Odom position" if frame["odom_valid"] else "Fixed root"
                    draw.text((left, 43), f"Tick {frame['tick_index']}  |  {pose}", fill="#a5b7c8", font=small_font)
                    y = 79
                    for heading, metrics, unit in sections:
                        draw.text((left, y), heading, fill="white", font=text_font)
                        y += 22
                        for caption, values in metrics.items():
                            current = values[index]
                            value = f"{current:.2f} {unit}" if np.isfinite(current) else "-"
                            draw.text((left, y), caption.replace("→", "to"), fill="#a5b7c8", font=small_font)
                            draw.text((right, y), value, fill="white", font=small_font, anchor="rt")
                            y += 18
                        y += 12
                    q, dq = diagnostics.q[index], diagnostics.dq[index]
                    pos_hits, vel_hits = joint_limit_hits(q, dq, limits)
                    draw.text((left, y), "Joints outside URDF limits", fill="white", font=text_font)
                    draw.text((left, y + 23), f"Position {pos_hits.sum()}   Velocity {vel_hits.sum()}",
                              fill="#a5b7c8", font=small_font)
                    encoder.stdin.write(image.tobytes())
            finally:
                encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("ffmpeg could not encode the replay")
    partial.replace(output)


def _camera_previews(image, draw, cameras, captures, viewport_width, font, panel):
    from PIL import Image

    visible = [(camera, sample.image) for camera, sample in zip(cameras, captures, strict=True)
               if sample is not None and sample.image is not None]
    if not visible:
        return
    width = min(220, max(1, (viewport_width - 36 - 12 * (len(visible) - 1)) // len(visible)))
    x = 18
    for camera, rgb in visible:
        preview = Image.fromarray(rgb)
        preview.thumbnail((width, 135))
        y = image.height - preview.height - 18
        image.paste(preview, (x, y))
        if camera.name:
            draw.text((x, y - 19), f"{camera.name.title()} RGB", fill="white", font=font,
                      stroke_width=2, stroke_fill=panel)
        x += preview.width + 12


def _overlay(rgb, scene_depth, view, points, colors):
    """Render colored camera samples into the virtual view with a depth test."""
    height, width = scene_depth.shape
    relative = points - view.pos
    z = relative @ view.forward
    visible = (z > view.frustum_near) & (z < view.frustum_far)
    relative, z, colors = relative[visible], z[visible], colors[visible]
    right = np.cross(view.forward, view.up)
    scale = height / (view.frustum_top - view.frustum_bottom)
    x = width / 2 + ((relative @ right) * view.frustum_near / z - view.frustum_center) * scale
    y = (view.frustum_top - (relative @ view.up) * view.frustum_near / z) * scale
    col = np.floor(x).astype(np.intp)
    row = np.floor(y).astype(np.intp)

    # Small point sprites cover gaps between projected pixels in the oblique view.
    offsets = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]])
    cols = (col[:, None] + offsets[:, 0]).ravel()
    rows = (row[:, None] + offsets[:, 1]).ravel()
    samples = np.repeat(np.arange(len(z)), len(offsets))
    inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    cols, rows, samples = cols[inside], rows[inside], samples[inside]
    visible = z[samples] <= scene_depth[rows, cols] + 0.025
    cols, rows, samples = cols[visible], rows[visible], samples[visible]
    pixels = rows * width + cols
    order = np.lexsort((z[samples], pixels))
    _, first = np.unique(pixels[order], return_index=True)
    closest = order[first]
    rgb[rows[closest], cols[closest]] = colors[samples[closest]]
