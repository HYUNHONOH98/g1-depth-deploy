import os
import subprocess
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from replay.depth_rays import DepthRays
from replay.telemetry import Measurements, joint_limit_hits, joint_limits
from replay.trace import Trace, robot_asset


VIDEO_RENDER_VERSION = "2"


def build_artifacts(trace: Trace, diagnostics=None) -> tuple[Path, Path]:
    if trace.manifest["status"] != "complete" or trace.manifest["written_ticks"] != len(trace):
        raise ValueError("Export requires a finalized rollout with all written chunks")
    archive = trace.path / "rollout.zip"
    video = trace.path / "replay.mp4"
    version = trace.path / ".replay-renderer"
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        with ZipFile(partial, "w", compression=ZIP_STORED) as bundle:
            for file in [trace.path / "manifest.json", *trace.chunks]:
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
    rays = DepthRays(trace.manifest.get("camera"))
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
                    hit_count, calibration = _draw_rays(
                        mujoco, renderer.scene, data.body(rays.parent_link), rays, frame, trace.depth_tensor(frame)
                    )
                    image = Image.new("RGB", (width, height), panel)
                    image.paste(Image.fromarray(renderer.render()), (0, 0))
                    draw = ImageDraw.Draw(image)
                    label = "MuJoCo" if trace.manifest["source"] == "sim" else "Real"
                    draw.text((18, 18), f"Depth rays  |  {hit_count} hits below {rays.far:g} m  |  {calibration}",
                              fill="white", font=small_font, stroke_width=2, stroke_fill=panel)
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


def _draw_rays(mujoco, scene, torso, camera, frame, depth):
    intrinsics, calibration = camera.calibration(frame)
    segments = camera.frustum(intrinsics)
    border_count = len(segments)
    hits = camera.hits(depth, intrinsics) if depth is not None else np.empty((0, 3))
    segments = np.concatenate((segments, np.stack((np.zeros_like(hits), hits), axis=1)))
    torso_rotation = torso.xmat.reshape(3, 3)
    origin = torso.xpos + torso_rotation @ camera.offset
    world = segments @ (torso_rotation @ camera.orientation).T + origin
    for i, (start, end) in enumerate(world):
        if scene.ngeom == scene.maxgeom:
            break
        geom = scene.geoms[scene.ngeom]
        color = (0.23, 0.42, 0.55, 0.85) if i < border_count else (0.3, 0.78, 0.78, 0.65)
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                           np.asarray(color, dtype=np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 1.0, start, end)
        scene.ngeom += 1
    for point in world[border_count:, 1]:
        if scene.ngeom == scene.maxgeom:
            break
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.full(3, 0.011), point, np.eye(3).ravel(), np.array([0.16, 0.77, 0.78, 1.], np.float32))
        scene.ngeom += 1
    return len(hits), calibration
