"""Start physics from a training reset pose once the policy sends its first action."""

import json
import os
import time
from pathlib import Path
from uuid import UUID

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from holosoma.config_types.run_sim import RunSimConfig
from holosoma.simulator.base_simulator.hooks import Phase
from holosoma.utils.config_registry import parse_config
from holosoma.utils.sim_utils import DirectSimulation, setup_simulation_environment


def _finite_vector(snapshot, key, size):
    values = np.asarray(snapshot[key], dtype=np.float64)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"{key} must contain {size} finite values")
    return values


def apply_reset(simulator, snapshot):
    names = snapshot["joint_names"]
    if len(names) != len(simulator.dof_names) or set(names) != set(simulator.dof_names):
        raise ValueError("Training reset must name each G1 joint exactly once")
    root = _finite_vector(snapshot, "root_state_xyzw", 13)
    if not np.isclose(np.linalg.norm(root[3:7]), 1.0, atol=1e-4):
        raise ValueError("Training reset quaternion must have unit length")
    q = _finite_vector(snapshot, "joint_pos", len(names))
    dq = _finite_vector(snapshot, "joint_vel", len(names))

    model, data = simulator.root_model, simulator.root_data
    qpos, qvel = simulator._actor_freejoint_addrs("robot")
    data.qpos[qpos : qpos + 3] = root[:3]
    data.qpos[qpos + 3 : qpos + 7] = np.roll(root[3:7], 1)
    data.qvel[qvel : qvel + 3] = root[7:10]
    # MuJoCo stores a free joint's angular velocity in its body frame.
    data.qvel[qvel + 3 : qvel + 6] = Rotation.from_quat(root[3:7]).inv().apply(root[10:])
    for name, position, velocity in zip(names, q, dq, strict=True):
        joint = model.joint(simulator._get_prefixed_name(name))
        data.qpos[joint.qposadr[0]] = position
        data.qvel[joint.dofadr[0]] = velocity
    mujoco.mj_forward(model, data)


def wait_for_policy(sim, ready):
    fps = sim.config.simulator.config.sim.fps
    decimation = sim.config.simulator.config.sim.control_decimation_steps
    period = decimation / fps
    next_view = time.monotonic()
    print("[Training start] Reset pose held at simulation t=0. Press ] in the policy terminal to start.", flush=True)
    while not ready.exists():
        start = time.monotonic()
        # Publish the initial state and camera observations without advancing dynamics.
        sim.simulator.hooks.emit(Phase.FRAME_BEGIN)
        sim.simulator.hooks.emit(Phase.PRE_STEP)
        sim.simulator.hooks.emit(Phase.FRAME_END)
        if not sim.config.training.headless and start >= next_view:
            sim.simulator.render(sync_frame_time=False)
            next_view = start + sim.config.viewer_dt
        time.sleep(max(0, period - (time.monotonic() - start)))
    ready.unlink()
    print(f"[Training start] First policy command received at simulation t={sim.simulator.time():.6f} s.", flush=True)


def main():
    ready = Path("/dev/shm") / f"g1-training-start-{UUID(os.environ['G1_SIM_START_ID'])}"
    config = parse_config(RunSimConfig, description=__doc__)
    if config.simulator.config.virtual_gantry.enabled:
        raise ValueError("The training start requires a disabled virtual gantry")
    raw_reset = os.environ.get("G1_SIM_RESET_JSON")
    snapshot = json.loads(raw_reset) if raw_reset else None
    env, device, simulation_app = setup_simulation_environment(config, device="cpu")
    with DirectSimulation(config, env, device, simulation_app) as sim:
        if snapshot is not None:
            apply_reset(sim.simulator, snapshot)
        wait_for_policy(sim, ready)
        sim.run()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
