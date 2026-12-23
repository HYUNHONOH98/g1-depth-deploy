"""Prepare another run from the five-timestamp PHP depth recipe."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


PROJECT = Path(__file__).resolve().parents[1]


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Unexpected baseline, expected exactly one occurrence of {before!r}")
    return source.replace(before, after)


def replace_section(source, first, after, replacement):
    start = source.index(first)
    end = source.index(after, start)
    return source[:start] + replacement + source[end:]


def prepare(source, target):
    if source.parent != target.parent or target.exists():
        raise ValueError("Choose a new directory alongside the unchanged baseline")
    with TemporaryDirectory(dir=target.parent) as temporary:
        root = Path(temporary) / target.name
        root.mkdir()
        shutil.copytree(source / "code", root / "code", ignore=shutil.ignore_patterns("__pycache__", "*.pt"))
        for entry in ("run.sh", "runtime.sh"):
            shutil.copy2(source / entry, root / entry)
        code = root / "code"
        for entry in ("dual_contract.py", "dual_d435.json"):
            shutil.copy2(PROJECT / "deploy" / entry, code / entry)
        (code / "d435_reconstruction.json").unlink()

        history_path = code / "depth_history.py"
        history = replace_once(history_path.read_text(), "import torch.nn.functional as F\n", "")
        history = replace_section(history, "CONTROL_HZ = ", "class PairedDepthBackbone", """from dual_contract import CONTROL_HZ, FRAME_OFFSETS, INPUT_HW, INPUT_SHAPE

PAIR_CHANNELS = 2
PAIR_LATENT_SIZE = 32
DEPTH_LATENT_SIZE = PAIR_LATENT_SIZE * len(FRAME_OFFSETS)


""")
        history_path.write_text(history)

        camera_path = code / "dual_depth.py"
        camera = replace_once(camera_path.read_text(), "import json\n", "")
        camera = replace_once(camera, "import torch.nn.functional as F\n", "")
        camera = replace_section(camera, "from depth_history import", "class DualDepthBackbone", """from depth_history import PAIR_CHANNELS, PairedDepthHistory
from dual_contract import CONTROL_HZ, FRAME_OFFSETS, INPUT_HW, RIG, RIG_SHA256, prepare_metric_pair


INTRINSICS = RIG["intrinsics"]
CAMERAS = [dict(RIG["cameras"][name], name=name) for name in RIG["input_camera_order"]]


""")
        camera = replace_once(camera, '(0., -camera["optical_elevation_deg"], 0.)', "(0., 0., 0.)")
        camera = replace_section(camera, "        self.local_quats = quat_mul_xyzw(", "        env.dual_depth_sensor_audit", """        optical_to_torso = torch.tensor([cam["optical_to_torso_wxyz"] for cam in CAMERAS], device=env.device)
        xyzw = optical_to_torso[:, [1, 2, 3, 0]]
        self.local_quats = xyzw[None].expand(env.num_envs, -1, -1).contiguous()
        right, down, forward = torch.eye(3, device=env.device)
        actual = quat_apply_xyzw(xyzw, forward.expand_as(xyzw[:, :3]))
        image_right = quat_apply_xyzw(xyzw, right.expand_as(actual))
        image_down = quat_apply_xyzw(xyzw, down.expand_as(actual))
        input_right = torch.stack((image_down[0], image_right[1]))
        input_down = torch.stack((-image_right[0], image_down[1]))
        expected_forward = torch.tensor(
            [[math.cos(a), 0., math.sin(a)] for a in
             (math.radians(cam["optical_elevation_deg"]) for cam in CAMERAS)],
            device=env.device,
        )
        torch.testing.assert_close(actual, expected_forward, atol=1e-6, rtol=0)
        torch.testing.assert_close(input_right, right.new_tensor([0., -1., 0.]).expand_as(input_right),
                                   atol=1e-6, rtol=0)
        assert (input_down[:, 2] < 0).all() and (input_down[:, 1].abs() < 1e-6).all()
""")
        camera = replace_once(camera, "            intrinsics=INTRINSICS,", "            rig_sha256=RIG_SHA256, intrinsics=INTRINSICS,")
        start = camera.index("    def normalize(self, ray_range):")
        camera_path.write_text(camera[:start] + """    def normalize(self, ray_range):
        return prepare_metric_pair(ray_range * self.ray_cosine)
""")

        train_path = code / "train.py"
        train = replace_once(train_path.read_text(), "    start_iteration = 0 if resume is None else int(resume[\"iter\"]) + 1",
                             """    if resume is not None:
        from dual_contract import RIG_SHA256
        if resume.get("dual_d435_rig_sha256") != RIG_SHA256:
            raise ValueError("Resume checkpoint was not trained with this D435 rig")
    start_iteration = 0 if resume is None else int(resume["iter"]) + 1""")
        # Accept checkpoints only with the precise sensor contract in the checkpoint.
        train = replace_once(train, "        class Trainer(GoalOtherPPO):\n", """        class Trainer(GoalOtherPPO):
            def _checkpoint_metadata(self, iteration=None):
                from dual_contract import RIG_SHA256
                return {**super()._checkpoint_metadata(iteration=iteration), "dual_d435_rig_sha256": RIG_SHA256,
                        "dual_d435_robot_control": robot_control}

""")
        train = replace_once(train, '            dump(output / "robot_control_audit.json", audit_robot(env, config, original))',
                             '            robot_control = audit_robot(env, config, original)\n'
                             '            dump(output / "robot_control_audit.json", robot_control)')
        train_path.write_text(train)

        run = root / "run.sh"
        launch = replace_once(run.read_text(), "print(len(tiles) * 2)", "print(len(tiles))")
        launch = replace_once(launch, "replicas=2", "replicas=1")
        launch = replace_once(launch, "ral-ours-php-depth-rsi-fk-pairs5-upright87-goal-inputs-74k-8192env",
                              "ral-ours-php-dual-d435-m6-pairs5-74k-4096env")
        run.write_text(launch)
        verify = source / "verify_setup.py"
        if verify.exists():
            # The predecessor's verifier hard-codes the old rig and environment count.
            (root / "README.md").write_text("Dual D435 training recipe. Run `./run.sh train NEW_WANDB_RUN_ID` "
                                           "on the B200 using the surrounding existing experiment payload.\n")
        root.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    prepare(args.source.resolve(), args.target.resolve())


if __name__ == "__main__":
    main()
