"""Export a checkpoint produced by the shared dual D435 training recipe."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
from torch import nn

from deploy.dual_contract import INPUT_SHAPE, RIG_SHA256
from deploy.dual_models import (
    ACTION_SIZE, ACTOR_INPUT, DEPTH_LATENT, MODEL_NAMES, PAIR_LATENT, load_bundle, sha256, validate_control,
)


class PairBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.image_compression = nn.Sequential(
            nn.Conv2d(2, 16, 5, stride=2, padding=2), nn.ELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ELU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(64, PAIR_LATENT),
        )
        self.output_activation = nn.ELU()

    def forward(self, images):
        pairs = images.reshape(-1, 2, *INPUT_SHAPE[-2:])
        return self.output_activation(self.image_compression(pairs)).reshape(images.shape[0], DEPTH_LATENT)


def modules_from_state(state):
    backbone = PairBackbone().eval()
    dims = (ACTOR_INPUT, 2048, 1024, 512, 256, 128, ACTION_SIZE)
    layers = []
    for incoming, outgoing in zip(dims[:-2], dims[1:-1]):
        layers.extend((nn.Linear(incoming, outgoing), nn.ELU()))
    actor = nn.Sequential(*layers, nn.Linear(dims[-2], dims[-1])).eval()
    for module, prefix in ((backbone, "depth_backbone."), (actor, "student.")):
        params = {key.removeprefix(prefix): val for key, val in state.items() if key.startswith(prefix)}
        module.load_state_dict(params, strict=True)
        if not all(torch.isfinite(value).all() for value in module.parameters()):
            raise ValueError(f"Nonfinite {prefix} parameters")
    return backbone, actor


def export(checkpoint_path, destination):
    if destination.exists():
        raise FileExistsError(destination)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("dual_d435_rig_sha256") != RIG_SHA256:
        raise ValueError("Checkpoint rig does not match the installed dual D435 configuration")
    control = validate_control(checkpoint["dual_d435_robot_control"])
    backbone, actor = modules_from_state(checkpoint["model_state_dict"])

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        folder = Path(temp) / destination.name
        folder.mkdir()
        backbone_path, actor_path = (folder / name for name in MODEL_NAMES)
        depth = torch.linspace(-.5, .5, int(np.prod(INPUT_SHAPE))).reshape(1, *INPUT_SHAPE)
        obs = torch.linspace(-.3, .3, ACTOR_INPUT).reshape(1, ACTOR_INPUT)
        for module, sample, path, incoming, outgoing in (
            (backbone, depth, backbone_path, "depth", "latent"),
            (actor, obs, actor_path, "obs", "actions"),
        ):
            torch.onnx.export(module, sample, str(path), input_names=[incoming], output_names=[outgoing],
                              opset_version=17, dynamo=False)
        model = onnx.load(actor_path)
        onnx.helper.set_model_props(model, {key: json.dumps(value) for key, value in {
            "joint_names": control["dof_names"], "kp": control["p_gains"], "kd": control["d_gains"],
            "action_scale": control["action_scale"],
        }.items()})
        onnx.save(model, actor_path)
        manifest_path = folder / "dual_manifest.json"
        manifest = {
            "schema_version": 1, "rig_sha256": RIG_SHA256, "control": control,
            "checkpoint_sha256": sha256(checkpoint_path), "iteration": int(checkpoint["iter"]),
            "onnx_sha256": {path.name: sha256(path) for path in (backbone_path, actor_path)},
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        _, _, backbone_ort, actor_ort = load_bundle(folder)
        with torch.inference_mode():
            expected_latent = backbone(depth)
            latent, = backbone_ort.run(["latent"], {"depth": depth.numpy()})
            np.testing.assert_allclose(latent, expected_latent.numpy(), atol=2e-5, rtol=2e-5)
            expected_obs = torch.cat((obs[:, :ACTOR_INPUT - DEPTH_LATENT], expected_latent), dim=1)
            ort_obs = np.concatenate((obs.numpy()[:, :ACTOR_INPUT - DEPTH_LATENT], latent), axis=1)
            action, = actor_ort.run(["actions"], {"obs": ort_obs})
            expected_action = actor(expected_obs).numpy()
            np.testing.assert_allclose(action, expected_action, atol=2e-5, rtol=2e-5)
        manifest["export_max_errors"] = {"latent": float(np.max(np.abs(latent - expected_latent.numpy()))),
                                         "action": float(np.max(np.abs(action - expected_action)))}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        folder.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.destination)
    print(f"Exported {args.destination}")


if __name__ == "__main__":
    main()
