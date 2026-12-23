"""The versioned input, action, and control contract of an exported dual policy."""

import hashlib
import json

import numpy as np
import onnxruntime as ort

from deploy.dual_contract import CONTROL_HZ, FRAME_OFFSETS, INPUT_SHAPE, RIG_SHA256

ACTION_SIZE = 29
PROPRIO_SIZE = 108
PAIR_LATENT = 32
DEPTH_LATENT = len(FRAME_OFFSETS) * PAIR_LATENT
ACTOR_INPUT = PROPRIO_SIZE + DEPTH_LATENT
MODEL_NAMES = ("depth_backbone.onnx", "student.onnx")


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
        return digest.hexdigest()


def validate_control(control):
    names = control["dof_names"]
    if len(names) != ACTION_SIZE or len(set(names)) != ACTION_SIZE or not all(isinstance(x, str) for x in names):
        raise ValueError("Expected 29 unique joint names from the training control audit")
    for key in ("p_gains", "d_gains", "effort_limits", "default_joint_pos", "action_scale"):
        values = np.asarray(control[key], dtype=float)
        if values.shape != (ACTION_SIZE,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid control parameters: {key}")
        if key != "default_joint_pos" and (values <= 0).any():
            raise ValueError(f"Expected positive values: {key}")
    if not np.isclose(control["control_dt"], 1 / CONTROL_HZ) or not 0 < control["action_clip"] < np.inf:
        raise ValueError("Expected the trained 50 Hz control step and a finite positive action clip")
    return control


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def load_bundle(directory):
    manifest = json.loads((directory / "dual_manifest.json").read_text())
    if manifest["schema_version"] != 1 or manifest["rig_sha256"] != RIG_SHA256:
        raise ValueError("ONNX bundle and installed D435 camera rig do not match")
    control = validate_control(manifest["control"])
    paths = tuple(directory / name for name in MODEL_NAMES)
    if any(sha256(path) != manifest["onnx_sha256"][path.name] for path in paths):
        raise ValueError("ONNX files do not match the bundle manifest")
    backbone, actor = map(session, paths)
    for graph, input_name, input_shape, output_name, output_shape in (
        (backbone, "depth", [1, *INPUT_SHAPE], "latent", [1, DEPTH_LATENT]),
        (actor, "obs", [1, ACTOR_INPUT], "actions", [1, ACTION_SIZE]),
    ):
        for metadata, name, shape in ((graph.get_inputs(), input_name, input_shape),
                                      (graph.get_outputs(), output_name, output_shape)):
            if len(metadata) != 1 or (metadata[0].name, metadata[0].shape, metadata[0].type) != (
                    name, shape, "tensor(float)"):
                raise ValueError(f"Unexpected ONNX contract for {name}")
    meta = actor.get_modelmeta().custom_metadata_map
    for name, expected in (("joint_names", control["dof_names"]), ("kp", control["p_gains"]),
                           ("kd", control["d_gains"]), ("action_scale", control["action_scale"])):
        if json.loads(meta[name]) != expected:
            raise ValueError(f"ONNX metadata differs from audited {name}")
    return manifest, paths, backbone, actor


def check_bundle_output(backbone, actor, depth):
    features, = backbone.run(["latent"], {"depth": depth})
    obs = np.concatenate((np.zeros((1, PROPRIO_SIZE), dtype=np.float32), features), axis=1)
    obs[0, 93] = 1.  # Stand, the first entry of the 15D command.
    actions, = actor.run(["actions"], {"obs": obs})
    if not np.isfinite(features).all() or not np.isfinite(actions).all():
        raise ValueError("ONNX smoke inference produced nonfinite output")
    return actions
