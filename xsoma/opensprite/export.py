"""Package the XSoma actor for MacMimic's offline OpenSprite controller."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from .assets import CMD_LIMIT, CMD_SCALE, DT, FRAME, FRAME_SCALE, HISTORY, J, Q0, ROOT, robot
from open_sprite_runtime.contracts import PolicyContract


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def graph(layers):
    nodes, constants = [], []

    def const(name, value):
        constants.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def op(kind, name, *inputs, **attrs):
        nodes.append(helper.make_node(kind, inputs, [name], **attrs))
        return name

    # Column order is term-major in the runtime. Transpose to frame-major
    # before extracting the latest sample and the ten-frame rolling mean.
    offsets, start = [], 0
    for width in (J, J, J, 3, 3):
        offsets.append(start + np.arange(HISTORY * width).reshape(HISTORY, width))
        start += HISTORY * width
    idx = np.concatenate(offsets, 1)
    hist = op("Gather", "history", "obs", const("frames", idx), axis=1)
    current = op("Gather", "latest", "obs", const("last", idx[-1]), axis=1)
    mean = op("ReduceMean", "mean", hist, axes=[1], keepdims=0)
    cmd = op("Gather", "command", "obs", const("cmd_idx", np.arange(start, start+3)), axis=1)
    x = op("Concat", "features", current, mean, cmd, axis=1)
    x = op("Mul", "normalized", x, const("scale", np.r_[FRAME_SCALE, FRAME_SCALE, CMD_SCALE]))
    for i, layer in enumerate(layers):
        output = "action" if i == len(layers)-1 else f"linear{i}"
        x = op("Gemm", output, x, const(f"w{i}", layer["w"]), const(f"b{i}", layer["b"]))
        if "rms_g" in layer:
            sq = op("Mul", "squared", x, x)
            ms = op("ReduceMean", "ms", sq, axes=[1], keepdims=1)
            rms = op("Sqrt", "rms", op("Add", "stable", ms, const("eps", np.float32(1e-6))))
            x = op("Mul", "norm", op("Div", "scaled", x, rms), const("gain", layer["rms_g"]))
        if i < len(layers)-1:
            x = op("Elu", f"activation{i}", x)
    inp = helper.make_tensor_value_info("obs", TensorProto.FLOAT, [None, HISTORY * FRAME + 3])
    out = helper.make_tensor_value_info("action", TensorProto.FLOAT, [None, J])
    model = helper.make_model(helper.make_graph(nodes, "XSoma_OpenSprite", [inp], [out], constants),
                              opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def parity(layers, binary):
    rng = np.random.default_rng(43)
    h, cmd = rng.normal(size=(32, HISTORY, FRAME)).astype("f"), rng.normal(size=(32, 3)).astype("f")
    x = np.column_stack([h[:, -1]*FRAME_SCALE, h.mean(1)*FRAME_SCALE, cmd*CMD_SCALE])
    for i, layer in enumerate(layers):
        x = x @ layer["w"] + layer["b"]
        if "rms_g" in layer:
            x = x * layer["rms_g"] / np.sqrt(np.mean(x*x, -1, keepdims=True)+1e-6)
        if i < len(layers)-1:
            x = np.where(x > 0, x, np.expm1(x))
    blocks = np.split(h, [31, 62, 93, 96], axis=2)
    rows = np.column_stack([b.reshape(len(h), -1) for b in blocks] + [cmd])
    y = ort.InferenceSession(binary, providers=["CPUExecutionProvider"]).run(None, {"obs": rows})[0]
    np.testing.assert_allclose(x, y, atol=2e-5, rtol=2e-5)
    return float(np.max(np.abs(x-y)))


def export(checkpoint, destination):
    meta = json.loads(checkpoint.with_suffix(".json").read_text())
    template = ROOT / "policies/opensprite-velocity-100k/contract.json"
    contract = json.loads(template.read_text())
    for name, expected in (("asset_revision", robot.source.ASSET_REVISION),
                           ("control_profile_sha256", robot.source.CONTROL_PROFILE_SHA256)):
        if meta.get(name) != expected or contract[name] != expected:
            raise ValueError(f"OpenSprite {name} mismatch")
    if tuple(contract["joint_names"]) != robot.JOINT_NAMES:
        raise ValueError("MacMimic joint order changed")
    if (meta.get("robot") != "opensprite" or contract["policy_dt"] != DT
            or contract["decimation"] != robot.DECIMATION or contract["actor_observation_dim"] != HISTORY * FRAME + 3
            or contract["history_order"] != "term_major_oldest_to_newest"):
        raise ValueError("Expected OpenSprite v5 checkpoint and ten-frame policy contract")
    for name, expected in (("default_joint_pos", Q0), ("action_offset", Q0), ("action_scale", robot.action_scales())):
        np.testing.assert_allclose(contract[name], expected, atol=1e-7)
    with np.load(checkpoint, allow_pickle=False) as z:
        layers = [{k.split("/")[-1]: z[k] for k in z.files if k.startswith(f"avg/{i}/")} for i in range(4)]
    binary = graph(layers)
    error = parity(layers, binary)
    contract.pop("reference_sha256", None)
    contract.update(iteration=meta["it"], training_run=checkpoint.parent.parent.name,
                    checkpoint_sha256=sha(checkpoint), policy_onnx_sha256=hashlib.sha256(binary).hexdigest(),
                    parity_max_abs_error=error, hardware_qualified=False, algorithm="XSoma",
                    normalization_details="Latest and rolling mean of 10 frames, fixed feature scales and RMSNorm",
                    training_command_bounds=[[-x for x in CMD_LIMIT], list(CMD_LIMIT)])
    file = destination / "contract.json"
    PolicyContract(file, contract).validate_for_replay("supermimic_v5_10f")
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "policy.onnx").write_bytes(binary)
    file.write_text(json.dumps(contract, indent=2) + "\n")
    print(f"{destination}  ONNX float32 max error {error:.3g}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    export(a.checkpoint, a.destination)
