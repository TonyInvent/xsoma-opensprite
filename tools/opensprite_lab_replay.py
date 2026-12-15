"""Replay MacMimic's recorded Xbox input through XSoma. Files only, no device access."""

import argparse
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_SHA = "adcaee78beab0001b1abdfe1c1e4eebb36af74b32c2197a45a7cb544cdfcfccd"


def replay(mac, package):
    sys.path.insert(0, str(mac / "runtime/src"))
    from open_sprite_runtime.contracts import PolicyContract
    from open_sprite_runtime.handoff import MeasuredPoseActionHandoff
    from open_sprite_runtime.policy_shadow import PolicyObservationHistory
    from open_sprite_runtime.supermimic_replay import MAGIC, checked_model, file_sha256
    from open_sprite_runtime.supermimic_run002 import validate_binding

    contract = PolicyContract.load(package / "contract.json")
    data = contract.data
    if data.get("algorithm") != "XSoma" or data.get("hardware_qualified") is not False:
        raise ValueError("Expected the offline XSoma actor")
    model = checked_model(contract)
    source = mac / "policies/opensprite-velocity-100k"
    profile = source / "training_control_profile.json"
    if file_sha256(profile) != data["control_profile_sha256"]:
        raise ValueError("OpenSprite control profile digest mismatch")
    reference = json.loads((source / "contract.json").read_text())
    for key in ("asset_revision", "joint_names", "observation_terms", "command_layout",
                "stiffness", "damping", "effort_limit", "velocity_limit"):
        if data[key] != reference[key]:
            raise ValueError(f"MacMimic contract mismatch in {key}")

    fixture = mac / "sim2real/evidence/xbox803-input.bin"
    if file_sha256(fixture) != FIXTURE_SHA:
        raise ValueError("Expected the recorded MacMimic 803-frame fixture")
    buf = fixture.read_bytes()
    header = struct.Struct("<8s6I")
    blend = MeasuredPoseActionHandoff(contract)
    if header.unpack_from(buf) != (MAGIC, 10, 993, 31, 50, 803, blend.total_steps):
        raise ValueError("Unexpected replay header")
    values = np.frombuffer(buf, dtype="<f8", offset=header.size)
    for i, key in enumerate(("default_joint_pos", "action_offset", "action_scale")):
        np.testing.assert_array_equal(values[31*i:31*(i+1)], data[key])
    frames = values[93:].reshape(803, 71)
    history = PolicyObservationHistory(contract)
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    previous = np.zeros(31, dtype=np.float32)
    peak = peak_blended = 0.
    for row in frames:
        history.append(row[:31], row[31:62], previous, row[62:65], row[65:68])
        obs = history.observation(row[68:])
        raw = session.run(["action"], {"obs": obs[None]})[0]
        if raw.shape != (1, 31) or not np.isfinite(raw).all():
            raise ValueError("Invalid policy output")
        peak = max(peak, float(np.abs(raw).max()))
        if peak > data["maximum_absolute_action"]:
            raise ValueError("Policy output exceeds the contract limit")
        # Keep the raw action in history as in training and the MacMimic 100k replay.
        previous = raw[0]
        applied = blend.blend(previous, row[:31])
        peak_blended = max(peak_blended, float(np.abs(applied).max()))
    try:
        validate_binding(contract, profile)
    except ValueError as exc:
        binding = dict(accepted=False, reason=str(exc))
    else:
        binding = dict(accepted=True)
    return dict(mode="recorded_input_only", model_sha256=file_sha256(model),
                contract_sha256=file_sha256(contract.path), fixture_sha256=FIXTURE_SHA,
                frames=len(frames), max_abs_raw_action=peak, max_abs_blended_action=peak_blended,
                macmimic_bundle_binding=binding,
                hardware_qualified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--macmimic", type=Path, default=Path(os.environ.get("MACMIMIC_ROOT", "~/mac_mimic")))
    parser.add_argument("--package", type=Path, default=ROOT / "results/opensprite/actor")
    args = parser.parse_args()
    print(json.dumps(replay(args.macmimic.expanduser().resolve(), args.package), indent=2))
