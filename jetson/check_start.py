"""Independently audit a recorded direct start, without changing its status."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root / "runtime/tools"), str(root / "runtime/src")]
from run_supermimic_commissioning import verify_direct_start
from open_sprite_runtime.supermimic_replay import NATIVE_RECORD
from open_sprite_runtime.supermimic_run002 import verify_bundle

trial = Path(sys.argv[1])
binding = verify_bundle(root / "build/swing-1000")
status = json.loads((trial / "commissioning.json").read_text())
if status["fingerprints"]["policy.onnx"] != binding["policy_sha256"]:
    raise ValueError("The trial used a different actor")
contract = json.loads((root / "build/swing-1000/contract.json").read_text())
records = np.fromfile(trial / "native.bin", dtype=NATIVE_RECORD)
feedback = np.fromfile(trial / "native.bin.inputs", dtype="<f8").reshape(-1, 71)
with (trial / "native.bin.startup.csv").open() as f:
    trace = list(csv.DictReader(f))
verify_direct_start(records, feedback, trace, contract)
np.testing.assert_array_equal(records["obs"][1:, 899:930], records["raw"][:-1])
limits = np.frombuffer((trial / "target.bin").read_bytes(), dtype="<f8", count=124, offset=16).reshape(4,31)
waypoints = np.array([[float(row[f"waypoint_{j}_rad"]) for j in range(31)] for row in trace[1:]])
np.testing.assert_allclose(waypoints, np.clip(records["target"][1:], limits[0], limits[1]), rtol=0, atol=1e-10)
print(json.dumps(dict(source=str(trial), frames=len(records), handoff_steps=100,
                      original_passed=status["passed"], original_failure=status["failure"],
                      history_and_target_check=True, max_abs_command=np.abs(feedback[:,68:]).max(axis=0).tolist(),
                      max_abs_raw_action=float(abs(records["raw"]).max())), indent=2))
