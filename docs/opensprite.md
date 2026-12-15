# OpenSprite v5 velocity tracking on Apple silicon

Use the [included ONNX package](../results/opensprite/actor) for **offline simulation**.
Training starts from random weights. MacMimic provides the 31-joint robot, control data, scene,
contract format and replay code. The trainer loads no motion bank or pretrained policy.

## Lab replay check

This fork contains the selected iteration-500 actor in `results/opensprite/actor`.
Keep it separate from the original 100k package. The [MacMimic Jetson build](https://github.com/TonyInvent/MacMimic/blob/8b3b06bd76daf5848f8d8e398f7a33373b6f5a18/sim2real/build-jetson.sh)
selects the 100k actor explicitly. Its previous hardware records apply only to that bundle.

The following check runs on a machine with an existing MacMimic checkout, its runtime
dependencies, NumPy and ONNX Runtime CPU. It needs neither Metal nor MuJoCo. Run from
the XSoma checkout. Set `MACMIMIC_ROOT` to the actual checkout and use the Python
interpreter with those dependencies on the lab machine.

```sh
export MACMIMIC_ROOT="$HOME/mac_mimic"
(cd results/opensprite/actor && shasum -a 256 -c SHA256SUMS)
python3 tools/opensprite_lab_replay.py
```

On Linux, `sha256sum -c SHA256SUMS` also works in the actor directory.
The [reference output](../results/opensprite/lab-replay.json) records the model, contract
and fixture digests. The script checks the control profile and replays 803 fixed inputs
from MacMimic with raw action history and the 100-frame pose handoff. It opens no devices.
The recorded states do not respond to the new model's actions. This tests inference and
interface compatibility only.

The separate `macmimic_bundle_binding` result is currently `accepted: false` with
`run002 training/model identity mismatch`. A successful script exit means the file replay
finished. Powered tests require dedicated XSoma model support in the native runtime,
native replay parity and fresh qualification for this exact model. Keep the existing
model identities and validation checks intact.

## Replay on a Mac with MacMimic

Run from the XSoma root. The MacMimic environment needs its usual editable package, MuJoCo,
ONNX, ONNX Runtime and OpenSprite data. The checkout used here was `8b3b06bd` with
`data/OpenSprite-SuperMimic` at `bc570e27`. Change `MACMIMIC_ROOT` or `OPENSPRITE_REPO`
for other locations.

```sh
export MACMIMIC_ROOT="$HOME/mac_mimic"
py="$MACMIMIC_ROOT/.venv/bin/python"
pkg="$PWD/results/opensprite/actor"
"$py" "$MACMIMIC_ROOT/tools/opensprite_control.py" "$pkg" --sequence
mkdir -p runs
"$py" -m xsoma.opensprite.benchmark "$pkg" --out runs/replay.json
```

For interactive **MuJoCo** control with a paired Xbox controller, run
`"$MACMIMIC_ROOT/.venv/bin/mjpython" "$MACMIMIC_ROOT/tools/opensprite_control.py" "$pkg" --xbox`.
MacMimic's simulation profile is `paper`. Start with small stick deflections.
Full stick can request velocities well outside the training range.

## Train, export and verify

Use an arm64 Mac with Metal access, Xcode Command Line Tools and uv. Use a fresh run
directory. Checkpoints contain the live and averaged actors for inference. Omit the two uv
commands when the XSoma environment already exists.

```sh
uv venv --python 3.12 .venv
uv pip install -r requirements-mac.txt
run="$PWD/runs/sprite-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m xsoma.opensprite.train --log-dir "$run"
pkg="$run/actor"
"$py" -m xsoma.opensprite.export "$run/ckpt/000500.npz" "$pkg"
"$py" -m xsoma.opensprite.benchmark "$pkg"
(cd "$MACMIMIC_ROOT" && "$py" tools/opensprite_validation/upstream_history.py "$pkg")
```

The exporter checks the asset revision, control profile, action mapping, joint order, float32
ONNX output against NumPy and MacMimic's offline policy contract. The upstream history check
feeds simulated joint and IMU samples to the original observation builder. To record the
sequence, set `FFMPEG` to the encoder path if needed and run
`"$py" "$MACMIMIC_ROOT/tools/opensprite_control.py" "$pkg" --video "$run/replay.mp4"`.

## How the port works

- MacMimic creates the scene, contact geometry, actuator gains and limits. A temporary source
  adapter translates NablaEngine 1.0.5's 33-body ancestry masks into Metal 64-bit constants.
  The converter restores the actuator arrays and reset pose at full precision after the MJCF
  round trip. The solver options are applied after scene attachment, which can print MuJoCo
  warnings about parent and child defaults.
- Each policy step runs ten 2 ms position-control substeps. A JAX host task collects 1,024
  environments on NablaEngine Metal, varying friction, center of mass and initial conditions.
  MLX fits an eight-step world model and differentiates 40-step imagined rollouts using the
  XSoma Metal kernels. The loss rewards tracking, balance, smooth actions and foot lift.
  `--no-clearance` disables the lift term.
- The 50 Hz policy sees ten frames in MacMimic term order, followed by commanded forward,
  lateral and yaw velocities. The 993 inputs become 201 features using the latest frame,
  rolling mean and command. The actor has no observed global position, yaw or linear velocity.
  The contract keeps the required `embedded_running_norm` replay tag. Actual preprocessing
  uses fixed scales and RMSNorm in the ONNX graph, as recorded in `normalization_details`.
  The controller maps 31 outputs to targets with `default_joint_pos + 0.25 * action`.
- In training logs, `reward` is the mean linear velocity tracking score and `avg_len` smooths
  the age of active episodes. Use the separate CPU MuJoCo benchmark for tracking and falls.

## Results on an M4 Pro

The [training run](../results/opensprite/train.jsonl) used seed 49 and continued to 700
iterations for checkpoint selection. The default now stops at 500. Times start at trainer
entry and include setup with local caches and 16 initial collection steps. They exclude
Python imports, installation, export and replay. At 500 iterations the learner had performed
951 policy updates and collected 528,384 simulated steps in 54.01 s, including 3.10 s of setup.
Cold builds and independent training runs can vary.

| Iteration | Wall time | 37 s replay | Random trials completed | Steady yaw MAE in the wider range |
|---:|---:|:---:|---:|---:|
| 250 | 27.9 s | fell | untested | — |
| 300 | 33.2 s | passed | untested | — |
| 400 | 43.5 s | passed | 128/128 | 0.0374 rad/s |
| **500** | **54.0 s** | **passed** | **128/128** | **0.0228 rad/s** |
| 700 | 77.6 s | passed | 127/128 | 0.0152 rad/s |

[Checkpoint results](../results/opensprite/checkpoints.json) include the first saved actor
and every 50th iteration. Trial errors use completed episodes only. Iteration 700 fell when
commanded to reverse, strafe and turn simultaneously near the limits. Iteration 500 tracked
turns more accurately than 400 in the wider range and completed all selection trials.

### Independent test of the selected actor

The [held-out run](../results/opensprite/held-out.json) used `--count 128 --seed 2027`
after selection on seed 2026. For each range the benchmark samples independent uniform
commands, resets the MacMimic CPU MuJoCo scene and holds each command for five seconds.
Steady MAE compares the last two seconds' mean velocity to the target for each trial.
Full-frame MAE averages absolute instantaneous errors across all five seconds, including startup.
Each triple gives forward m/s, lateral m/s and yaw rad/s in that order.

| Range | Completed | Steady MAE | Full-frame MAE |
|---|---:|---|---|
| MacMimic OpenSprite, [−0.3, 0.6], ±0.2, ±0.6 | 128/128 | 0.0092, 0.0094, 0.0066 | 0.0249, 0.0164, 0.0407 |
| Training, ±0.9, ±0.55, ±1.5 | 128/128 | 0.0183, 0.0186, 0.0229 | 0.0421, 0.0307, 0.0838 |

The [continuous stick replay](../results/opensprite/replay.mp4) covers forward, both lateral
directions, reverse, both walking turns and release. It uses the original MacMimic inputs
without resets. The video overlay shows forward and yaw velocities. See the
[per-phase results](../results/opensprite/benchmark-500.json) for lateral measurements.
The [upstream runtime comparison](../results/opensprite/upstream_history_replay.json)
completed 1,850 frames with maximum absolute action difference 1.08e-6 or less.

These are short flat-floor simulation trials. At a 0.63 m/s command the peak clearance
of the lowest foot-box corner was 8.8 mm left and 7.7 mm right, sampled at 50 Hz. The
[earlier baseline](../results/opensprite/baseline) used no lift reward and XML-rounded
actuator values. It took shorter steps with about 1–2 mm peak clearance. Low-speed turns
still undershoot, especially the −0.2 rad/s case at −0.168 rad/s. Uneven ground, pushes,
sensor delays and physical deployment remain unverified. The package sets
`hardware_qualified` to false.
