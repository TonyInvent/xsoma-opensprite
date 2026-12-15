# OpenSprite v5 velocity tracking on Apple silicon

Use the [included ONNX package](../results/opensprite/actor) for **offline simulation**.
Training starts from random weights. MacMimic provides the 31-joint robot, control data, scene,
contract format and replay code. The trainer loads no motion bank or pretrained policy.

## Lab replay check

This fork contains the selected iteration-1,000 actor in `results/opensprite/actor`.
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
.venv/bin/python -m xsoma.opensprite.train --log-dir "$run" --iters 1000
pkg="$run/actor"
"$py" -m xsoma.opensprite.export "$run/ckpt/001000.npz" "$pkg"
"$py" -m xsoma.opensprite.benchmark "$pkg"
(cd "$MACMIMIC_ROOT" && "$py" tools/opensprite_validation/upstream_history.py "$pkg")
```

For a shorter run, omit `--iters 1000` and export `ckpt/000500.npz`. The exporter
expects full-history checkpoints. The earlier 201-feature weights have a different
first layer. Their [ONNX package and results](../results/opensprite/pooled) remain available
for comparison and can be replayed directly.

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
  lateral and yaw velocities. ONNX reorders the runtime input to ten chronological
  99-element frames plus the current command. The MLP uses all 993 features with
  separate first-layer weights for each time slot. Hidden widths are 512, 256 and
  128, with RMSNorm on the first layer, ELU after each hidden layer and a linear
  31-action output. The actor has 677,663 trainable parameters and receives no
  global position, yaw or measured linear base velocity.
  The contract keeps the required `embedded_running_norm` replay tag. Actual preprocessing
  uses fixed scales and RMSNorm in the ONNX graph, as recorded in `normalization_details`.
  The controller maps 31 outputs to targets with `default_joint_pos + 0.25 * action`.
- In training logs, `reward` is the mean linear velocity tracking score and `avg_len` smooths
  the age of active episodes. Use the separate CPU MuJoCo benchmark for tracking and falls.

## Results on an M4 Pro

The [training run](../results/opensprite/train.jsonl) used seed 49. Wall time starts at
trainer entry and includes setup with local caches and 16 initial collection steps.
It excludes imports, installation, export and evaluation. Cold builds and independent
training runs can vary.

| Iteration | Wall time | Environment steps | Xbox replay | Random trials | Peak foot clearance L/R |
|---:|---:|---:|:---:|---:|---:|
| 500 | 61.2 s | 528,384 | passed | 512/512 | 13.9 / 12.8 mm |
| 1,000 | 122.1 s | 1,040,384 | passed | 512/512 | 23.7 / 22.5 mm |

The [included actor](../results/opensprite/actor) is iteration 1,000. It improved steady
tracking on both evaluation seeds. Foot clearance is the peak height of the lowest
foot-box corner over the last three seconds at 0.63 m/s, sampled at 50 Hz.

### Command tracking

Run `"$py" -m xsoma.opensprite.benchmark "$pkg" --count 128 --seed 2027` and
repeat with seed 2028 and a separate `--out` file. Each seed tests 128 commands per
range, resetting the MacMimic CPU MuJoCo scene before each five-second trial.
Steady MAE compares each trial's final two-second mean velocity to its target.
The three columns report forward, lateral and yaw errors. The linked data also include
instantaneous errors averaged over all five seconds and the individual commands.

| Iteration | Eval seed | OpenSprite steady MAE (m/s, m/s, rad/s) | Wider range steady MAE (m/s, m/s, rad/s) |
|---:|---:|---|---|
| 500 | [2027](../results/opensprite/benchmark-500-2027.json) | 0.0085, 0.0103, 0.0124 | 0.0163, 0.0162, 0.0208 |
| 500 | [2028](../results/opensprite/benchmark-500-2028.json) | 0.0097, 0.0095, 0.0124 | 0.0174, 0.0157, 0.0208 |
| 1,000 | [2027](../results/opensprite/benchmark-1000-2027.json) | 0.0052, 0.0026, 0.0071 | 0.0146, 0.0087, 0.0140 |
| 1,000 | [2028](../results/opensprite/benchmark-1000-2028.json) | 0.0057, 0.0029, 0.0092 | 0.0162, 0.0089, 0.0136 |

MacMimic's OpenSprite command range is [−0.3, 0.6] m/s forward, ±0.2 m/s lateral
and ±0.6 rad/s yaw. The wider training range uses ±0.9, ±0.55 and ±1.5 respectively.
Individual low-speed commands can still undershoot. At −0.2 rad/s the selected actor
averaged −0.167 rad/s in the right-turn test.

### Does frame order matter?

The [order check](../results/opensprite/frame-order.json) placed a 0.03125 rad left-knee
offset in one of the nine older slots, keeping the current frame and all temporal means
fixed. Other inputs were zero except for upright gravity and a 0.25 m/s forward command.
The previous actor produced one distinct output across the nine inputs. Both new
checkpoints produced nine. This verifies order sensitivity for the tested inputs.

The [37-second replay](../results/opensprite/replay.mp4) covers forward, both lateral
directions, reverse, walking turns and release without resets.
The [runtime comparison](../results/opensprite/upstream_history_replay.json) matched all
1,850 simulated frames within 1.2e-6 maximum absolute action difference.
These tests cover flat-floor simulation and recorded inputs. Uneven ground, pushes,
sensor delays and physical deployment remain unverified. Hardware qualification is false.
