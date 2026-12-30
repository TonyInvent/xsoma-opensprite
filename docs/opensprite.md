# OpenSprite v5 velocity tracking on Apple silicon

The latest [Landing Phase actor](../results/opensprite/landing-phase/actor) ran in
a [supervised hardware trial](../results/opensprite/landing-phase/hardware/2026-12-30)
using a separate Jetson build. It remains unqualified for hardware deployment.
The [offline verification instructions](../results/opensprite/landing-phase#verify-the-download-offline)
cover its model hash and hardware binding status. The examples below reproduce
the earlier [Soft Contact actor](../results/opensprite/soft-contact/actor). The [Arm Swing actor](../results/opensprite/arm-swing/actor)
is the baseline in the [comparison video](../results/opensprite/soft-contact).
The [previous mixed-terrain actor](../results/opensprite/mix/actor) and
[flat-ground actor](../results/opensprite/actor) remain available.

MacMimic provides the 31-joint robot, control data, scene, contract format and
replay code. XSoma trains Arm Swing from random weights. Soft Contact starts
from the averaged Arm Swing checkpoint and optimizes measured contact costs.

## Lab replay check

The [Soft Contact policy ZIP](https://github.com/TonyInvent/xsoma-opensprite/raw/main/results/opensprite/soft-contact/opensprite-soft-contact.zip)
contains `policy.onnx`, `contract.json` and `SHA256SUMS`. The same files live in
`results/opensprite/soft-contact/actor`. Always pass that directory explicitly to the lab script.
Omitting `--package` selects the original flat-ground example.

Keep the XSoma policy separate from MacMimic's 100k package. The [MacMimic Jetson build](https://github.com/TonyInvent/MacMimic/blob/8b3b06bd76daf5848f8d8e398f7a33373b6f5a18/sim2real/build-jetson.sh)
selects the 100k actor explicitly. Its previous hardware records apply only to that bundle.

The following check runs on a machine with an existing MacMimic checkout, its runtime
dependencies, NumPy and ONNX Runtime CPU. It needs neither Metal nor MuJoCo. Run from
the XSoma checkout. Set `MACMIMIC_ROOT` to the actual checkout and use the Python
interpreter with those dependencies on the lab machine.

```sh
export MACMIMIC_ROOT="$HOME/mac_mimic"
(cd results/opensprite/soft-contact/actor && shasum -a 256 -c SHA256SUMS)
python3 tools/opensprite_lab_replay.py --package results/opensprite/soft-contact/actor
```

On Linux, `sha256sum -c SHA256SUMS` also works in the actor directory.
The [reference output](../results/opensprite/soft-contact/lab-replay.json) records the model, contract
and fixture digests. The script checks the control profile and replays 803 fixed inputs
from MacMimic with raw action history and the 100-frame pose handoff. It opens no devices.
The recorded states do not respond to the new model's actions. This tests inference and
interface compatibility only.

The separate `macmimic_bundle_binding` result is currently `accepted: false` with
`run002 training/model identity mismatch`. A successful script exit means the file replay
finished. Powered tests require dedicated XSoma model support in the native runtime,
native replay parity and fresh qualification for this exact model. Keep the existing
model identities and validation checks intact.

The [16 December 2026 hardware trial](../results/opensprite/arm-swing/hardware/2026-12-16)
used an [isolated Jetson runtime](../jetson) adapted for the exact XSoma arm-swing model
and contract. Native and Python outputs matched on all 803 recorded frames.
The lab ran the disabled and deadline checks on that build before the powered
trial. The Jetson scripts still select the original Swing 1000 package.
The stock MacMimic binding result and the policy's hardware qualification
flag remain unchanged.

From the repository root on the prepared Jetson, run `bash jetson/prepare.sh`
to reproduce the native replay. The [Jetson guide](../jetson/README.md)
covers the lab-specific dependencies, disabled checks and operator controls.

## Replay on a Mac with MacMimic

Run from the XSoma root. The MacMimic environment needs its usual editable package, MuJoCo,
ONNX, ONNX Runtime and OpenSprite data. The checkout used here was `8b3b06bd` with
`data/OpenSprite-SuperMimic` at `bc570e27`. Change `MACMIMIC_ROOT` or `OPENSPRITE_REPO`
for other locations.

```sh
export MACMIMIC_ROOT="$HOME/mac_mimic"
py="$MACMIMIC_ROOT/.venv/bin/python"
pkg="$PWD/results/opensprite/soft-contact/actor"
"$py" -m xsoma.opensprite.directions "$pkg"
```

To replay Landing Phase instead, run
`"$py" -m xsoma.opensprite.directions results/opensprite/landing-phase/actor`.
Compare with the [recorded phase velocities](../results/opensprite/landing-phase/directions.txt).

The example in the code block replays the Soft Contact side of the [featured comparison](../results/opensprite/soft-contact#watch-the-comparison)
on map 2031 in CPU MuJoCo. The program prints mean forward and lateral velocities
in m/s and yaw rate in rad/s for each phase. It runs headlessly and stops on a fall.
See the [command sequence](../results/opensprite/mix/directions.json) for the
start pose and ramp timing, and [both actors’ landing measurements](../results/opensprite/soft-contact/comparison.json)
for the results. Use `results/opensprite/arm-swing/actor` to replay side A. Engine and platform
differences can affect contact dynamics over a long sequence.

For the separate MacMimic flat-ground Xbox sequence and random command benchmark, run

```sh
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
.venv/bin/python -m xsoma.opensprite.train --log-dir "$run" --iters 1000 --terrain mix --seed 50 --arm-swing
pkg="$run/actor"
"$py" -m xsoma.opensprite.export "$run/ckpt/001000.npz" "$pkg"
"$py" -m xsoma.opensprite.benchmark "$pkg"
"$py" -m xsoma.opensprite.benchmark "$pkg" --terrain mix --count 32 --seed 2029
(cd "$MACMIMIC_ROOT" && "$py" tools/opensprite_validation/upstream_history.py "$pkg")
```

The Arm Swing baseline uses seed 50 and `--arm-swing`. During training, shoulder pitch
follows the opposite leg using hip and knee angles. The target fades as the forward
or reverse command approaches zero. The exported ONNX graph uses the existing
993 inputs and produces all 31 actions, including both arms. Inference needs no
separate arm controller.

Omit `--arm-swing` for the previous mixed-terrain setup. The defaults are mixed
terrain, seed 49 and 500 iterations.
Use `--terrain plane --seed 49` for the original
flat-ground setup. The benchmark defaults to the flat plane for compatibility with
MacMimic's Xbox replay. For a shorter run, omit `--iters 1000` and export `ckpt/000500.npz`. The exporter
expects full-history checkpoints. The earlier 201-feature weights have a different
first layer. Their [ONNX package and results](../results/opensprite/pooled) remain available
for comparison and can be replayed directly.

The exporter checks the asset revision, control profile, action mapping, joint order, float32
ONNX output against NumPy and MacMimic's offline policy contract. The upstream history check
feeds simulated joint and IMU samples to the original observation builder. To record the
sequence, set `FFMPEG` to the encoder path if needed and run
`"$py" "$MACMIMIC_ROOT/tools/opensprite_control.py" "$pkg" --video "$run/replay.mp4"`.

### Fine-tune Soft Contact

After the Arm Swing run above, use its averaged checkpoint. The optimizer measures
the foot loads and velocities at each physics substep on Metal. Keep the full
100-generation schedule because it sets the exploration scale. Export generation
20 to match the selection used in the [published comparison](../results/opensprite/soft-contact).

```sh
tuned="$run/soft-contact"
.venv/bin/python -m xsoma.opensprite.finetune "$run/ckpt/001000.npz" "$tuned" --seed 78 --pairs 24 --steps 150 --iters 100
"$py" -m xsoma.opensprite.export "$tuned/ckpt/000020.npz" "$tuned/actor"
"$py" -m xsoma.opensprite.contact_eval "$tuned/actor" "$tuned/contacts.json" --seed 3493 --random-count 40
"$py" -m xsoma.opensprite.balance_eval "$tuned/actor" "$tuned/push.json"
```

## Mixed terrain

OpenSprite stands 0.95 m tall. Its foot collision boxes measure 104 × 44 mm.
The map uses 100 mm horizontal spacing, 1 mm height increments and 20 shuffled
8 × 8 m tiles. The maximum deviation from level is 12 mm, about 1.3% of robot
height. The robot's physical obstacle limit remains untested.

| Surface | Reset probability | Height relative to level |
|---|---:|---:|
| Flat | 40% | 0 mm |
| Light roughness | 30% | ±3 mm |
| Moderate roughness | 20% | ±6 mm |
| Shallow pits and bumps | 10% | 8–12 mm down or up |

Every reset samples a tile uniformly and starts on its central 0.4 × 0.4 m level
patch. A robot can cross seams, so the percentages describe starts, not time spent.
Pits and bumps have 0.2–0.5 m plateaus with 0.1 m transitions and at least two
zero-height grid samples between features. They have no vertical steps.
Training uses one map per run with seed `42 + training seed`.

NablaEngine uses analytic heightfield contacts in place of the infinite plane.
The world model and reward use the same map for pelvis height and sole clearance.
The actor receives no map or new sensor channels. During collection the pelvis
threshold is relative to the local ground. CPU evaluation uses MacMimic's original
fall check, including its absolute 0.25 m pelvis threshold.

For the [original flat versus mixed comparison](../results/opensprite/mix), run the mixed benchmark on
both packages with seeds 2029 and 2030, using a different `--out` file for each run.
Each seed generates a fresh heightfield and 32 OpenSprite-range commands with
planar speed at least 0.2 m/s. Each command runs for five seconds from the same
tile center for both policies, once per surface type. The flat tile is a level
heightfield. Its contact solver can differ from the infinite plane.
`peak_ground_mm` uses downward rays beneath the two foot centers at 50 Hz.
It measures terrain traversed, including during swing, and does not certify contact.
The final comparison uses a separate map with `--seed 2031 --count 64`.
To evaluate the arm-swing model on that same map, use the following command
with the packaged actor and the MacMimic interpreter.

```sh
mkdir -p runs
"$py" -m xsoma.opensprite.benchmark results/opensprite/arm-swing/actor --terrain mix --seed 2031 --count 64 --out runs/swing-2031.json
```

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

## Flat-ground results on an M4 Pro

The [flat-ground model ZIP](https://github.com/TonyInvent/xsoma-opensprite/raw/main/results/opensprite/opensprite-full-1000.zip)
and [Xbox replay](../results/opensprite/replay.mp4) remain available for comparison.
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

For the published flat-ground baseline, set `pkg="$PWD/results/opensprite/actor"`.
Run `"$py" -m xsoma.opensprite.benchmark "$pkg" --count 128 --seed 2027 --out runs/flat-2027.json`
and repeat with seed 2028 and a separate `--out` file. Each seed tests 128 commands per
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
The results in this section cover flat-floor simulation and recorded inputs.
Pushes, sensor delays and physical deployment remain unverified for this
flat-ground actor. Hardware qualification is false.
