# OpenSprite with reciprocal arm swing

[Watch the footwork and shoulder curves](directions.mp4) ·
[Compare with the previous policy](arm-swing.mp4) ·
[Download the ONNX package](https://github.com/TonyInvent/xsoma-opensprite/raw/main/results/opensprite/arm-swing/opensprite-swing-1000.zip)

## Hardware trial

On 16 December 2026, an operator drove OpenSprite v5 with this actor using an
Xbox controller. The [trial record](hardware/2026-12-16) includes a
[reverse-to-forward pitch trace](hardware/2026-12-16/pitch.png), the
[underlying samples](hardware/2026-12-16/pitch.csv) and the
[controller and shutdown results](hardware/2026-12-16/trial.json).
The operator ended the run after about 132 seconds. All 31 drives reported
they were disabled. The policy remains unqualified for hardware deployment.

## Reading the simulation demo

The [37-second run](directions.json) uses a single policy with scripted velocity
commands, no resets and no heading correction. Both camera views show the same
simulation step. The teal and gold traces show the last two seconds of left and
right shoulder pitch in degrees. Positive values mean forward swing on either side.
The arrow in the top view shows the robot's heading. The bottom row compares the
current command to measured body velocities averaged over half a second.

| Time | Motion |
|---|---|
| 0–6 s | Stand, then walk forward |
| 6–10 s | Reverse |
| 10–18 s | Strafe left, then right |
| 18–25 s | Pivot right, then left |
| 25–35 s | Walk through a right turn and a left turn |
| 35–37 s | Stop |

In the separate [comparison video](arm-swing.mp4), the inset shows the previous
[seed 50 actor](../mix/actor). Both start at the same position on map 2031 and
receive the same 37 seconds of commands. Each model controls all 31 joints in
its own MuJoCo simulation. The paths can diverge.

The optional training loss derives shoulder pitch targets from the difference
between left and right leg pitch, using hip pitch plus half the knee angle.
It accounts for mirrored joint axes and fades the target toward zero as the
forward or reverse command goes to zero. The exported policy still takes 993
inputs and has no external phase clock, arm controller or motion clip.

## Measurements

The [training run](train.jsonl) took 123.2 s on an M4 Pro, including setup.
The following measurements come from simulation.
During the forward phase from 2 to 5.5 s, peak-to-peak shoulder pitch increased
from 2.4° / 3.3° to 25.6° / 25.7° (left / right). Wrist positions relative to
the shoulders correlated with opposite foot positions relative to the pelvis
at 0.95 / 0.96 along the heading axis. Elbow ranges were 3.1° / 2.7°.
See the [baseline](baseline.metrics.json) and [new measurements](rollout.metrics.json).

On the three uneven tile types in [map 2031](mix-2031.json), mean steady planar
velocity error was 0.0264 m/s across 192 trials, compared with 0.0278 m/s
for the [previous mixed policy](../mix/mix-2031.json). Both completed all 256 trials including flat tiles.
The new policy completed [72 single-axis checks](direction-trials.json) with the
correct direction. The mean reverse speed was 0.35 m/s for a 0.30 m/s command.
These results cover one training seed. The direction test checks the sign of
motion, with no speed tolerance. The 24 pivot trials begin on level reset patches.
The comparison video also shows that the two policies follow different paths.

The [recorded input check](lab-replay.json) reports the original MacMimic
bundle identity mismatch. The hardware trial used a separate runtime that
verifies the XSoma actor and contract hashes.

## Reproduce

With the [Mac environments](../../../docs/opensprite.md) installed, run from the repository root.

```sh
.venv/bin/python -m xsoma.opensprite.train --terrain mix --arm-swing --seed 50 --iters 1000
"$HOME/mac_mimic/.venv/bin/python" -m xsoma.opensprite.directions results/opensprite/arm-swing/actor
```

The replay command uses the packaged weights. The training command writes a new run.
