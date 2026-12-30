# OpenSprite soft-contact policy

[ONNX package](opensprite-soft-contact.zip) · [Contract](actor/contract.json) · [Parent policy](../arm-swing/README.md)

This is a simulation candidate. The original arm-swing package is unchanged. The new
actor retains the ten-frame 993 → 512 → 256 → 128 → 31 architecture, raw-action
feedback, 50 Hz policy and MacMimic joint order. The [recorded-input check](lab-replay.json)
ran 803 frames. The MacMimic run002 hardware binding rejected the new model identity.
This package has no hardware qualification.

## Watch the comparison

[![OpenSprite arm swing and soft contact walking side by side](comparison.jpg)](comparison.mp4)

[Play the 37-second video](comparison.mp4) · [Landing measurements](comparison.json)

A is the arm-swing parent and B is the soft-contact candidate. Both receive the same
command sequence on map 2031 without resets. Each foot close-up follows its own
simulation. Teal marks the left side and amber marks the right. The shoulder
curves show two seconds of pitch with positive angles indicating forward swing.

The lower charts show the last three seconds on identical scales. Each dot marks
the normal approach speed at touchdown. The line between dots guides the eye.
The force traces show every 2 ms sample of the normal load on each foot. The large
force readout tracks the peak over the first 60 ms of the latest landing.
The running means include only completed landing windows.

| This replay | A · Arm swing | B · Soft contact |
|---|---:|---:|
| Landings | 133 | 131 |
| Mean touchdown speed | 0.371 m/s | 0.325 m/s |
| Mean landing peak | 314 N | 284 N |
| Maximum foot load | 703 N | 640 N |

During the right pivot from 18 to 21.5 s, the mean landing peak dropped from 264 N
to 192 N. The change varied by maneuver. During the initial forward command from
1 to 6 s, mean touchdown speed increased from 0.468 to 0.481 m/s and the mean
landing peak changed from 353 to 349 N. Each phase includes braking and transitions
within its time range.

To recreate the 1080p50 video on macOS, run the following from the repository root
with FFmpeg on the path and Pillow installed in the MacMimic environment.

```sh
"$HOME/mac_mimic/.venv/bin/python" tools/opensprite_contact_video.py
```

## Results after selection

The final comparison used 40 random commands from the OpenSprite range on a plane,
3 mm roughness, 6 mm roughness and pits and bumps up to 12 mm. Both policies used
the same command, initial position and terrain for each five-second trial. The
[original](parent-3493.json) and [new](contact-3493.json) results include every
trial. Different paths can lead to different foot contacts on the same terrain.

| CPU MuJoCo, seed 3493 | Arm swing | Soft contact |
|---|---:|---:|
| Completed | 160/160 | 160/160 |
| Landings measured | 2,246 | 2,370 |
| Mean normal touchdown speed | 0.422 m/s | 0.367 m/s |
| 95th percentile touchdown speed | 0.606 m/s | 0.558 m/s |
| Mean per-landing peak normal force | 361 N | 325 N |
| 95th percentile landing peak | 489 N | 461 N |
| Largest individual foot load in scored intervals | 878 N | 741 N |
| Force-weighted tangential speed | 43.7 mm/s | 40.3 mm/s |
| Mean steady planar velocity error | 0.0267 m/s | 0.0294 m/s |
| Mean steady yaw rate error | 0.0174 rad/s | 0.0208 rad/s |
| Mean framewise planar velocity error | 0.0499 m/s | 0.0517 m/s |
| Mean RMS pelvis tilt | 1.82° | 1.75° |
| Mean peak sole clearance on the plane | 22.7 mm | 18.8 mm |

The new actor took slightly more steps with less clearance. Mean landing peak
force decreased in 138 of 160 trials and slip decreased in 115. Steady planar
tracking error increased by 0.0027 m/s overall and by 0.0035 m/s on uneven ground.
The simulation gives no absolute bound on hardware contact loads.

For each foot, sum the solver normal force over ground contact points every 2 ms.
A landing starts above 2 N after at least 30 ms at or below 2 N. Measure the fastest
closing point carrying over 0.1 N using the pre-integration velocity and the
contact normal. Take the largest foot load in the following 60 ms including the
initial sample. Score complete windows after the first second and pool landings.
The largest individual load and slip include all contacts after the first second,
including contacts outside landing windows. Slip is the force-weighted magnitude
of tangential point velocity, averaged across trials. The steady errors use the
last two seconds. Framewise errors and tilt include the whole trial. Sole height
is measured relative to world zero and only represents clearance on the plane.

In a [separate recovery check](push.json), the controller received a 40 N horizontal
pelvis force for 100 ms at t = 2 s on a plane. Both actors completed all 24 trials
across six commands and four push directions. The average maximum tilt after the
push was 2.96° versus [3.01° for the parent](parent-push.json).

## Training and selection

The starting point was the averaged XSoma actor from arm-swing iteration 1,000,
seed 50. The optional NablaEngine Metal trace collects normal loads, closing
velocity and tangential speed at all ten physics substeps. An evolution strategy
optimizes these costs directly in the simulator because the 50 Hz learned
transition cannot resolve an intervening force peak.

The [fine-tuning pass](train.jsonl) ran 100 generations in 146 seconds of rollout
and optimization time. Each generation compared 24 opposite perturbation pairs,
the parent and the current candidate on the same 16 scenarios per actor. The
81 parameters adjust the six leg outputs using both legs, mirrored biases and
the three command gains. They are folded into the first and last affine layers
before export. The original shoulder output columns remain intact. The log records
the pre-update candidate. The exported checkpoint contains the generation 20 update.

The objective penalizes RMS touchdown speed, maximum per-foot load, RMS excess of
20 ms peak loads over body weight and slip. It also penalizes velocity and yaw
error, tilt, falls, reduced swing height and changes in foot contact timing.
An earlier run with weaker gait constraints reduced plane clearance to 7.6 mm.
Later candidates could fall during combined fast lateral motion and turning.
Generation 20 retained completion across both flat-ground command ranges.

- [Scripted contacts](contact-2047.json) and [parent](parent-2047.json) cover 40 trials.
- [Randomized selection trials](contact-2619.json) and [parent](parent-2619.json) cover 96 trials.
- [Mixed terrain](mix-2031.json) and [parent](../arm-swing/mix-2031.json) both completed 256/256.
  Uneven-ground mean steady planar error increased from 0.0264 to 0.0288 m/s.
- [Plane](plane-2027.json) and [parent](parent-plane-2027.json) both completed 64/64 OpenSprite
  commands and 64/64 wider training commands.
- The [37-second replay](directions.txt) completed without resets.

## Reproduce

Use the [Mac environments](../../../docs/opensprite.md) and the local arm-swing
checkpoint matching the base SHA-256 in the contract. The checkpoint directory
must be new. Select generation 20 from the full 100-generation schedule.

```sh
.venv/bin/python -m xsoma.opensprite.finetune runs/swing50/ckpt/001000.npz runs/contact-repro --seed 78 --pairs 24 --steps 150 --iters 100
p="$HOME/mac_mimic/.venv/bin/python"
"$p" -m xsoma.opensprite.export runs/contact-repro/ckpt/000020.npz runs/contact-repro/actor
for name in arm-swing soft-contact; do
    actor="results/opensprite/$name/actor"
    "$p" -m xsoma.opensprite.contact_eval "$actor" "runs/$name-holdout.json" --seed 3493 --random-count 40
    "$p" -m xsoma.opensprite.balance_eval "$actor" "runs/$name-push.json"
done
```
