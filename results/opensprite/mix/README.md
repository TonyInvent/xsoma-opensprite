# OpenSprite mixed terrain at iteration 1,000

The [selected package](opensprite-mix-1000.zip) contains the [seed 50 actor](actor),
contract and checksums. The [training log](train.jsonl) records 1,040,384 environment
steps in 137.2 s on an M4 Pro, including setup. The policy uses the same ten frames
and command as the [flat-ground actor](../actor). See the [map settings and commands](../../../docs/opensprite.md#mixed-terrain).

## Continuous demo

[Watch the 37-second video](directions.mp4) or inspect the [phase measurements](directions.json).
MacMimic runs the exported ONNX policy for 1,850 consecutive control steps on map 2031.
The scripted commands change over half a second. The controller receives no position
or heading correction. The route starts on ±6 mm terrain and briefly enters a tile
with shallow pits and bumps. The camera follows the robot.

| Time | Command |
|---|---|
| 0–6 s | Stand for one second, then walk forward |
| 6–10 s | Reverse |
| 10–18 s | Strafe left, then right |
| 18–25 s | Pivot right, then left |
| 25–35 s | Walk while turning right, then left |
| 35–37 s | Stop |

The arrow in the top view shows measured heading. The terrain traces show the ground
elevation beneath each foot center, including during swing. The velocity display
uses body-frame forward and lateral speeds in m/s and yaw rate in rad/s. Positive
lateral and yaw commands mean left. The video shows a rolling 0.5 s mean.
The phase report uses a longer window and records about 9° of drift during the
forward phase. The reverse phase averaged −0.407 m/s for a −0.30 m/s command.

## Direction tests

The [72 individual trials](direction-trials.json) are separate from the video.
Each command ran for five seconds from the center of each of the 12 non-flat
tiles on map 2031. The table averages the final two seconds across starts.
Success means finishing with the correct sign on the commanded axis.
It does not impose a speed tolerance.

| Command | Target | Measured mean | Completed in direction |
|---|---:|---:|---:|
| Forward | +0.55 m/s | +0.561 m/s | 12/12 |
| Reverse | −0.30 m/s | −0.380 m/s | 12/12 |
| Strafe left | +0.20 m/s | +0.205 m/s | 12/12 |
| Strafe right | −0.20 m/s | −0.212 m/s | 12/12 |
| Pivot right | −0.58 rad/s | −0.571 rad/s | 12/12 |
| Pivot left | +0.58 rad/s | +0.565 rad/s | 12/12 |

Every tile has a level reset patch. In all 24 pivot tests, the ground under the
foot centers stayed within 1 mm of level. The continuous video includes turns
away from those patches.

## Selection

Both mixed runs started from scratch. The table reports completed five-second
trials and mean steady planar error on the three uneven tile types. For each
trial, take the Euclidean distance between the mean XY velocity over the last
two seconds and the XY command, then average across trials. Yaw is separate.
Each model saw the same evaluation commands and start positions.

| Training | Infinite plane, seeds 2027–28 | Heightfields, seeds 2029–30 | Uneven tiles, m/s |
|---|---:|---:|---:|
| Flat, seed 49 | 512/512 | [128/128](plane-2029.json) + [128/128](plane-2030.json) | 0.0236 |
| [Mix, seed 49](seed49) | 511/512 | [128/128](seed49/mix-2029.json) + [128/128](seed49/mix-2030.json) | 0.0290 |
| [Mix, seed 50](actor) | [256/256](benchmark-2027.json) + [256/256](benchmark-2028.json) | [128/128](mix-2029.json) + [128/128](mix-2030.json) | 0.0238 |

Seed 50 finished all trials and tracked better than the other mixed run. Seed 49
fell at 1.44 s on a [wide-range plane command](seed49/benchmark-2028.json) of
(0.799 m/s, −0.519 m/s, 0.774 rad/s). The two mixed runs used different training
maps and initial weights. One pair of runs cannot isolate the effect of terrain.

The selected actor completed the 37 s flat-ground sequence. The [runtime history
check](upstream_history_replay.json) matched 1,850 frames within 1.14e-6 maximum
absolute action difference. The [803-frame file replay](lab-replay.json) tests
recorded inputs only. MacMimic rejects the model identity for its hardware bundle.
This package is for simulation and offline evaluation only.

## Held-out map

After selection both actors completed 256/256 trials on map 2031. Each row uses
64 identical commands. Errors are mean steady planar errors in m/s.

| Starting tile | [Flat training](plane-2031.json) | [Mixed training](mix-2031.json) |
|---|---:|---:|
| Flat heightfield | 0.0225 | 0.0243 |
| ±3 mm | 0.0234 | 0.0274 |
| ±6 mm | 0.0251 | 0.0300 |
| Pits and bumps | 0.0236 | 0.0260 |
| All three uneven types | 0.0240 | 0.0278 |

In the pit and bump trials, foot-center rays saw more than 1 mm of elevation
change in 51/64 flat-policy trials and 56/64 mixed-policy trials. All trials
are included. On the uneven types, mixed training reduced mean absolute lateral
error (0.0093 to 0.0087 m/s) but increased forward error (0.0202 to 0.0248 m/s)
and yaw error (0.0174 to 0.0189 rad/s). The mixed policy has no demonstrated
overall advantage over the flat baseline on this map.
