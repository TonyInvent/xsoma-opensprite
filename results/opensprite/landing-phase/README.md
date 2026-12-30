# OpenSprite Landing Phase policy

[Download policy ZIP](https://github.com/TonyInvent/xsoma-opensprite/raw/main/results/opensprite/landing-phase/opensprite-landing-phase.zip) · [ONNX and contract](actor) · [Soft Contact baseline](../soft-contact)

**Tested on OpenSprite v5** · generation 100 · 80% of the learned weight change · 50 Hz

## Hardware trial

On 30 December 2026, an operator tested this ONNX policy on OpenSprite v5.
The [trial report and trace](hardware/2026-12-30) cover 237.5 seconds of
recorded control, including the initial stand. The controller met every
20 ms deadline and clipped ankle targets in 942 of 11,877 action groups.
The operator stopped the run early and all 31 drives confirmed disable.
Landing Phase remains unqualified. Landing forces were measured only in simulation.

The lab used a [separate build](hardware/2026-12-30#runtime-and-checks) pinned
to this model. The [default Jetson launcher](../../../jetson/scripts/xbox.sh)
still selects Swing 1000.

## Verify the download offline

The ZIP contains `policy.onnx`, `contract.json` and `SHA256SUMS`.
Its SHA-256 is `1b6448af9f16cb3dba077ca383dc7c0d4c59000c2c00c366095e3231f7a18f63`.
The ONNX SHA-256 is `672817421174597a970d75cedb7cdfbc2f629e90037b0f12e6ce77c957b96f83`.

From the repository root with the [MacMimic environment](../../../docs/opensprite.md#lab-replay-check),
check the packaged files and replay 803 recorded inputs without opening any devices.

```sh
pkg=results/opensprite/landing-phase/actor
(cd "$pkg" && shasum -a 256 -c SHA256SUMS)
"$HOME/mac_mimic/.venv/bin/python" tools/opensprite_lab_replay.py --package "$pkg"
```

The [reference output](lab-replay.json) shows both the inference results and
`macmimic_bundle_binding.accepted = false`. This replay does not test closed-loop
balance or qualify the policy for powered operation.

## Simulation results

The objective targets half the mean landing peak of the input actor. A landing starts
when a foot exceeds 2 N after at least 30 ms unloaded. We sum the normal forces
on that foot every 2 ms and take the largest sample in the first 60 ms. We kept
the robot, collision model, contact parameters and actuator gains unchanged.

The 50% target was missed. The candidate retains 80% of the learned weight change
from generation 100. A more aggressive generation 50 model reached 245 N on
seed 3493 but fell once on the separate 256-trial test. Further tuning also
produced falls during fast lateral turns.

| 160 matched trials, seed 3493 | [Arm Swing](../soft-contact/parent-3493.json) | [Soft Contact](../soft-contact/contact-3493.json) | [Candidate](contact-3493.json) |
|---|---:|---:|---:|
| Mean landing peak | 361 N | 325 N | 252 N |
| 95th percentile landing peak | 489 N | 461 N | 381 N |
| Mean touchdown speed | 0.422 m/s | 0.367 m/s | 0.276 m/s |
| Maximum touchdown speed | 0.920 m/s | 0.806 m/s | 1.689 m/s |
| Force-weighted slip | 43.7 mm/s | 40.3 mm/s | 32.9 mm/s |
| Steady planar tracking error | 0.0267 m/s | 0.0294 m/s | 0.0269 m/s |
| Steady yaw error | 0.0174 rad/s | 0.0208 rad/s | 0.0227 rad/s |
| RMS pelvis tilt | 1.82° | 1.75° | 1.94° |
| Mean peak clearance on plane | 22.7 mm | 18.8 mm | 16.4 mm |

We used seed 3493 during selection. On 128 fresh trials with seed 4861, both actors
finished every trial. Mean landing peaks fell from [339 N](soft-4861.json) to
[263 N](contact-4861.json), a 22.6% reduction. Peak touchdown speed can still
increase on individual steps, especially on pits and bumps.

The selected actor completed [256 terrain trials](mix-2031.json), [128 plane trials](plane-2027.json),
[24 push tests](push.json) and the [37-second direction sequence](directions.txt).
Mean peak tilt after pushes rose from 2.96° to 3.50°. The [803-frame offline replay](lab-replay.json)
completed. The original MacMimic binding still rejects this model identity.

## Reproduce

The [training log](train.jsonl) covers 100 generations in about 122 seconds.
Calibration fits time windows around each landing from the actor's hidden features.
During training, leg output weights adapt to those windows. Folding the result
into the existing layers preserves 993 inputs and 31 outputs at 50 Hz.
No foot sensor or future observation is required at inference.

Start with the local generation 20 checkpoint from the [Soft Contact training run](../../../docs/opensprite.md#fine-tune-soft-contact).
Use a fresh output directory.

```sh
.venv/bin/python -m xsoma.opensprite.finetune runs/soft78/ckpt/000020.npz runs/phase-repro --seed 80 --pairs 24 --steps 125 --iters 100 --force-ratio .5 --landing-phase --weight-fraction .8
p="$HOME/mac_mimic/.venv/bin/python"
"$p" -m xsoma.opensprite.export runs/phase-repro/ckpt/000100.npz runs/phase-repro/actor
for name in soft-contact landing-phase; do
    "$p" -m xsoma.opensprite.contact_eval "results/opensprite/$name/actor" "runs/$name-4861.json" --seed 4861 --random-count 32
done
```
