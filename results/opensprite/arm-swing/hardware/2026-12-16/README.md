# OpenSprite v5 hardware trial · 16 December 2026

An operator used an Xbox controller to steer OpenSprite v5 through forward,
reverse, lateral and turning commands. The [iteration 1,000 arm-swing actor](../../actor)
ran on a Jetson Orin Nano at 50 Hz and controlled all 31 joints. The operator
reported that the robot was easy to steer and leaned gradually as it started
moving forward or backward.

**The operator ended the run early.** The recorded policy inputs span
132.36 seconds of a planned 326-second session, including the initial
standing period. The controller logged an Xbox disable request and confirmed
all 31 drives disabled. The [trial summary](trial.json) retains the original
`passed: false` and `hardware_qualified: false` flags.

## From reverse to forward

![Commanded forward velocity and IMU-derived body pitch during a reverse-to-forward transition](pitch.png)

The shaded intervals show when the operator commanded reverse and forward
motion. Lateral and yaw commands stayed at zero throughout this excerpt.
The smoothed body pitch changed from **−5.6° at 61.36 s** to **+0.8° at
63.76 s**. These are two samples from one transition. The upper trace shows
the velocity command received by the policy. Ground speed was not measured.

The [CSV](pitch.csv) gives time relative to the opening of the Xbox window
at frame 1,002 (zero-based). Each row contains one policy input sample.
Pitch is `atan2(gx, hypot(gy, gz))` in degrees, using gravity projected into
the robot's base frame. The dark line is a centered 25-sample mean. The CSV
includes 12 extra samples on each side of the plot for this calculation.
Run `python plot.py` in this directory with NumPy and Matplotlib to
[rebuild the figure](plot.py).

## Control and shutdown

| Measurement | Powered run |
|---|---:|
| Recorded policy inputs, including the handshake | 6,619 |
| Complete 31-motor action groups | 6,618 |
| Motor commands in the transmission audit | 205,158 |
| Longest interval from oldest feedback to target acceptance | 7.299 ms |
| Missed 20 ms control deadlines | 0 |
| Drives reporting disabled at exit | 31 of 31 |

The transmission audit passed for the recorded groups. It checks the timing
and order of transmitted commands. It cannot establish that the robot reached
every target or quantify walking accuracy. The powered controller listed
`Xbox operator disable request` as its only error.

## Model and test history

The lab used a separate [MacMimic-based runtime](../../../../../jetson) that verified both SHA-256
digests in the [published actor package](../../actor/SHA256SUMS). It used
ten frames of history, previous raw actions and a two-second transition from
the measured pose. The [original offline check](../../lab-replay.json)
still describes the stock runtime's rejection of the XSoma model identity.

The [build and replay instructions](../../../../../jetson/README.md) use the
same policy ZIP. A clean rebuild on the original Jetson reproduced all five
digests listed under `sha256` in [trial.json](trial.json). The IMU executable
also matched the original lab log. Rechecking all 6,619 recorded input frames
reproduced the two-second handoff, previous-action history and joint targets.

Before this run, native and Python replay agreed on all 803 recorded frames.
The disabled test passed. A right ankle CAN feedback timestamp failed to
advance during the first deadline test, before fault injection. The retry
triggered the intended timeout and passed. The timestamp issue did not recur
in this powered run. Its cause remains unresolved.

[Trial data](trial.json) includes selected fields from the controller and
transmission reports, the command ranges, model and runtime hashes, and
digests of the original lab logs. This record covers one operator-controlled
session with the arm-swing policy.
