# Landing Phase on OpenSprite v5 · 30 December 2026

The operator reported that Landing Phase worked well during an Xbox-controlled
trial on OpenSprite v5. A Jetson Orin Nano ran the [published actor](../../actor)
at 50 Hz for all 31 joints. The recording includes the initial stand and
forward, reverse, lateral and turning commands.

**The operator stopped the trial early.** Holding LB and RB triggered a disable
request. All 31 drives reported disabled. The controller recorded that request
as its only error. The [trial summary](trial.json) preserves `passed: false`
and `hardware_qualified: false` for this incomplete 326-second test.

| Measurement | Powered trial `trial-bjRXsb` |
|---|---:|
| Recorded feedback span, including the initial stand | 237.55 s |
| Recorded policy inputs, including the initial handshake | 11,878 |
| Complete 31-motor action groups | 11,877 |
| Motor commands in the transmission audit | 368,187 |
| Longest interval from oldest feedback to target acceptance | 7.268 ms |
| Missed 20 ms deadlines | 0 |
| Drives reporting disabled at exit | 31 of 31 |

The transmission audit passed. These measurements describe command delivery.
The trial did not measure ground speed or foot contact forces. The
[22.6% reduction in mean landing peak](../../#simulation-results) comes from
128 MuJoCo trials comparing Landing Phase with Soft Contact.

## Commands, ankle limits and timing

![Xbox velocity commands, ankle target corrections and controller timing over the powered trial](trace.png)

The first two panels show velocity requests reaching the policy. The third
shows how far the controller moved each frame's most heavily clipped ankle
target to keep it within the configured position limits. The last panel
shows the time from the oldest motor feedback sample to target acceptance.

Ankle targets needed clipping in **942 of 11,877 frames (7.9%)**. Left ankle
pitch accounted for 625 frames, right ankle pitch for 425 and right ankle
roll for five. Counts overlap. The largest correction was 0.546 rad at the
left ankle. These are differences between requested and limited targets.
They do not establish that a physical joint exceeded a limit.

The [CSV](trace.csv) pairs policy inputs with the corresponding accepted
CAN sequences. Time starts at the first feedback timestamp. The handshake
has no ankle correction values. The final state without an accepted target
is excluded. Values are rounded to six decimal places. Run `python plot.py`
in this directory with NumPy and Matplotlib to rebuild the figure.

## Runtime and checks

The trial used `force80-100-80` from [commit 2f2ca57](https://github.com/TonyInvent/xsoma-opensprite/commit/2f2ca57292093a2bc78f5d3c015d7dd806fabd56).
The [runtime diff](runtime.patch) records the five files changed in the lab
checkout to select and verify the Landing Phase ZIP, contract and ONNX model.
The [repository launcher](../../../../../jetson/scripts/xbox.sh) still selects
Swing 1000. The lab retained the same joint limits, gains, two-second handoff
and operator controls. No previous policy's test records were used.

- Native and Python inference matched on 803 recorded frames. A separate
  audit of the powered log verified the handoff, action history and targets.
- The 326-second disabled test passed. The Xbox controller disconnected
  during that run. The first fault test exited before injection when it
  could not open the controller to check LB and RB.
- After reconnection, the retry triggered the expected 20 ms timeout.
  Both accepted checks matched the powered build, recorded zero enable
  attempts and confirmed all 31 drives disabled.
- An earlier powered attempt (`trial-WY8I1n`) ended without a final report.
  The operator subsequently found a poorly seated battery. The available
  logs cannot establish the cause. The table and plot cover only the later
  run, `trial-bjRXsb`.
