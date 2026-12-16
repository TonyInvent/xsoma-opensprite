# Reproduce the OpenSprite v5 trial on Jetson 253

This directory contains the controller, inference and IMU sources used for
[the 16 December 2026 hardware trial](../results/opensprite/arm-swing/hardware/2026-12-16).
It targets the lab's calibrated 31-joint OpenSprite v5 and Jetson Orin Nano.
The [hardware profile](sim2real/hardware) is specific to that robot. The trial
ended at the operator's request and the policy remains unqualified.

Run the commands below from the root of a fresh checkout on the Jetson.
The first step needs no robot, controller, root access or network connection.

## 1. Build and replay without opening devices

```bash
bash jetson/prepare.sh
```

The script builds the C++ controller and CPU actor, runs 11 native and four
IMU tests, and extracts the [published Swing 1000 ZIP](../results/opensprite/arm-swing/opensprite-swing-1000.zip).
It checks the model, contract, control profile, joint limits, motor order and
calibration. It then compares the native and Python implementations at 50 Hz
on [803 recorded frames](sim2real/evidence/xbox803-input.bin).

Look for `"passed": true`, zero deadline misses and a new
`jetson/build/trial.sha256`. The script prints the replay directory containing
`report.json`. Replay checks the 993 inputs, 31 raw actions, action history
and joint targets, including the 100-frame transition from the measured pose.
The tolerance is 0.0001. Recorded inputs cannot measure closed-loop balance.

Running preparation again verifies the existing build. To rebuild, preserve
the previous `jetson/build/` directory outside the checkout and prepare a clean
one while no session is running. Build paths are absolute. Keep the checkout
at the same location and use a short path for the controller's Unix socket.
Build products, local trial reports and cached checks stay out of Git.

### Dependencies on the prepared Jetson

The lab used Linux aarch64, Python 3.10.12, NumPy 2.2.6, ONNX Runtime CPU
1.23.2, GCC/G++ 11.4 and CMake 3.22.1. The scripts also use Bash, Make,
coreutils, `flock`, `taskset` and `prlimit`. The defaults below match 253.
Set these variables before preparation if the dependencies live elsewhere.

| Variable | Default or purpose |
|---|---|
| `SPRITE_PYTHON` | `$HOME/open_sprite_runtime/.venv/bin/python` with NumPy and ONNX Runtime |
| `SPRITE_ORT_INCLUDE` | `$HOME/open_sprite_runtime/build/policy_native_stage2/include` with the matching C and C++ headers |
| `SPRITE_ORT_LIBRARY` | The Python package's `capi/libonnxruntime.so.1.23.2` unless explicitly set |
| `SPRITE_KCAN_MODULE` | Optional absolute path to the reviewed KCAN module for recovery after a reboot |

### KCAN and host services

Hardware runs require the existing `tony` account on `tony-jetson`, the lab
commissioning lock at `/home/tony/supermimic-run002-20261106/commissioning.lock`,
the CPU frequency service at `/run/open-sprite-cpu-frequency/lease.sock`,
and the Xbox controller at `/dev/input/js0`. Keep the lock shared with the
other robot controllers. The [service installer](runtime/tools/install_cpu_frequency_guard.sh)
is included for host provisioning. Preparation does not install system services.

The Jetson uses kernel `5.15.199-tegra`, the X4 adapter on `kcan1` through
`kcan4` and the dedicated OpenIMU adapter on `spriteimu0`. Recovery uses
the echo-order KCAN module with source version `404E8D65A6EFF60079EAEC1`.
The kernel binary is an external dependency. On 253 preparation automatically
copies it from `$HOME/mac-gpc-swing4-50/jetson-usb-names/driver/kcan.ko`
into the ignored build directory if present. It verifies SHA-256
`c8587bb874ad973d50ee59136ce6e3695af162cdf070e89673b84fe6c985528a`.
For an offline-only build this module is optional. See the
[original KCAN patch and driver notes](https://github.com/TonyInvent/MacMimic/tree/a8ca0bfb685df4071aaafe864da0915ca70b5b75/sim2real/kcan).

## 2. Check the links and run disabled tests

```bash
bash jetson/scripts/xbox.sh --check-can
```

This read-only check needs no gamepad. Exit code 3 indicates that the
launcher can offer recovery. Other failures require inspection. With the
robot supported and stationary, drives disabled, buses idle and the Xbox
controller awake, run the following at the operator terminal.

```bash
bash jetson/scripts/xbox.sh --qualify
bash jetson/scripts/xbox.sh --check-cache
```

If recovery is needed, the interactive launcher asks for `CAN` before
calling the [local installer](jetson-usb-names/install.sh) with sudo.
This can replace the loaded module for this boot, update persistent udev
rules and a channel helper, and restore the five CAN FD links and motor
timestamps. Press Enter to cancel. The launcher repeats the checks after
recovery. It may also request sudo to set a temporary scheduling limit.

Qualification sends zero-gain frames with the drives disabled. It runs a
326-second trial and a separate injected deadline fault. A passing fault
report records the expected 20 ms timeout. Both runs must show zero enable
attempts and 31 confirmed disabled drives. A retry reuses only matching
evidence. Neither command starts a powered run. The published reports do
not populate this checkout's qualification cache.

## 3. Start a supervised hardware trial

Only the onsite operator should start this phase, with the robot supported,
drives disabled, the area clear and the physical motor cutoff within reach.
Confirm the hardware and calibration match this unit.

```bash
bash jetson/scripts/xbox.sh
```

The launcher requires both matching reports and a separate `XBOX300`
confirmation. Keep the robot stationary through IMU calibration. The
controller uses full training gains from the first active frame and blends
position targets over two seconds. It checks body stability before opening
the 300-second input window after 20 seconds of standing.

- At `XBOX_WINDOW_OPEN`, center the sticks, release LT, then hold LT.
  The left stick commands planar velocity and the right stick commands yaw.
- Releasing LT ramps velocity toward zero. Braking can take four seconds.
- Release both bumpers once, then hold LB and RB together for three seconds
  to request disable. Confirm individual feedback from all 31 drives.
  For immediate shutdown use the physical cutoff.

## 4. Inspect the evidence

The launcher prints the trial directory under `jetson/build/trial-*/`.
Each phase has its own `commissioning.json`, `can.json` and, when available,
`action-tx-audit.json`. The operator log is one directory above the phase.
To check the recorded handoff and target history, pass a specific phase path.

```bash
"$(cat jetson/build/python.path)" jetson/check_start.py jetson/build/trial-XXXXXX/powered
```

Replace `trial-XXXXXX` with the printed directory. This audit leaves the
original result intact. In [trial-Nq6pDT](../results/opensprite/arm-swing/hardware/2026-12-16/trial.json)
the operator requested disable before the planned end. The transmission
audit passed and the overall commissioning result remained false.

## Source and scope

The native code, commissioning program, profile, fixture and calibration
come from the lab's MacMimic-based XSoma deployment. See the
[MacMimic reference](https://github.com/TonyInvent/MacMimic/tree/a8ca0bfb685df4071aaafe864da0915ca70b5b75)
for the base runtime. The native flag `--macmimic-100k` selects the compatible
history and handoff behavior. The [bundle validator](runtime/src/open_sprite_runtime/supermimic_run002.py)
pins the XSoma actor and contract. No MacMimic actor is loaded.

This checkout packages the adapted sources directly, resolves the launcher's
dependencies within the checkout and builds a fresh local bundle. It omits
unrelated lab utilities, old policies, system binaries and historical trial
caches. The runtime carries its [AGPL-3.0 license](runtime/LICENSE).
The [TDK driver subset](runtime/native/third_party/tdk_icm45686) retains its
own license and notices.
