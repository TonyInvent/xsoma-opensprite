#!/bin/bash
# Start the 300-second Xbox profile using saved qualification for the selected IMU.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd -P)
runtime="$repo/runtime"
hardware="$repo/sim2real/hardware"
[[ -s $repo/build/trial.sha256 ]] || { echo "Run bash jetson/prepare.sh first." >&2; exit 1; }
cd "$repo/build"
operation=
imu_backend=canfd
imu_options=()
while (($#)); do
  case "$1" in
    --qualify|--check-cache|--check-can) [[ -z $operation ]] || exit 2; operation=$1 ;;
    --imu-backend) [[ ${2:-} == canfd || ${2:-} == spi ]] || exit 2; imu_backend=$2; shift ;;
    --imu-can-interface) [[ -n ${2:-} ]] || exit 2; imu_options+=(--imu-can-interface "$2"); shift ;;
    *) echo "Usage: $0 [--qualify|--check-cache|--check-can] [--imu-backend canfd|spi] [--imu-can-interface IFACE]" >&2; exit 2 ;;
  esac
  shift
done
[[ $(hostname -s) == tony-jetson && $(id -un) == tony ]] || {
  echo "This hardware profile is restricted to the prepared Jetson 253." >&2
  exit 1
}
if [[ -z $operation && ( ! -t 0 || ! -t 1 ) ]]; then
  echo "Start the powered trial at the operator terminal." >&2
  exit 2
fi
exec 9>operator.lock
flock -n 9 || { echo "Another build or Xbox session is active." >&2; exit 1; }
[[ $(<checkout.path) == "$repo" ]] || { echo "Build moved. Rebuild in a fresh directory." >&2; exit 1; }
sha256sum --quiet --check trial.sha256
python=$(<python.path)
export PYTHONDONTWRITEBYTECODE=1
echo "XSoma swing50 iteration 1000 | 31 joints | 50 Hz | 2 s pose handoff"
can_setup="$repo/jetson-usb-names"
commissioning_lock=/home/tony/supermimic-run002-20261106/commissioning.lock
[[ -f $commissioning_lock ]] || { echo "Shared commissioning lock missing." >&2; exit 1; }
if [[ $operation != --check-can ]]; then
  if (( $(printf %s "$PWD/trial-XXXXXX/disabled/state.sock" | wc -c) >= 108 )); then
    echo "Path too long for the controller socket. Build in a shorter checkout path." >&2
    exit 1
  fi
  if [[ $operation != --qualify && ! -d qualification/$imu_backend ]]; then
    echo "No qualification for this build. Run --qualify first." >&2
    exit 1
  fi
fi

# Only an interactive operator can request a repair. A busy bus, an unknown
# device or a failed check must never fall through to motor commissioning.
check_can() {
  PYTHONPATH="$runtime/src:$runtime/tools" "$python" -B "$repo/scripts/check_kcan.py" \
    "$can_setup" "$commissioning_lock" "$imu_backend" "${imu_options[@]}"
}
check_can || {
  status=$?
  if [[ $status != 3 || $operation == --check-can || $operation == --check-cache || ! -t 0 || ! -t 1 ]]; then
    exit "$status"
  fi
  bash "$can_setup/install.sh" --check
  echo "Recovery may reload KCAN, refresh udev rules, and configure five CAN FD links and TX timestamps."
  read -r -p "With the robot supported, drives disabled and CAN idle, type CAN to restore or Enter to cancel: " answer
  [[ $answer == CAN ]] || { echo "Cancelled before CAN setup."; exit 2; }
  sha256sum --quiet --check trial.sha256
  sudo /bin/bash "$can_setup/install.sh"
  check_can || exit "$?"
}
if [[ $operation == --check-can ]]; then exit 0; fi
if [[ $operation != --check-cache && ! -r /dev/input/js0 ]]; then
  echo "Connect the Xbox controller before starting." >&2
  exit 2
fi
export LD_LIBRARY_PATH="$PWD/native" PYTHONPATH="$runtime/src"
export SPRITE_INFERENCE_THREADS=2 SPRITE_NO_ORT_SPINNING=1
unset SPRITE_INFERENCE_DIAGNOSTICS
# Give only this launcher and its descendants a temporary RT priority limit.
# CAN selects FIFO 50 on CPU 2. Only the two compute threads select RR 1.
if [[ $(ulimit -r) != 50 ]]; then sudo prlimit --pid "$$" --rtprio=50:50; fi
native/sprite_can_shadow --check-commissioning-scheduler 2
cache="$PWD/qualification/$imu_backend"
mkdir -p "$cache"
output=$PWD
new_output() {
  if [[ $output == "$PWD" ]]; then
    output=$(mktemp -d "$PWD/trial-XXXXXX")
    echo "Evidence: $output"
  fi
}
run_phase() {
  local phase=$1
  shift
  "$python" -u "$runtime"/tools/run_supermimic_commissioning.py \
    --runtime-root "$runtime" --bundle "$PWD/swing-1000" \
    --hardware "$hardware/hardware.json" \
    --joint-limits "$hardware/joint-limits.json" \
    --build "$PWD/native" --icm "$PWD/icm/sprite_icm45686" \
    --imu-backend "$imu_backend" "${imu_options[@]}" \
    --lock "$commissioning_lock" --output "$output/$phase" \
    --tracked-startup "$hardware/reviewed-profile" \
    --training-full-body --direct-policy-start --coherent-action-send --sling-window \
    --operator-status "$output/$phase-operator.log" --gamepad-control-device /dev/input/js0 \
    --cpu-frequency-socket /run/open-sprite-cpu-frequency/lease.sock "$@"
}
ensure_phase() {
  local phase=$1 evidence_flag=$2
  shift 2
  local cached="$cache/$phase" candidate
  # Check the saved reports before prompting. Commissioning checks both again.
  for candidate in "$cached" "$PWD"/trial-*/"$phase"; do
    [[ -f $candidate/commissioning.json ]] || continue
    if run_phase check --check-saved-evidence "$evidence_flag" "$candidate"; then
      ln -sfnT "$(readlink -f "$candidate")" "$cached"
      return 0
    fi
  done
  if [[ $operation != --qualify ]]; then
    echo "Missing matching $imu_backend $phase evidence. Run --qualify for this IMU." >&2
    return 1
  fi
  new_output
  echo "Running $phase once for this build. Keep the robot supported and stationary."
  run_phase "$phase" "$@"
  ln -sfnT "$output/$phase" "$cached"
}
ensure_phase disabled --passed-disabled
ensure_phase fault --passed-deadline-fault --deadline-fault
if [[ -n $operation ]]; then echo "Both disabled checks passed. Exiting without motor enable."; exit 0; fi
echo "This policy has no powered qualification."
echo "Command limits: forward +0.70, reverse -0.50, lateral +/-0.50 m/s; yaw +/-0.70 rad/s. Full-speed forward braking takes up to 4 seconds."
echo "Full-gain standing for 20 seconds after IMU calibration, then a 300-second Xbox input window."
echo "Keep fall protection, clear the travel area, and keep the motor power cutoff within reach."
echo "After XBOX_WINDOW_OPEN, center sticks, release LT, then hold LT to move. Releasing LT brakes."
echo "Release LB and RB once, then hold both continuously for 3 seconds to end the run and disable all 31 drives."
read -r -p "With the robot supported, stationary and drives disabled, type XBOX300 to start: " ready
[[ $ready == XBOX300 ]] || exit 2
new_output
run_phase powered --enable-suspended --passed-disabled "$cache/disabled" --passed-deadline-fault "$cache/fault"
