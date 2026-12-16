#!/usr/bin/env bash
# Build the native runtime and verify recorded inference without opening devices.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
runtime="$here/runtime"
work="$here/build"
mkdir -p "$work"
exec 9>"$work/operator.lock"
flock -n 9 || { echo "This build is busy." >&2; exit 1; }
if [[ -f $work/trial.sha256 ]]; then
  [[ $(<"$work/checkout.path") == "$here" ]] || { echo "Build moved. Rebuild in a fresh directory." >&2; exit 1; }
  sha256sum --quiet --check "$work/trial.sha256"
  echo "Existing build verified. Use a fresh build directory to rebuild and requalify."
  exit 0
fi
if [[ -d $work/qualification ]]; then
  echo "Unsealed build with commissioning records. Preserve this directory and start a fresh build." >&2
  exit 1
fi
python=${SPRITE_PYTHON:-$HOME/open_sprite_runtime/.venv/bin/python}
include=${SPRITE_ORT_INCLUDE:-$HOME/open_sprite_runtime/build/policy_native_stage2/include}
[[ $python == /* && -x $python && -f $include/onnxruntime_cxx_api.h ]] || {
  echo "Set SPRITE_PYTHON to an absolute interpreter path and SPRITE_ORT_INCLUDE to the ORT 1.23.2 headers." >&2
  exit 1
}
export PYTHONPATH="$runtime/src:$runtime/tools" PYTHONDONTWRITEBYTECODE=1
lib=$("$python" - <<'PY'
from pathlib import Path
import onnxruntime as ort
if ort.__version__ != "1.23.2":
    raise SystemExit("Expected ONNX Runtime 1.23.2")
print(Path(ort.__file__).parent / "capi/libonnxruntime.so.1.23.2")
PY
)
lib=${SPRITE_ORT_LIBRARY:-$lib}
[[ -f $lib ]] || { echo "Missing ORT CPU shared library at $lib" >&2; exit 1; }
lib=$(realpath "$lib")
printf '%s\n' "$python" > "$work/python.path"
printf '%s\n' "$here" > "$work/checkout.path"
cmake -S "$runtime/native" -B "$work/native" -DCMAKE_BUILD_TYPE=Release \
  -DSPRITE_ORT_INCLUDE="$include" -DSPRITE_ORT_LIBRARY="$lib"
cmake --build "$work/native" -j3
ln -sfn "$lib" "$work/native/libonnxruntime.so.1"
export LD_LIBRARY_PATH="$work/native"
(cd "$work/native" && ctest --output-on-failure)
cmake -S "$runtime/native/icm45686" -B "$work/icm" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/icm" -j3
(cd "$work/icm" && ctest --output-on-failure)
"$python" "$here/replay.py"
