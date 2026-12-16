"""Compare every native XSoma frame against Python before sealing this build."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile
from types import SimpleNamespace

import numpy as np

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root / "runtime/src"), str(root / "runtime/tools")]
from open_sprite_runtime.supermimic_run002 import prepare_bundle, verify_bundle
from open_sprite_runtime.supermimic_replay import verify_case, file_sha256, PolicyContract
import run_supermimic_commissioning as commissioning

work = root / "build"
bundle = work / "swing-1000"
build = work / "native"
os.environ["LD_LIBRARY_PATH"] = str(build)
manifest = work / "trial.sha256"
if manifest.exists():
    raise SystemExit("A sealed build already exists.")
archive = root.parent / "results/opensprite/arm-swing/opensprite-swing-1000.zip"
profile = root / "training_control_profile.json"
fixture = root / "sim2real/evidence/xbox803-input.bin"
hardware = root / "sim2real/hardware"
setup = root / "jetson-usb-names"
fixture_sha = "adcaee78beab0001b1abdfe1c1e4eebb36af74b32c2197a45a7cb544cdfcfccd"


def require_digest(path, digest):
    if file_sha256(path) != digest:
        raise SystemExit(f"Unexpected SHA-256 for {path}")


require_digest(archive, "307571517e3646d8fc156574f7337afc30fa6504842ec0b8a106c772dd1d6c88")
require_digest(fixture, fixture_sha)
require_digest(hardware / "hardware.json", commissioning.HARDWARE_SHA)
require_digest(hardware / "joint-limits.json", commissioning.LIMITS_SHA)
for name, digest in commissioning.MATCHED_PROFILE_SHA.items():
    require_digest(hardware / "reviewed-profile" / name, digest)

# Exercise the actual 31-joint export offline, before requesting any device access.
with tempfile.TemporaryDirectory(dir=work) as scratch:
    tmp = Path(scratch)
    with zipfile.ZipFile(archive) as z:
        for name in ("contract.json", "policy.onnx"):
            (tmp / name).write_bytes(z.read(name))
    prepare_bundle(tmp / "contract.json", profile, tmp / "bundle")
    if not bundle.exists():
        (tmp / "bundle").rename(bundle)
    args = SimpleNamespace(runtime_root=root / "runtime", hardware=hardware / "hardware.json",
                           joint_limits=hardware / "joint-limits.json", duration=commissioning.XBOX_DURATION)
    commissioning.prepare(args, tmp, PolicyContract.load(tmp / "contract.json"))
    for name, digest in commissioning.MATCHED_MAPPING_SHA.items():
        require_digest(tmp / name, digest)
verify_bundle(bundle)
contract = PolicyContract.load(bundle / "contract.json")
frames = np.fromfile(fixture, dtype="<f8", offset=32 + 93 * 8).reshape(803, 71)
output = Path(tempfile.mkdtemp(prefix="replay-", dir=work)) / "paced"
report = verify_case(contract, frames, build / "sprite_supermimic_replay", output,
                     handoff=True, benchmark=True, threads=2, warmup=100)
print(json.dumps(report, indent=2), flush=True)
if not (report["passed"] and report["handoff_steps"] == 100
        and report["fixture_sha256"] == fixture_sha
        and report["timing"]["ort_version"] == "1.23.2"
        and report["timing"]["deadline_misses"] == 0
        and report["timing"]["mode"] == "paced_recorded_states_no_hardware"):
    raise SystemExit("Paced replay failed")
# Keep the kernel-specific module outside Git. Never load it during preparation.
module = work / "kcan.ko"
lab_module = Path.home() / "mac-gpc-swing4-50/jetson-usb-names/driver/kcan.ko"
source = Path(os.environ.get("SPRITE_KCAN_MODULE", module if module.exists() else lab_module))
if source.is_file() or "SPRITE_KCAN_MODULE" in os.environ:
    require_digest(source, "c8587bb874ad973d50ee59136ce6e3695af162cdf070e89673b84fe6c985528a")
    if source.resolve() != module.resolve():
        shutil.copyfile(source, module)
else:
    print("No local KCAN module found. Driver recovery requires the reviewed kcan.ko.")

paths = [output / "report.json", output / "native.bin", root / "prepare.sh", root / "replay.py",
         work / "checkout.path", root / "check_start.py",
         root / "scripts/xbox.sh", root / "scripts/check_kcan.py", work / "python.path",
         archive, fixture, profile, setup / "can_tx_timestamp_setup.py", setup / "restore-can-usb.py", setup / "install.sh",
         setup / "89-opensprite-can.rules", setup / "sprite-x4-channel",
         work / "icm/sprite_icm45686", build / "libonnxruntime.so.1",
         build / "sprite_supermimic_replay", build / "sprite_can_shadow",
         build / "sprite_supermimic_protected_ipc", *bundle.glob("*"),
         *(root / "runtime/src/open_sprite_runtime").rglob("*.py"),
         *(root / "runtime/tools").glob("*.py"),
         *(p for p in hardware.rglob("*") if p.is_file()),
         *(p for p in (root / "runtime/native").rglob("*") if p.is_file())]
if module.exists():
    paths.append(module)
lines = [f"{file_sha256(p)}  {p}\n" for p in sorted(paths)]
manifest.with_suffix(".tmp").write_text("".join(lines))
manifest.with_suffix(".tmp").rename(manifest)
print(output)
