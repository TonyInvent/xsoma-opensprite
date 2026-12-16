"""Read the Jetson CAN state. Exit 3 only for settings the installer can restore."""
import argparse
import json
from pathlib import Path
import runpy
import subprocess
import sys

from openimu_interface import find_openimu
from open_sprite_runtime.socketcan import audit_socketcan_active_fd_snapshot


def check(args):
    setup = runpy.run_path(str(args.setup / "restore-can-usb.py"))
    version = setup["VERSION"].read_text().strip()
    expected = "404E8D65A6EFF60079EAEC1"
    if setup["EXPECTED"] != expected:
        raise ValueError("The installer does not supply the qualified KCAN version")
    snapshot = json.loads(subprocess.check_output(["ip", "-j", "-d", "link", "show", "type", "can"]))
    links = {entry["ifname"]: entry for entry in snapshot}
    names = [f"kcan{i}" for i in range(1, 5)]
    # Preserve the SPI profile and explicitly selected PCAN device.
    default_layout = args.backend == "canfd" and not args.imu_can_interface
    if default_layout:
        mapping = setup["discover"]()
        names.append("spriteimu0")
    else:
        if args.backend == "canfd":
            names.append(find_openimu(args.imu_can_interface)["interface"])
        mapping = {name: name for name in names}
    active = {name for name in mapping.values() if "UP" in links[name]["flags"]}
    if version != expected:
        print(f"KCAN {version} loaded, expected {expected}.", file=sys.stderr)
        if active:
            raise RuntimeError("Cannot switch KCAN while links are up: " + ", ".join(sorted(active)))
        return 3
    if any(src != dst for dst, src in mapping.items()):
        if active:
            raise RuntimeError("USB mapping mismatch with active links")
        print("CAN interface names need restoration.", file=sys.stderr)
        return 3
    for name in sorted(active):
        report = audit_socketcan_active_fd_snapshot(snapshot, name)
        if not report.passed or links[name]["mtu"] != 72:
            raise RuntimeError(f"Invalid active CAN FD configuration on {name}: {report.errors}")
    down = set(names) - active
    if down:
        print("CAN links down: " + ", ".join(sorted(down)), file=sys.stderr)
        return 3
    timestamps = subprocess.run(
        ["/usr/bin/python3", str(args.setup / "can_tx_timestamp_setup.py"), "--lock", str(args.lock)],
        stdout=subprocess.PIPE, text=True,
    )
    if timestamps.returncode == 2 and timestamps.stdout:
        ports = json.loads(timestamps.stdout)["interfaces"]
        if len(ports) == 4 and all(port["rx_filter"] == 1 for port in ports):
            print("Motor TX timestamps need restoration.", file=sys.stderr)
            return 3
    timestamps.check_returncode()
    print(f"KCAN {version} verified. {len(names)} CAN FD links and four motor timestamp checks passed.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setup", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("backend", choices=("canfd", "spi"))
    parser.add_argument("--imu-can-interface")
    try:
        sys.exit(check(parser.parse_args()))
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"CAN preflight stopped: {exc}")
