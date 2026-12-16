"""Restore the reviewed Jetson motor/IMU CAN mapping after USB enumeration changes."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
MODULE = HERE.parent / "build/kcan.ko"
MODULE_SHA256 = "c8587bb874ad973d50ee59136ce6e3695af162cdf070e89673b84fe6c985528a"
EXPECTED = "404E8D65A6EFF60079EAEC1"
# The GPC and MacMimic launchers on 253 serialize hardware access on this inode.
LOCK = Path("/home/tony/supermimic-run002-20261106/commissioning.lock")
NET = Path("/sys/class/net")
VERSION = Path("/sys/module/kcan/srcversion")


def read(path):
    return path.read_text().strip()


def run(*args, **kw):
    subprocess.run(args, check=True, **kw)


def discover():
    devices = {}
    parents = {}
    for ch in Path("/sys/class/kcan").glob("kcanusb*"):
        iface = (ch / "device").resolve(strict=True)
        usb = iface.parent
        ident = (read(usb / "idVendor"), read(usb / "idProduct"))
        index = int(read(ch / "ctrlr_number"))
        if ident == ("395e", "0020") and 0 <= index < 4:
            target = f"kcan{index+1}"
        elif ident == ("0c72", "0012") and index == 0:
            target = "spriteimu0"
        else:
            raise RuntimeError(f"Unexpected adapter or channel: {ch}")
        name = read(ch / "ndev")
        if target in devices or name in devices.values() or (NET/name/"device").resolve(strict=True) != iface:
            raise RuntimeError(f"Ambiguous channel: {ch}")
        devices[target] = name
        parents[target] = usb
    if set(devices) != {"kcan1","kcan2","kcan3","kcan4","spriteimu0"} or len(set(parents.values())) != 2:
        raise RuntimeError("Expected one complete X4 and one dedicated OpenIMU adapter")
    for target, name in sorted(devices.items()):
        print(f"{parents[target].name}: {name} -> {target}", flush=True)
    return devices


def active(name):
    return int(read(NET/name/"flags"), 16) & 1


def repair():
    devices = discover()
    if read(VERSION) != EXPECTED:
        if any(active(n) for n in devices.values()) or set(Path("/sys/bus/usb/drivers/kcan").glob("*:*")) != {
            Path("/sys/bus/usb/drivers/kcan")/(NET/n/"device").resolve().name for n in devices.values()
        }:
            raise RuntimeError("Driver switch requires idle adapters and no unrelated bound USB interfaces")
        run("modprobe", "-r", "kcan")
        try:
            run("insmod", str(MODULE))
        except subprocess.CalledProcessError:
            run("modprobe", "kcan")
            raise
        run("udevadm", "settle")
        if read(VERSION) != EXPECTED:
            raise RuntimeError("Unexpected loaded KCAN driver")
        devices = discover()
    moves = {dst:src for dst,src in devices.items() if dst != src}
    for dst,src in moves.items():
        if active(src) or ((NET/dst).exists() and dst not in moves.values()):
            raise RuntimeError(f"Interface busy or name collision: {src} -> {dst}")
    temporary = {}
    for index,(dst,src) in enumerate(moves.items()):
        tmp = f"spfix{os.getpid()}x{index}"
        run("ip","link","set","dev",src,"name",tmp)
        temporary[dst] = tmp
    for dst,tmp in temporary.items():
        run("ip","link","set","dev",tmp,"name",dst)
    devices = discover()
    if any(dst != src for dst,src in devices.items()):
        raise RuntimeError("Final hardware channel mapping mismatch")
    for name in sorted(devices):
        if not active(name):
            run("ip","link","set","dev",name,"type","can","bitrate","1000000","dbitrate","5000000","fd","on")
            if name != "spriteimu0":
                run("ip","link","set","dev",name,"txqueuelen","1000")
            run("ip","link","set","dev",name,"up")
        state = json.loads(subprocess.check_output(["ip","-j","-d","link","show","dev",name]))[0]
        info = state["linkinfo"]["info_data"]
        if ("UP" not in state["flags"] or state["mtu"] != 72 or info.get("state") != "ERROR-ACTIVE"
            or info["bittiming"]["bitrate"] != 1000000 or info["data_bittiming"]["bitrate"] != 5000000):
            raise RuntimeError(f"Unexpected CAN FD configuration on {name}")
    return devices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if os.uname().nodename != "tony-jetson" or os.uname().release != "5.15.199-tegra":
        raise SystemExit("Unexpected host or kernel")
    if not MODULE.is_file():
        raise SystemExit("Missing reviewed kcan.ko. See the KCAN prerequisites in jetson/README.md.")
    if hashlib.sha256(MODULE.read_bytes()).hexdigest() != MODULE_SHA256:
        raise SystemExit("Bundled KCAN module SHA-256 mismatch")
    version = subprocess.check_output(["modinfo", "-F", "srcversion", str(MODULE)], text=True).strip()
    kernel = subprocess.check_output(["modinfo", "-F", "vermagic", str(MODULE)], text=True).split()[0]
    if version != EXPECTED or kernel != os.uname().release:
        raise SystemExit("Bundled KCAN module does not match the qualified driver and kernel")
    print(f"Loaded KCAN {read(VERSION)}; verified bundled KCAN {version} for {kernel}.", flush=True)
    if not args.apply:
        discover()
        return
    if os.geteuid() != 0:
        raise SystemExit("Run sudo bash install.sh to apply the configuration")
    with LOCK.open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        discover()
        run("install", "-D", "-m", "0755", str(HERE/"sprite-x4-channel"), "/usr/local/libexec/sprite-x4-channel")
        run("install", "-m", "0644", str(HERE/"89-opensprite-can.rules"), "/etc/udev/rules.d/89-opensprite-can.rules")
        run("udevadm", "control", "--reload-rules")
        repair()
        run("/usr/bin/python3", str(HERE/"can_tx_timestamp_setup.py"), "--apply",
            "--lock", str(LOCK), "--inherited-lock-fd", str(lock.fileno()), pass_fds=(lock.fileno(),))
        print("USB mapping, five CAN FD links and four motor TX timestamp settings verified. No motor commands sent.")


if __name__ == "__main__":
    main()
