"""Run MacMimic's OpenSprite simulation and independent velocity trials on an ONNX package."""

import argparse
import json
from pathlib import Path

import numpy as np

from .assets import CMD_LIMIT, DT
from opensprite_control import Controller, drive_sequence, evaluate
from supermimic_mlx.command_ranges import COMMAND_RANGES


def steady_errors(rows, field):
    completed = [r for r in rows if not r["fallen"]]
    if not completed:
        return None
    errors = [np.asarray(r["measured"]) - r[field] for r in completed]
    return np.mean(np.abs(errors), axis=0).tolist()


def trials(controller, commands):
    rows, absolute = [], []
    for cmd in commands:
        controller.reset()
        samples = []
        for _ in range(round(5 / DT)):
            measured, fallen = controller.step(cmd)
            samples.append(measured)
            if fallen:
                break
        mean = None
        if not fallen:
            mean = np.mean(samples[-round(2 / DT):], axis=0).tolist()
            absolute.append(np.abs(np.asarray(samples) - cmd).mean(0))
        rows.append(dict(command=cmd.tolist(), measured=mean, seconds=len(samples)*DT, fallen=bool(fallen)))
    return dict(completed=len(absolute), count=len(rows), steady_mae=steady_errors(rows, "command"),
                full_frame_mae=np.mean(absolute, axis=0).tolist() if absolute else None, trials=rows)


def gait(controller):
    """Measure the lowest corner of each foot box above the flat ground at 50 Hz."""
    ids = [controller.model.geom("robot/" + side + "_foot_collision").id for side in ("left", "right")]
    half = controller.model.geom_size[ids]
    rows = []
    for cmd in ([.63, 0, 0], [0, .42, 0], [-.47, 0, 0], [.25, 0, 0], [0, 0, 0]):
        controller.reset()
        samples = []
        for i in range(round(5 / DT)):
            _, fallen = controller.step(cmd)
            if fallen:
                break
            if i >= round(2 / DT):
                data = controller.data
                vertical = np.abs(data.geom_xmat[ids, 6:9])
                samples.append(data.geom_xpos[ids, 2] - (vertical * half).sum(1))
        peaks = None if fallen else (np.maximum(0, np.max(samples, axis=0)) * 1000).tolist()
        rows.append(dict(command=cmd, fallen=bool(fallen), peak_clearance_mm=peaks))
    return rows


def benchmark(package, count, seed):
    controller = Controller(package)
    sequence = drive_sequence(controller)
    cases = evaluate(controller, 5)
    result = dict(sequence=sequence, cases=cases, gait=gait(controller), seed=seed,
                  model_sha256=json.loads((package / "contract.json").read_text())["policy_onnx_sha256"])
    summary = {}
    for name, rows, field in (("sequence", sequence, "command"), ("cases", cases, "target")):
        passed = not any(r["fallen"] for r in rows)
        summary[name] = dict(completed=passed, steady_mae=steady_errors(rows, field) if passed else None)
    if count:
        rng = np.random.default_rng(seed)
        bounds = {"opensprite": COMMAND_RANGES["opensprite"], "training": (-np.array(CMD_LIMIT), CMD_LIMIT)}
        for name, (low, high) in bounds.items():
            stats = trials(controller, rng.uniform(low, high, (count, 3)))
            result[name] = stats.pop("trials")
            summary[name] = stats
    result["summary"] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--count", type=int, default=64, help="Independent trials per envelope")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.count < 0:
        parser.error("Expected nonnegative trial count")
    result = benchmark(args.package, args.count, args.seed)
    path = args.out or args.package / "benchmark.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
