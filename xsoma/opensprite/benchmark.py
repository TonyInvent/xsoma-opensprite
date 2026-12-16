"""Run MacMimic's OpenSprite simulation and independent velocity trials on an ONNX package."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from . import terrain
from .assets import CMD_LIMIT, DT
from opensprite_control import Controller, drive_sequence, evaluate
from supermimic_mlx.command_ranges import COMMAND_RANGES


def steady_errors(rows, field):
    completed = [r for r in rows if not r["fallen"]]
    if not completed:
        return None
    errors = [np.asarray(r["measured"]) - r[field] for r in completed]
    return np.mean(np.abs(errors), axis=0).tolist()


def trials(controller, commands, origins=None):
    rows, absolute = [], []
    if origins is not None:
        ground = controller.model.geom("terrain").id
        feet = [controller.model.geom("robot/" + side + "_foot_collision").id for side in ("left", "right")]
        down = np.array([0., 0., -1.])
    for index, cmd in enumerate(commands):
        controller.reset()
        if origins is not None:
            controller.data.qpos[:2] = origins[index, :2]
            mujoco.mj_forward(controller.model, controller.data)
            peak = 0.
        samples = []
        for _ in range(round(5 / DT)):
            measured, fallen = controller.step(cmd)
            samples.append(measured)
            if fallen:
                break
            if origins is not None:
                for foot in feet:
                    point = controller.data.geom_xpos[foot].copy()
                    point[2] = 1.
                    distance = mujoco.mj_rayHfield(controller.model, controller.data, ground, point, down)
                    if distance < 0:
                        raise ValueError("Foot left terrain map")
                    peak = max(peak, abs(1. - distance))
        mean = None
        if not fallen:
            mean = np.mean(samples[-round(2 / DT):], axis=0).tolist()
            absolute.append(np.abs(np.asarray(samples) - cmd).mean(0))
        rows.append(dict(command=cmd.tolist(), measured=mean, seconds=len(samples)*DT, fallen=bool(fallen)))
        if origins is not None:
            rows[-1].update(origin=origins[index].tolist(), peak_ground_mm=peak * 1000)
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


def mixed_benchmark(package, count, seed):
    """Repeat identical moving commands on each terrain type, using held-out tiles."""
    field = terrain.generate(seed)
    controller = Controller(package)
    controller.model = terrain.replay_model(field)
    controller.data = mujoco.MjData(controller.model)
    controller.root = controller.model.body("robot/pelvis_link").id
    rng = np.random.default_rng(seed)
    low, high = COMMAND_RANGES["opensprite"]
    commands = []
    while len(commands) < count:
        cmd = rng.uniform(low, high)
        if np.linalg.norm(cmd[:2]) >= .2:
            commands.append(cmd)
    result = dict(seed=seed, summary={},
                  model_sha256=json.loads((package / "contract.json").read_text())["policy_onnx_sha256"])
    for kind, name in enumerate(terrain.KINDS):
        origins = field.origins[field.types == kind]
        stats = trials(controller, commands, origins[np.arange(count) % len(origins)])
        result[name] = stats.pop("trials")
        stats["ground_over_1mm"] = sum(row["peak_ground_mm"] > 1 for row in result[name])
        result["summary"][name] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--terrain", choices=("plane", "mix"), default="plane")
    parser.add_argument("--count", type=int, default=64, help="Trials per envelope or terrain type")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.count < 0:
        parser.error("Expected nonnegative trial count")
    if args.terrain == "mix" and not args.count:
        parser.error("Mixed terrain needs at least one trial per type")
    run = mixed_benchmark if args.terrain == "mix" else benchmark
    result = run(args.package, args.count, args.seed)
    path = args.out or args.package / ("mixed.json" if args.terrain == "mix" else "benchmark.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
