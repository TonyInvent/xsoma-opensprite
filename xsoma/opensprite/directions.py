"""Replay the featured 37-second command sequence in CPU MuJoCo without rendering."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from . import terrain
from .assets import DT
from opensprite_control import Controller


def smooth(u):
    u = min(1., u)
    return u * u * (3. - 2. * u)


def replay(package, sequence):
    controller = Controller(package)
    model = controller.model = terrain.replay_model(terrain.generate(sequence["terrain_seed"]))
    controller.root = model.body("robot/pelvis_link").id
    data = controller.data = mujoco.MjData(model)
    controller.reset()
    data.qpos[:2] = sequence["initial_xy"]
    data.qpos[3:7] = sequence["initial_quaternion_wxyz"]
    mujoco.mj_forward(model, data)
    controller.history[:] = controller.observation()

    ramp = round(sequence["ramp_seconds"] / DT)
    previous = np.zeros(3)
    print("Action                 Forward    Lateral    Yaw rate")
    for phase in sequence["phases"]:
        target = np.array(phase["target"], float)
        frames = round(phase["duration_s"] / DT)
        brake = phase["brake_at_end"]
        samples = []
        for i in range(frames):
            cmd = previous + (target - previous) * smooth((i + 1) / ramp)
            if brake:
                cmd *= smooth((frames - i - 1) / (ramp - 1))
            measured, fallen = controller.step(cmd)
            if fallen:
                raise RuntimeError(f"Fall at {data.time:.2f} s during {phase['action']}")
            samples.append(measured)
        previous = cmd
        start = min(round(1 / DT), frames // 2)
        end = frames - ramp if brake else frames
        vx, vy, yaw = np.mean(samples[start:end], axis=0)
        print(f"{phase['action']:<20} {vx:+9.3f}  {vy:+9.3f}  {yaw:+9.3f}")
    print(f"Completed {data.time:.2f} s without resets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[2] / "results/opensprite/mix/directions.json"
    replay(args.package, json.loads(path.read_text()))
