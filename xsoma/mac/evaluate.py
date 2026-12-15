"""Evaluate XSoma checkpoints in the CPU MuJoCo batch simulator."""

import argparse
import json
import os
from pathlib import Path

import jax
import mujoco
import numpy as np
from mujoco.batch import Batch

from .. import evaluate, scene, task
from ..sim import WORLD_FIELDS, NbData, Sim, SimCfg


class BatchSim(Sim):
    """The reference task with native MuJoCo replacing Warp for independent evaluation."""

    def _init_backend(self):
        self.mx = self.dx = None
        # The accelerometer requests the post-constraint pass that fills
        # cfrc_ext (world-frame forces on each body, summed over contacts).
        model = scene.build(self.cfg.foot, self.terrain, sensors=True)
        self.batch = Batch(model, self.N, nthread=min(os.cpu_count() or 1, self.N))
        self.ids = model.geom_bodyid[self.collider_geoms]
        self.forces = self.batch.bind("cfrc_ext")
        self.fields = [self.batch.expand(k) for k in WORLD_FIELDS]
        self.world_ready = False

    def physics_term(self, world, data, target, kp, kd):
        shapes = (jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), data),
                  jax.ShapeDtypeStruct((self.N,), np.bool_))
        data, terminated = jax.pure_callback(self._advance, shapes, data, target, kp, kd,
                                             *(getattr(world, k) for k in WORLD_FIELDS))
        return data, terminated, np.float32(0.)

    def _advance(self, data, target, kp, kd, *fields):
        b = self.batch
        if not self.world_ready or any(not np.array_equal(a, x) for a, x in zip(self.fields, fields)):
            for a, x in zip(self.fields, fields):
                a[:] = x
            self.batch.set_const()
            self.world_ready = True
        b.qpos[:], b.qvel[:], b.qacc_warmstart[:] = data
        desired = task.DEFAULT_Q + task.ACTION_SCALE * np.asarray(target)
        kp, kd = np.asarray(kp) * task.KP, np.asarray(kd) * task.KD
        for _ in range(task.DECIMATION):
            tau = kp * (desired - b.qpos[:, 7:]) - kd * b.qvel[:, 6:]
            np.clip(tau, -task.EFFORT, task.EFFORT, out=b.ctrl)
            b.step()
        forces = self.forces[:, self.ids, 3:]
        terminated = (np.linalg.norm(forces, axis=-1) > task.CONTACT_FORCE).any(-1)
        return NbData(*(x.astype(np.float32) for x in (b.qpos, b.qvel, b.qacc_warmstart))), terminated


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--which", choices=("avg", "live"), default="avg")
    args = p.parse_args()
    jobs = []
    for path in args.paths:
        if path.is_dir():
            jobs.extend((*job, None) for job in evaluate.checkpoints(str(path)))
        else:
            meta = json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {}
            jobs.append((str(path), meta.get("wall_s"), meta.get("env_steps"), None))
    if not jobs or args.n < 1:
        p.error("Provide a checkpoint or run directory and at least one environment")
    sim = BatchSim(SimCfg(num_envs=args.n, terrain_scale=0.5, preset="fast_sac", physics="mujoco_cpu",
                          sole_friction=False))
    for rec in evaluate.run_all(sim, jobs, args.seed, args.which):
        print(json.dumps(dict(rec, physics="mujoco_cpu", seed=args.seed, which=args.which)), flush=True)


if __name__ == "__main__":
    main()
