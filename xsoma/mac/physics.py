"""NablaEngine forest physics on Metal, with XSoma's original JAX task on CPU."""

import os
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import jax
import numpy as np
from nablaengine.metal import ffi
from nablaengine.metal.engine import MetalEngine

from .build import prepare
from .. import task
from ..sim import NbData, Sim


class MetalSim(Sim):
    """Use the low-level buffers because mlx_ffi.forward rejects terrain in 1.0.5."""

    def _init_nabla(self):
        if version("nablaengine") != "1.0.5":
            raise RuntimeError("This Metal adapter requires nablaengine==1.0.5")
        if os.environ.get("DK_ENGINE", "forest") != "forest":
            raise ValueError("XSoma on Metal requires DK_ENGINE=forest")
        # Compile the corrected source at runtime even with Xcode installed.
        os.environ["DK_METAL_RUNTIME"] = "1"
        self.cfg = replace(self.cfg, nabla_nconmax=48, nabla_njmax=256)
        # Forest always includes forces. Requesting the terrain element ID
        # as well would exceed the 12-word contact stride in engine.swift.
        super()._init_nabla(ffi, contact_forces=False)
        if self.nb_info["con_words"] != 12:
            raise RuntimeError("Expected the forest engine's 12-word contact table")
        # set_terrain selects a different compiled library from init's artifact.
        if self.nb_m.neq:
            raise ValueError("The Metal adapter only supports G1 without equality constraints")
        directory = ffi._STATE["dir"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "xsoma.metal"
            prepare(directory, path)
            self.engine = MetalEngine(path, directory, self.N, nsub=1)
        self.lock = Lock()

    def physics_nabla(self, world, data, target, kp, kd):
        spec = jax.ShapeDtypeStruct
        shapes = (jax.tree.map(lambda a: spec(a.shape, a.dtype), data),
                  spec((self.N, len(self.collider_geoms), 3), np.float32), spec((), np.float32))
        return jax.pure_callback(self._advance, shapes, data, target, kp, kd,
                                 world.geom_friction[:, 0, 0], self._nabla_com(world))

    def _advance(self, *args):
        # Concurrent JAX executions must not share a partially written buffer.
        with self.lock:
            return self._substeps(*args)

    def _substeps(self, data, target, kp, kd, mu, com):
        e = self.engine
        state = e.state(0)
        state["qpos"][:], state["qvel"][:], state["warm"][:] = data
        state["bam"][:] = 0
        e.fric[:], e.com[:] = mu, com
        desired = task.DEFAULT_Q + task.ACTION_SCALE * np.asarray(target)
        kp, kd = np.asarray(kp) * task.KP, np.asarray(kd) * task.KD
        for i in range(task.DECIMATION):
            tau = kp * (desired - state["qpos"][:, 7:]) - kd * state["qvel"][:, 6:]
            np.clip(tau, -task.EFFORT, task.EFFORT, out=e.ctrl[0])
            e.forward(iterations=self.cfg.iterations)
            result = e.state(1)
            if i + 1 < task.DECIMATION:
                for k in ("qpos", "qvel", "warm"):
                    state[k][:] = result[k]

        pair = e.con[:, :, 0].astype(np.int32)
        rows, cols = np.nonzero(pair >= 0)
        slot = self.nb_pair_slot[pair[rows, cols]]
        keep = slot >= 0
        forces = np.zeros((self.N, len(self.collider_geoms), 3), np.float32)
        np.add.at(forces, (rows[keep], slot[keep]), e.con[rows[keep], cols[keep], 8:11])
        out = NbData(*(result[k].copy() for k in ("qpos", "qvel", "warm")))
        return out, forces, np.float32(rows.size / pair.size)
