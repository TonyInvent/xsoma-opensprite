"""OpenSprite velocity tracking using the MacMimic control contract."""

import threading
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import task
from ..kin import Kinematics
from ..rot import quat_to_mat
from ..sim import NbData, Sim, _points
from ..train import XSoma
from . import assets, engine, terrain
from .assets import HISTORY, J, OBS_SCALE, Q0, actor_input, robot


class World(NamedTuple):
    heights: jax.Array
    xi: jax.Array


class State(NamedTuple):
    data: NbData
    world: World
    history: jax.Array
    cmd: jax.Array
    t: jax.Array
    scale: jax.Array
    avg_len: jax.Array
    key: jax.Array

    @property
    def obs(self):
        return actor_input(self.history, self.cmd, OBS_SCALE, jnp)


class Transition(NamedTuple):
    data: NbData
    action: jax.Array
    done: jax.Array
    diverged: jax.Array
    stats: dict


def commands(key, n):
    # Include single-axis requests and stops alongside mixed commands.
    km, kv = jax.random.split(key)
    mode = jax.random.randint(km, (n, 1), 0, 10)
    v = jax.random.uniform(kv, (n, 3), minval=-1., maxval=1.) * jnp.array(assets.CMD_LIMIT)
    return jnp.where((mode >= 5) | (mode == 2 + jnp.arange(3)), v, 0.)


def frame(data, prev):
    return jnp.concatenate((data.qpos[:, 7:] - Q0, data.qvel[:, 6:], prev,
                            data.qvel[:, 3:6], -quat_to_mat(data.qpos[:, 3:7])[:, 2]), -1)


class SpriteSim(Sim):
    robot_task = assets
    drift = (robot.DECIMATION + 1) / (2 * robot.DECIMATION)
    terrain = None
    heights = np.zeros((2, 2), np.float32)
    x0, hs = 0., 1.
    metadata = dict(robot="opensprite", actor_input="full_history", asset_revision=robot.source.ASSET_REVISION,
                    control_profile_sha256=robot.source.CONTROL_PROFILE_SHA256)

    def __init__(self, cfg):
        self.cfg, self.N = cfg, cfg.num_envs
        self.metadata = dict(self.metadata, terrain=cfg.terrain)
        if cfg.terrain == "mix":
            self.terrain = terrain.generate(cfg.seed)
            self.heights = self.terrain.heights_m.astype(np.float32)
            self.x0, self.hs = self.terrain.x0, self.terrain.cfg.horizontal_scale
            self.origins = self.terrain.origins.reshape(-1, 3).astype(np.float32)
            self.metadata.update(terrain_seed=cfg.seed, max_height_mm=dict(zip(terrain.KINDS, terrain.MAX_MM)),
                                 tile_counts=dict(zip(terrain.KINDS, terrain.COUNTS)))
        elif cfg.terrain != "plane":
            raise ValueError(f"Unknown OpenSprite terrain {cfg.terrain}")
        self.m = m = engine.model()
        self.reward_cfg = task.RewardCfg(tracking_lin_vel=3., tracking_ang_vel=1.5, alive=6.,
                                         action_rate=-0.35, pose=-0.6, feet_phase=0., close_feet_xy=0.,
                                         feet_ori=-0.6, ang_vel_xy=-0.4, orientation=-8.)
        feet = ["robot/" + name for name in robot.FEET]
        names = feet * 2 + ["robot/pelvis_link"]
        self.kin = Kinematics(m, names)
        soles = [m.geom("robot/" + side + "_foot_collision").id for side in ("left", "right")]
        self.sole_local, self.sole_frame, self.sole_radius = _points(m, soles, self.kin.out)
        # The runtime ends a rollout when the pelvis drops below 25 cm.
        self.coll_local = np.zeros((1, 3), np.float32)
        self.coll_radius, self.coll_frame = np.array([.25]), np.array([4])
        self.engine = engine.build(m, self.N, self.terrain)
        self.lock = threading.Lock()

    def advance(self, data, action, xi):
        with self.lock:
            e = self.engine
            s = e.state(0)
            s["qpos"][:], s["qvel"][:], s["warm"][:] = data
            e.fric[:] = np.asarray(xi)[:, 0]
            e.com[:] = np.asarray(xi)[:, 1:]
            e.ctrl[0][:] = Q0 + assets.ACTION_SCALE * np.asarray(action)
            e.forward(iterations=self.m.opt.iterations)
            return NbData(*(e.state(1)[k].copy() for k in ("qpos", "qvel", "warm")))

    def reset_data(self, key):
        kq, kv, kn = jax.random.split(key, 3)
        noisy = jax.random.bernoulli(kn, .75, (self.N, 1))
        q = jnp.broadcast_to(jnp.asarray(self.m.key_qpos[0], jnp.float32), (self.N, self.m.nq))
        if self.terrain is not None:
            tile = jax.random.randint(jax.random.fold_in(key, 1), (self.N,), 0, len(self.origins))
            q = q.at[:, :3].add(jnp.asarray(self.origins)[tile])
        q = q.at[:, 7:].add(noisy * jax.random.uniform(kq, (self.N, J), minval=-.04, maxval=.04))
        v = jnp.zeros((self.N, self.m.nv))
        v = v.at[:, :6].set(noisy * jax.random.uniform(kv, (self.N, 6), minval=-.3, maxval=.3))
        return NbData(q, v, jnp.zeros_like(v))

    def init(self, key):
        key, kx, kr, kc = jax.random.split(key, 4)
        xi = jax.random.uniform(kx, (self.N, 4), minval=-1., maxval=1.)
        xi = xi * jnp.array([.15, *[v[1] for v in robot.COM_RANGE]]) + jnp.array([1., 0., 0., 0.])
        world = World(jnp.array(self.heights), xi)
        data = self.reset_data(kr)
        first = frame(data, jnp.zeros((self.N, J)))
        return State(data, world, jnp.repeat(first[:, None], HISTORY, 1), commands(kc, self.N),
                     jnp.zeros(self.N, jnp.int32), jnp.array(1.), jnp.array(0.), key)

    def step(self, s, action):
        key, kr, kc = jax.random.split(s.key, 3)
        shapes = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), s.data)
        data = jax.pure_callback(self.advance, shapes, s.data, action, s.world.xi)
        q, v, _ = data
        R = quat_to_mat(q[:, 3:7])
        bad = ~(jnp.isfinite(q).all(-1) & (jnp.abs(v) < 1000).all(-1))
        t = s.t + 1
        height = q[:, 2] - self.height(s.world.heights, q[:, 0], q[:, 1])
        done = bad | (height < .25) | (R[:, 2, 2] < .3) | (t >= 1000)
        if self.terrain is not None:
            # Reset on entering the flat border, well before the physical field ends.
            extent = self.terrain.cfg.tile * np.array(self.terrain.types.shape, np.float32)
            done |= ((q[:, :2] < 0) | (q[:, :2] >= extent)).any(-1)
        next_data = jax.tree.map(lambda new, old: jnp.where(done[:, None], new, old), self.reset_data(kr), data)
        first = frame(next_data, jnp.where(done[:, None], 0., action))
        hist = jnp.concatenate((s.history[:, 1:], first[:, None]), 1)
        hist = jnp.where(done[:, None, None], first[:, None], hist)
        cmd = jnp.where((done | (t % 125 == 0))[:, None], commands(kc, self.N), s.cmd)
        vel = jnp.einsum("nji,nj->ni", R, v[:, :3])
        track = jnp.exp(-4 * jnp.sum((vel[:, :2] - s.cmd[:, :2])**2, -1))
        avg = .97 * s.avg_len + .03 * t.mean()
        state = State(next_data, s.world, hist, cmd, jnp.where(done, 0, t), s.scale, avg, key)
        return state, Transition(data, action, done, bad, dict(reward=track.mean(), avg_len=avg))


class SpriteXSoma(XSoma):
    def record(self, s, s1, tr):
        return dict(s_qpos=s.data.qpos, s_qvel=s.data.qvel, s1_qpos=tr.data.qpos, s1_qvel=tr.data.qvel,
                    target=tr.action, xi=s.world.xi, history=s.history, cmd=s.cmd,
                    done=tr.done.astype(jnp.float32)), tr.stats
