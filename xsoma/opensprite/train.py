"""Train a velocity actor from scratch for MacMimic's 10-frame OpenSprite runtime."""

import argparse
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import mlx.core as mx
import numpy as np

from .. import buffer, sym
from ..mac import data, train
from ..mac.learner import Learner, mlp
from .assets import CMD_SCALE, DT, HISTORY, J, OBS_SCALE, actor_input, robot
from .sim import SpriteSim, SpriteXSoma, commands


def pitch_indices(joint):
    return tuple(robot.JOINT_NAMES.index(f"{side}_{joint}_joint") for side in ("left", "right"))


HIP_L, HIP_R = pitch_indices("hip_pitch")
KNEE_L, KNEE_R = pitch_indices("knee")
ARM_L, ARM_R = pitch_indices("shoulder_pitch")


def swing_cost(q, vx):
    """Match shoulder pitch to the opposite leg during fore-aft travel."""
    # Hip, knee and shoulder axes reverse on the right. The sum of the two
    # joint readings therefore measures a difference in physical pitch.
    stride = .5 * (q[:, HIP_L] + q[:, HIP_R]) + .25 * (q[:, KNEE_L] + q[:, KNEE_R])
    blend = mx.minimum(1., mx.abs(vx) / .4)
    # Treat the legs as the reference so shorter steps cannot reduce this loss.
    target = mx.stop_gradient(-.37 * blend * mx.tanh(6. * stride))
    return 14. * ((q[:, ARM_L] - target)**2 + (q[:, ARM_R] - target)**2)


def symmetry(xs):
    names = list(robot.JOINT_NAMES)
    perm = np.array([names.index(sym._partner(name)) for name in names])
    # Mirroring a pseudovector reverses x/z. Several right-side hinges
    # also reverse their MJCF axes relative to the left side.
    axes = xs.sim.m.jnt_axis[1:]
    sign = np.sum(axes * axes[perm] * [-1., 1., -1.], axis=1).astype(np.float32)
    assert np.allclose(np.abs(sign), 1.)
    joints = perm, sign
    frame = sym.cat(joints, joints, joints, sym._id(3, -sym.M3), sym._id(3, sym.M3))
    obs = sym.cat(*([frame] * HISTORY), sym._id(3, [1., -1., -1.]))
    return {"pi": [obs, *[sym.swap(int(w)) for w in xs.cfg.pi_hidden.split(",")], joints]}


def rollout(xs, buf, heights, key):
    b = xs.cfg.pi_batch
    ks, kf, kc = jax.random.split(key, 3)
    w = buffer.sample_starts(buf, ks, b)
    start = data.initial(xs.sim, heights, w["s_qpos"], w["s_qvel"])
    cmd = jnp.where(jax.random.uniform(kf, (b, 1)) < xs.cfg.cmd_fresh, commands(kc, b), w["cmd"])
    return (*start, w["history"], w["xi"], cmd)


class SpriteLearner(Learner):
    def __init__(self, xs):
        super().__init__(xs)
        xs.sim.metadata["arm_swing"] = self.c.arm_swing
        self.obs_scale = mx.array(OBS_SCALE)
        self.cmd_scale = mx.array(CMD_SCALE)

    def policy_loss(self, pi, wm, batch, norms):
        s, f, hist, xi, cmd = batch
        prev = hist[:, -1, 2*J:3*J]
        ctx = mx.concatenate((cmd, mx.zeros((s.shape[0], 6 + 2*J))), -1)
        weight = mx.ones((s.shape[0],))
        total = mx.zeros_like(weight)
        if self.c.clearance:
            moving = mx.minimum(1., 10. * mx.sum((cmd * self.cmd_scale)**2, -1))
        for _ in range(self.c.horizon):
            obs = actor_input(hist, cmd, self.obs_scale, mx)
            a = mlp(pi, obs, True)
            y = self.predict(wm, s, f, a, xi, norms)
            s, f, r, done = self.tail(s, y, a, prev, ctx, norms[2])
            lin = mx.sum((cmd[:, :2] - f[:, 7:9])**2, -1)
            ang = (cmd[:, 2] - f[:, 12])**2
            cost = 1.5 * (mx.sqrt(1 + 4*lin) - 1) + 0.5 * (mx.sqrt(1 + 4*ang) - 1)
            cost += 100 * (f[:, 0] - 0.45)**2
            if self.c.arm_swing:
                cost += swing_cost(s[:, 18:18+J], cmd[:, 0])
            if self.c.clearance:
                # Favor a distinct swing foot without adding a phase input to the actor.
                soles = f[:, 13:-3].reshape(-1, 2, 4).mean(2)
                lift = mx.abs(soles[:, 0] - soles[:, 1])
                cost -= moving * 0.45 * mx.tanh(lift / .018)
            total = total + weight * (r - DT * cost)
            weight = weight * self.c.gamma * (1 - done)
            frame = mx.concatenate((s[:, 18:18+J] - self.q0, s[:, 18+J:], a, f[:, 10:13], f[:, -3:]), -1)
            hist = mx.concatenate((hist[:, 1:], frame[:, None]), 1)
            prev = a
        return -total.mean()


def configure(args):
    c = train.config(args)
    c.clearance = args.clearance
    c.arm_swing = args.arm_swing
    c.terrain = args.terrain
    c.action_noise = 0.18
    c.pi_lr, c.wm_lr = 0.003, 0.004
    c.wm_hidden = "384,384"
    c.pi_hidden = "512,256,128"
    c.term_tau = 0.025
    c.buffer_steps = 48
    return c


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log-dir", type=Path, default=Path("runs") / time.strftime("sprite-%Y%m%d-%H%M%S"))
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=49)
    p.add_argument("--terrain", choices=("mix", "plane"), default="mix")
    p.add_argument("--arm-swing", action="store_true", help="Train reciprocal shoulder swing from leg motion")
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--wm-batch", type=int, default=1024)
    p.add_argument("--pi-batch", type=int, default=384)
    p.add_argument("--horizon", type=int, default=40)
    p.add_argument("--warmup", type=int, default=24)
    p.add_argument("--clearance", action=argparse.BooleanOptionalAction, default=True, help="Reward lifting one foot during motion")
    args = p.parse_args()
    if min(args.envs, args.wm_batch, args.pi_batch, args.iters, args.log_every, args.horizon) < 1:
        p.error("Expected positive batch sizes, steps and log interval")
    if args.horizon > 500 or not 0 <= args.warmup < args.iters:
        p.error("Expected horizon <= 500 and 0 <= warmup < iters")
    train.train(args, trainer=SpriteXSoma, simulator=SpriteSim, configure=configure,
                symmetry=symmetry, rollout=rollout, learner_class=SpriteLearner, tie_until=100)


if __name__ == "__main__":
    main()
