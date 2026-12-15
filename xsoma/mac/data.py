"""Prepare replay samples and gait contexts with the reference CPU task."""

import jax
import jax.numpy as jnp

from .. import buffer, lean, nets, task
from ..sim import unflatten


def initial(sim, heights, qpos, qvel):
    state = unflatten(qpos, qvel)
    view = sim.view_state(state, heights)
    inv = nets.invariant_features(state, view.height)
    features = jnp.concatenate((inv[:, :13], view.soles, task.projected_gravity(state[1])), -1)
    return lean.pack_state(state), features


def window(xs, buf, heights, key):
    c = xs.cfg
    w = buffer.sample_windows(buf, key, c.wm_batch, c.wm_window)
    start = initial(xs.sim, heights, w["s_qpos"][:, 0], w["s_qvel"][:, 0])
    truth = lean.pack_state(unflatten(w["s1_qpos"], w["s1_qvel"]))
    return (*start, w["target"].swapaxes(0, 1), w["xi"][:, 0], truth, w["mask"])


def rollout(xs, buf, heights, key):
    c = xs.cfg
    h, b = c.horizon, c.pi_batch
    ks, kc, kn = jax.random.split(key, 3)
    w = xs.sample_starts(buf, ks)
    start = initial(xs.sim, heights, w["s_qpos"], w["s_qvel"])
    cmd, freq = task.sample_commands(kc, b)
    t = w["t"][None] + jnp.arange(h)[:, None]
    after = (t // task.RESAMPLE) > (w["t"][None] // task.RESAMPLE)
    cmds = jnp.where(after[..., None], cmd, w["cmd"])
    freqs = jnp.where(after, freq, w["freq"])
    phases = jax.vmap(task.gait_phase, in_axes=(0, 0, None, 0))(t[1:], freqs[:-1], w["offset"], cmds[:-1])
    phases = jnp.concatenate((w["phase"][None], phases), 0)
    noise = jax.random.uniform(kn, (h, b, 2 * task.J), minval=-1., maxval=1.)
    ctx = jnp.concatenate((cmds, jnp.cos(phases), jnp.sin(phases), task.swing_height(phases),
                           noise[..., :task.J] * 0.01, noise[..., task.J:] * 0.1), -1)
    return (*start, w["a_last"], w["delay"][:, None], w["xi"], ctx)


def norms(xs, wb, scale):
    x, y = wb["in_norm"], wb["out_norm"]
    std = jnp.maximum(nets.rn_std(wb["inc_norm"], 1e-4), xs.err_floor)
    dims = jnp.array(xs.sim.heights.shape, jnp.float32) - 1
    constants = jnp.concatenate((nets.rn_std(y, 1e-4), y["mean"], scale[None], dims))
    return x["mean"], nets.rn_std(x), constants, std
