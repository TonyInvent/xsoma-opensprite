"""MLX world model, differentiable policy rollouts and MuonAdam updates."""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from .. import optim, sym, task
from . import tail


def mlp(layers, x, policy=False):
    for i, layer in enumerate(layers):
        x = (x.astype(mx.bfloat16) @ layer["w"].astype(mx.bfloat16)).astype(mx.float32) + layer["b"]
        if i == len(layers) - 1:
            return x
        if "rms_g" in layer:
            x = mx.fast.rms_norm(x, layer["rms_g"], 1e-6 if policy else 1e-5)
        x = nn.elu(x) if policy else nn.silu(x)


def state_error(pred, truth):
    """Express displacement and velocity errors in the true heading and pelvis frames."""
    shape = truth.shape[:-1] + (3, 3)
    r = truth[..., 3:12].reshape(shape)
    diff = pred - truth
    x, y = r[..., 0, 0], r[..., 1, 0]
    length = mx.sqrt(x*x + y*y + 1e-9)
    dx, dy = diff[..., 0], diff[..., 1]
    dp = mx.stack(((x*dx + y*dy)/length, (x*dy - y*dx)/length, diff[..., 2]), -1)
    dv = (diff[..., 12:18].reshape(*shape[:-2], 2, 3) @ r).reshape(diff[..., 12:18].shape)
    rel = r.swapaxes(-1, -2) @ pred[..., 3:12].reshape(shape)
    skew = rel - rel.swapaxes(-1, -2)
    v = mx.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), -1) * 0.5
    sin = mx.sqrt(mx.sum(v*v, axis=-1) + 1e-12)
    cos = (rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2] - 1) * 0.5
    rot = v * (mx.arctan2(sin, cos) / sin)[..., None]
    return mx.concatenate((dp, rot, dv, diff[..., 18:]), -1)


def newton_schulz(g):
    a, b, c = optim.NS_COEFFS
    tall = g.shape[0] > g.shape[1]
    x = ((g.T if tall else g) / mx.maximum(mx.linalg.norm(g), 1e-7)).astype(mx.bfloat16)
    for _ in range(5):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return (x.T if tall else x).astype(mx.float32)


def update(params, grads, opt, mask, lr, beta2, momentum, gate=None):
    norm = mx.sqrt(sum(mx.sum(g*g) for _, g in tree_flatten(grads)))
    clip = mx.minimum(1., 1. / (norm + 1e-6))
    t = opt["t"] + 1
    beta1 = 0.9
    rate = lr / (1 - beta1**t)
    correction = mx.sqrt(1 - beta2**t)
    layers, leaves = [], []
    for p, g, state, use_muon in zip(params, grads, opt["leaves"], mask, strict=True):
        layer, leaf = {}, {}
        for k, w in p.items():
            grad, old = g[k] * clip, state[k]
            if use_muon[k]:
                buf = momentum * old["buf"] + (1 - momentum) * grad
                step = newton_schulz(grad + momentum * (buf - grad))
                layer[k] = w - lr * (0.2 * max(w.shape)**0.5) * step
                leaf[k] = {"buf": buf}
            else:
                m = beta1 * old["m"] + (1 - beta1) * grad
                v = beta2 * old["v"] + (1 - beta2) * grad * grad
                layer[k] = w - rate * m / (mx.sqrt(v) / correction + 1e-8)
                leaf[k] = {"m": m, "v": v}
        layers.append(layer)
        leaves.append(leaf)
    new = (layers, {"leaves": leaves, "t": t})
    if gate is None:
        return (*new, norm)
    ok = mx.isfinite(norm) & ((gate <= 0) | (norm < 10 * gate))
    safe = tree_map(lambda x, y: mx.where(ok, x, y), new, (params, opt))
    gate = mx.where(ok, mx.where(gate <= 0, norm, 0.98 * gate + 0.02 * norm), 1.01 * gate)
    return (*safe, gate, norm, ok)


class Learner:
    def __init__(self, xs):
        self.xs = xs
        self.c = xs.cfg
        self.q0 = mx.array(xs.robot.DEFAULT_Q)
        self.tail = tail.make(xs)
        self.fit = mx.compile(self._fit)
        self.improve = mx.compile(self._improve)

    def predict(self, wm, s, f, applied, xi, norms):
        mu, sigma = norms[:2]
        error = self.q0 + self.xs.robot.ACTION_SCALE * applied - s[:, 18:18+self.xs.J]
        x = mx.concatenate((f[:, :13], s[:, 18:], f[:, 13:-3], error, xi), -1)
        return mlp(wm, (x - mu) / sigma)

    def wm_loss(self, wm, batch, norms):
        s, f, targets, xi, truth, mask = batch
        ctx = mx.zeros((s.shape[0], 9 + 2 * self.xs.J))
        predicted = []
        for i in range(self.c.wm_window):
            a = targets[i]
            y = self.predict(wm, s, f, a, xi, norms)
            s, f, _, _ = self.tail(s, y, a, a, ctx, norms[2])
            predicted.append(s)
        error = state_error(mx.stack(predicted, 1), truth) / norms[3]
        return (mx.mean(error**2, -1) * mask).sum(1).mean()

    def _fit(self, wm, opt, batch, norms, lr):
        loss, grad = mx.value_and_grad(self.wm_loss)(wm, batch, norms)
        wm, opt, gn = update(wm, grad, opt, self.xs.wm_mask["net"], lr, self.c.wm_b2, 0.95)
        return wm, opt, loss / self.c.wm_window, gn

    def policy_loss(self, pi, wm, batch, norms):
        s, f, prev, delay, xi, context = batch
        constants = norms[2]
        cur, reward = self.xs.sim.curriculum_cfg, self.xs.sim.reward_cfg
        gain = self.c.track_dense * task.DT * (cur.max - constants[-3]) / (cur.max - cur.initial)
        weight = mx.ones((s.shape[0],))
        total = mx.zeros_like(weight)
        for i in range(self.c.horizon):
            cx = context[i]
            obs = mx.concatenate((prev, 0.25 * f[:, 10:13], cx[:, 2:3], cx[:, :2], cx[:, 3:5],
                                  s[:, 18:47] - self.q0 + cx[:, 9:38], 0.05 * (s[:, 47:] + cx[:, 38:]),
                                  f[:, -3:], cx[:, 5:7]), -1)
            a = mlp(pi, mx.clip(obs, -task.OBS_CLIP, task.OBS_CLIP), True)
            applied = mx.clip(mx.where(delay == 0, a, prev), -task.ACTION_CLIP, task.ACTION_CLIP)
            y = self.predict(wm, s, f, applied, xi, norms)
            s, f, r, done = self.tail(s, y, a, prev, cx, constants)
            lin = mx.sum((cx[:, :2] - f[:, 7:9])**2, -1)
            ang = (cx[:, 2] - f[:, 12])**2
            dense = reward.tracking_lin_vel * (mx.sqrt(1 + 4 * lin) - 1)
            dense += reward.tracking_ang_vel * (mx.sqrt(1 + 4 * ang) - 1)
            total = total + weight * (r - gain * dense)
            weight = weight * self.c.gamma * (1 - done)
            prev = a
        return -total.mean()

    def _improve(self, pi, opt, avg, gate, wm, batch, norms, lr, tie):
        loss, grad = mx.value_and_grad(self.policy_loss)(pi, wm, batch, norms)
        maps = self.xs.sym["pi"]
        for i, layer in enumerate(grad):
            for k, g in layer.items():
                mirror = sym._mirror(g, maps[i], maps[i+1], mx)
                layer[k] = mx.where(tie, 0.5 * (g + mirror), g)
        pi, opt, gate, norm, ok = update(pi, grad, opt, self.xs.pi_mask, lr, self.c.pi_b2, self.c.pi_mom, gate)
        decay = mx.where(opt["t"] <= 1, 0., self.c.pi_ema)
        avg = tree_map(lambda a, p: mx.where(ok, decay * a + (1 - decay) * p, a), avg, pi)
        return pi, opt, avg, gate, -loss, norm, ok
