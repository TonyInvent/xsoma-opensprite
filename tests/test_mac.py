"""Apple silicon integration checks. Run with the Mac requirements installed."""

import sys

import pytest

if sys.platform != "darwin":
    pytest.skip("Apple silicon required", allow_module_level=True)

import jax
import jax.numpy as jnp
import mlx.core as mx
import numpy as np

from xsoma import lean
from xsoma.mac import tail
from xsoma.mac.physics import MetalSim
from xsoma.train import Config, XSoma


@pytest.fixture(scope="module")
def xs():
    model = XSoma(Config(num_envs=64, physics="nabla", jax_cache=""), sim_class=MetalSim)
    yield model
    model.sim.engine.close()


def test_physics(xs):
    sim = xs.sim
    s = jax.jit(sim.init)(jax.random.key(0))
    step = jax.jit(sim.step)
    falls = 0
    for _ in range(80):
        s, tr = step(s, s.a_last)
        falls += int(tr.terminated.sum())
        assert not tr.diverged.any()
    assert falls > 0
    assert s.data.qpos[:, 2].mean() > 0.3


def test_tail_matches_jax(xs):
    # Partial last group, mixed terrain, nonzero velocities and gradients.
    ref = lean.Lean(xs)
    kernel = tail.make(xs)
    rng = np.random.default_rng(42)
    rand = lambda *shape: rng.normal(size=shape).astype(np.float32)
    n = 35
    state = rand(n, 76) * 0.25
    state[:, :3] = xs.sim.terrain.origins.reshape(-1, 3)[:n] + [0.01, 0.02, 0.79]
    state[:, 3:12] = np.eye(3).ravel()
    x = (state, rand(n, 70), rand(n, 29), rand(n, 29))
    ctx = rand(n, 67) * 0.1
    tab = ref.table(jnp.array(xs.sim.heights))
    std, mean = rand(70) * 0.01, rand(70) * 0.01
    c = np.r_[std, mean, 0.5, tab.shape[:2]].astype(np.float32)
    fn = lambda *args: ref.tail_raw(*args, ctx, tab, 0.5, std, mean)
    expected, pullback = jax.vjp(fn, *map(jnp.array, x))
    cot = [rand(*a.shape) for a in expected]
    out, grad = mx.vjp(lambda *args: kernel(*args, mx.array(ctx), mx.array(c)),
                       list(map(mx.array, x)), list(map(mx.array, cot)))
    for a, b in zip(out, expected, strict=True):
        np.testing.assert_allclose(np.asarray(a), b, atol=3e-5)
    for a, b in zip(grad, pullback(tuple(cot)), strict=True):
        np.testing.assert_allclose(np.asarray(a), b, atol=3e-4, rtol=2e-4)


def test_training_and_checkpoint(tmp_path):
    import json
    from argparse import Namespace

    from xsoma.evaluate import checkpoints, load_policy
    from xsoma.mac.train import train

    train(Namespace(log_dir=tmp_path, envs=64, wm_batch=64, pi_batch=32, horizon=4, warmup=2,
                    seed=0, iters=4, log_every=2))
    first, final = checkpoints(str(tmp_path))
    assert final[2] == (4 + 16) * 64
    meta = json.loads((tmp_path / "ckpt/000004.json").read_text())
    assert meta["policy_updates"] > 0
    assert np.isfinite(meta["imagined_return"])
    pi = load_policy(final[0])
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(pi))
    assert not np.array_equal(pi[0]["w"], load_policy(first[0])[0]["w"])


def test_cpu_evaluation_detects_falls():
    from xsoma.mac.evaluate import BatchSim
    from xsoma.sim import SimCfg

    sim = BatchSim(SimCfg(num_envs=16, physics="mujoco_cpu", terrain_scale=0.5, sole_friction=False))
    s = jax.jit(sim.init)(jax.random.key(1))
    step = jax.jit(sim.step)
    fallen = np.zeros(sim.N, bool)
    for _ in range(100):
        s, tr = step(s, s.a_last)
        fallen |= np.asarray(tr.terminated)
    assert fallen.any()
