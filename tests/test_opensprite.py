"""OpenSprite integration checks against the MacMimic scene on Apple silicon."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

root = Path(os.environ.get("MACMIMIC_ROOT", "~/mac_mimic")).expanduser()
if sys.platform != "darwin" or not (root / "src/supermimic_mlx/robots/opensprite.py").exists():
    pytest.skip("Requires Apple silicon and MacMimic", allow_module_level=True)

import jax
import jax.numpy as jnp
import mlx.core as mx
import mujoco
import numpy as np

from xsoma.opensprite import terrain, train
from xsoma.opensprite.assets import ACTOR_DIM, FRAME, HISTORY, J, OBS_SCALE, Q0, actor_input, robot, scene
from xsoma.opensprite.sim import SpriteSim, frame
from xsoma.sim import NbData, SimCfg
from xsoma.terrain import height


@pytest.fixture(scope="module")
def sim():
    sim = SpriteSim(SimCfg(num_envs=32, terrain="plane"))
    yield sim
    sim.engine.close()


def test_sprite_heightfield():
    field = terrain.generate(91)
    np.testing.assert_array_equal(field.heights, terrain.generate(91).heights)
    assert not np.array_equal(field.heights, terrain.generate(92).heights)
    np.testing.assert_array_equal(np.bincount(field.types.ravel()), [8, 6, 4, 2])
    windows = np.lib.stride_tricks.sliding_window_view(field.heights, (3, 3))
    assert np.ptp(windows, axis=(-2, -1)).max() <= 12
    for (i, j), kind in np.ndenumerate(field.types):
        x, y = np.rint((field.origins[i, j, :2] - field.x0) / field.cfg.horizontal_scale).astype(int)
        assert not field.heights[x-2:x+3, y-2:y+3].any()
        assert np.abs(field.heights[x-40:x+40, y-40:y+40]).max() == (0, 3, 6, 12)[kind]

    # Compare the reward surface with independent MuJoCo rays off the grid.
    m = terrain.replay_model(field)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    xy = np.random.default_rng(11).uniform([0., 0.], [40., 32.], (128, 2))
    rays = [1 - mujoco.mj_rayHfield(m, d, m.geom("terrain").id, np.r_[p, 1.], np.array([0., 0., -1.]))
            for p in xy]
    z = height(jnp.array(field.heights_m), field.x0, field.cfg.horizontal_scale, *jnp.array(xy.T))
    np.testing.assert_allclose(z, rays, atol=1e-6)


def test_metal_terrain_contacts():
    sim = SpriteSim(SimCfg(num_envs=32, terrain="mix", seed=91))
    try:
        # Drop identical robots over plateaus on both sides of zero. A residual
        # plane would stop the second group before it reached the pit floor.
        field = sim.terrain
        q = np.tile(sim.m.key_qpos[0], (sim.N, 1)).astype("f")
        q[:, 2] += .015
        for i, sign in enumerate((1, -1)):
            windows = np.lib.stride_tricks.sliding_window_view(sign * field.heights, (4, 4))
            center = np.argwhere(windows.min(axis=(-2, -1)) >= 10)[0] + 1.5
            q[i::2, :2] = center * sim.hs + sim.x0
        v = np.zeros((sim.N, sim.m.nv), "f")
        state = NbData(q, v, v)
        for _ in range(10):
            state = sim.advance(state, np.zeros((sim.N, J), "f"), np.tile([1., 0., 0., 0.], (sim.N, 1)))
        z = state.qpos[:, 2]
        assert np.all(z[::2] - z[1::2] > .016)
        assert np.all(z[1::2] < sim.m.key_qpos[0, 2] - .007)

        initial = sim.init(jax.random.key(10))
        xy = np.asarray(initial.data.qpos[:, :2])
        assert len(np.unique(xy, axis=0)) > 1
        assert (xy[:, None] == sim.origins[None, :, :2]).all(-1).any(-1).all()
        # The border is still supported by the field but outside the task.
        outside = initial.data._replace(qpos=initial.data.qpos.at[0, 0].set(-.5))
        nxt, tr = jax.jit(sim.step)(initial._replace(data=outside), jnp.zeros((sim.N, J)))
        assert tr.done[0] and nxt.t[0] == 0 and nxt.data.qpos[0, 0] > 0
    finally:
        sim.engine.close()


def test_control_step(sim):
    m = scene.build_model()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    np.testing.assert_allclose(sim.m.actuator_gainprm, m.actuator_gainprm)
    np.testing.assert_allclose(sim.m.actuator_biasprm, m.actuator_biasprm)
    np.testing.assert_allclose(sim.m.actuator_forcerange, m.actuator_forcerange)
    assert sim.m.opt.timestep == m.opt.timestep == .002
    batch = lambda x: np.tile(x, (sim.N, 1)).astype("f")
    initial = NbData(batch(d.qpos), batch(d.qvel), batch(d.qacc_warmstart))
    action = np.linspace(-.1, .1, J, dtype="f")
    data = sim.advance(initial, batch(action), batch([1, 0, 0, 0]))
    d.ctrl[:] = Q0 + robot.action_scales() * action
    mujoco.mj_step(m, d, nstep=10)
    np.testing.assert_allclose(data.qpos, batch(d.qpos), atol=1e-3)
    np.testing.assert_allclose(data.qvel, batch(d.qvel), atol=.05)


def test_full_history_order(sim):
    # Swapping two older samples preserves both the latest frame and the mean.
    hist = np.zeros((sim.N, HISTORY, FRAME), np.float32)
    hist[:, :, 0] = np.arange(HISTORY)
    hist[1, [2, 5]] = hist[1, [5, 2]]
    cmd = np.tile(np.array([.25, -.1, .2], dtype="f"), (sim.N, 1))
    s = sim.init(jax.random.key(11))._replace(history=jnp.array(hist), cmd=jnp.array(cmd))
    observed = np.asarray(s.obs)
    assert observed.shape == (sim.N, 993)
    np.testing.assert_array_equal(observed[:, :-3:FRAME], hist[:, :, 0])
    np.testing.assert_allclose(observed[0, -3:], [.25, -.1, .1])
    imagined = actor_input(mx.array(hist), mx.array(cmd), mx.array(OBS_SCALE), mx)
    np.testing.assert_array_equal(observed, np.asarray(imagined))


def test_history_and_mirror(sim):
    s = sim.init(jax.random.key(7))
    assert s.obs.shape == (sim.N, ACTOR_DIM)
    action = jnp.ones((sim.N, J)) * .15
    nxt, tr = jax.jit(sim.step)(s, action)
    assert not tr.done.any()
    np.testing.assert_allclose(nxt.history[:, :-1], s.history[:, 1:])
    np.testing.assert_allclose(nxt.history[:, -1], frame(tr.data, action), atol=1e-6)
    maps = train.symmetry(SimpleNamespace(sim=sim, cfg=SimpleNamespace(pi_hidden="512,256,128")))["pi"]
    assert len(maps[0][0]) == ACTOR_DIM
    np.testing.assert_array_equal(maps[0][0][:-3] // FRAME, np.repeat(np.arange(HISTORY), FRAME))
    for perm, sign in maps:
        np.testing.assert_array_equal(perm[perm], np.arange(len(perm)))
        np.testing.assert_allclose(sign[perm] * sign, 1.)
    perm, sign = maps[-1]
    assert perm[0] == 6 and sign[0] == sign[3] == -1


def test_reciprocal_swing():
    # Left thigh forward, right thigh back. Mirrored shoulder axes mean
    # positive joint rotations move the left arm back and right arm forward.
    q = np.tile(Q0, (2, 1)).astype("f")
    q[:, [train.HIP_L, train.HIP_R]] -= .15
    neutral = mx.array(q)
    q[:, [train.ARM_L, train.ARM_R]] = .18
    swing = mx.array(q)
    speed = mx.array([.55, -.55])
    assert mx.all(train.swing_cost(swing, speed) < train.swing_cost(neutral, speed)).item()
    assert mx.all(train.swing_cost(neutral, mx.zeros_like(speed)) == 0.).item()
    grad = mx.grad(lambda p: train.swing_cost(p, speed).sum())(neutral)
    assert np.all(np.asarray(grad)[:, [train.ARM_L, train.ARM_R]] < 0)
    np.testing.assert_array_equal(np.asarray(grad)[:, :12], 0.)


def test_train_actor(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", "--log-dir", str(tmp_path), "--iters", "4", "--warmup", "2",
                                     "--envs", "64", "--wm-batch", "64", "--pi-batch", "32", "--horizon", "4",
                                     "--arm-swing"])
    train.main()
    meta = json.loads((tmp_path / "ckpt/000004.json").read_text())
    assert meta["arm_swing"]
    assert meta["terrain"] == "mix" and meta["max_height_mm"]["pits_and_bumps"] == 12
    assert meta["control_profile_sha256"] == robot.source.CONTROL_PROFILE_SHA256
    assert meta["policy_updates"] and np.isfinite(meta["imagined_return"])
    with np.load(tmp_path / "ckpt/000004.npz") as z:
        assert meta["actor_input"] == "full_history"
        assert [z[f"avg/{i}/w"].shape for i in range(4)] == [
            (993, 512), (512, 256), (256, 128), (128, 31)]
        assert all(np.isfinite(z[k]).all() for k in z.files)
