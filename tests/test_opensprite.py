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

from xsoma.opensprite import train
from xsoma.opensprite.assets import ACTOR_DIM, FRAME, HISTORY, J, OBS_SCALE, Q0, actor_input, robot, scene
from xsoma.opensprite.sim import SpriteSim, frame
from xsoma.sim import NbData, SimCfg


@pytest.fixture(scope="module")
def sim():
    sim = SpriteSim(SimCfg(num_envs=32))
    yield sim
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


def test_train_actor(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", "--log-dir", str(tmp_path), "--iters", "4", "--warmup", "2",
                                     "--envs", "64", "--wm-batch", "64", "--pi-batch", "32", "--horizon", "4"])
    train.main()
    meta = json.loads((tmp_path / "ckpt/000004.json").read_text())
    assert meta["control_profile_sha256"] == robot.source.CONTROL_PROFILE_SHA256
    assert meta["policy_updates"] and np.isfinite(meta["imagined_return"])
    with np.load(tmp_path / "ckpt/000004.npz") as z:
        assert meta["actor_input"] == "full_history"
        assert [z[f"avg/{i}/w"].shape for i in range(4)] == [
            (993, 512), (512, 256), (256, 128), (128, 31)]
        assert all(np.isfinite(z[k]).all() for k in z.files)
