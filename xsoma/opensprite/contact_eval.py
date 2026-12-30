"""Evaluate a MacMimic OpenSprite ONNX actor at the MuJoCo solver rate."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import terrain
from .assets import ACTION_SCALE, DT, robot
from .contacts import touchdowns
from opensprite_control import Controller
from supermimic_mlx.command_ranges import COMMAND_RANGES

COMMANDS = {
    'slow': [.15, 0, 0], 'walk': [.3, 0, 0], 'brisk': [.45, 0, 0], 'fast': [.6, 0, 0],
    'reverse': [-.25, 0, 0], 'left': [0, .2, 0], 'right': [0, -.2, 0],
    'pivot': [0, 0, .55], 'arc': [.4, 0, -.45], 'diagonal': [.35, .15, .3],
}


def contacts(m, d, feet, ground, velocity, out, jac, wrench):
    """Measure ground-relative velocities at each loaded point before integration."""
    for i, contact in enumerate(d.contact):
        g1, g2 = contact.geom
        if g1 == ground and g2 in feet:
            foot, direction = g2, 1
        elif g2 == ground and g1 in feet:
            foot, direction = g1, -1
        else:
            continue
        mj.mj_contactForce(m, d, i, wrench)
        f = wrench[0]
        if f <= 0:
            continue
        mj.mj_jac(m, d, jac, None, contact.pos, m.geom_bodyid[foot])
        vn, vt, vu = contact.frame.reshape(3, 3) @ (jac @ velocity)
        row = out[feet.index(foot)]
        row[0] += f
        if f > .1:
            row[1] = max(row[1], -direction*vn)
        row[2] += f * np.hypot(vt, vu)


def step_with_contacts(ctrl, cmd, step, feet, ground, jac, wrench):
    """Advance one control tick, filling a zeroed contact buffer at the solver rate."""
    m, d = ctrl.model, ctrl.data
    # Same term-major input and action feedback as MacMimic Controller.step.
    ctrl.history[:-1] = ctrl.history[1:]
    ctrl.history[-1] = ctrl.observation()
    blocks = np.split(ctrl.history, [31, 62, 93, 96], axis=1)
    row = np.concatenate([b.ravel() for b in blocks] + [cmd]).astype('f')
    ctrl.prev = ctrl.session.run(None, {'obs': row[None]})[0][0]
    d.ctrl[:] = ctrl.q0 + ACTION_SCALE * ctrl.prev
    for sub in step:
        velocity = d.qvel.copy()
        mj.mj_step(m, d)
        contacts(m, d, feet, ground, velocity, sub, jac, wrench)
    mj.mj_forward(m, d)


def trial(ctrl, cmd, origin):
    m, d = ctrl.model, ctrl.data
    ctrl.reset()
    d.qpos[:2] = origin[:2]
    mj.mj_forward(m, d)
    ground = m.geom('terrain').id
    feet = [m.geom('robot/' + side + '_foot_collision').id for side in ('left', 'right')]
    jac, wrench = np.empty((3, m.nv)), np.empty(6)
    trace = np.zeros((round(5 / DT), robot.DECIMATION, 2, 3))
    motion, tilt, height = [], [], []
    for step in trace:
        step_with_contacts(ctrl, cmd, step, feet, ground, jac, wrench)
        r = d.xmat[ctrl.root].reshape(3, 3)
        if d.qpos[2] < .25 or r[2, 2] < .3 or not np.isfinite(d.qvel).all():
            return dict(fallen=True, seconds=d.time)
        yaw = np.arctan2(r[1, 0], r[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        x, y = d.qvel[:2]
        motion.append([c*x+s*y, -s*x+c*y, r[2] @ d.qvel[3:6]])
        tilt.append(np.arccos(np.clip(r[2, 2], -1, 1)))
        height.append(d.geom_xpos[feet, 2] - (np.abs(d.geom_xmat[feet, 6:9])*m.geom_size[feet]).sum(1))
    f, velocity, slip = trace.reshape(-1, 2, 3).T
    foot, t = touchdowns(f)
    # Score the last four seconds. Require a complete 60 ms impact window.
    ok = (t >= 500) & (t + 30 <= f.shape[1])
    foot, t = foot[ok], t[ok]
    peaks = f[foot[:, None], t[:, None]+np.arange(30)].max(axis=1)
    err = np.asarray(motion) - cmd
    return dict(fallen=False, events=len(t), touchdown_m_s=velocity[foot, t].tolist(),
                peaks_N=peaks.tolist(), worst_N=f[:, 500:].max(), slip_m_s=slip[:, 500:].sum()/f[:, 500:].sum(),
                steady_xy_m_s=np.linalg.norm(err[-100:, :2].mean(0)), steady_yaw_rad_s=abs(err[-100:, 2].mean()),
                frame_xy_m_s=np.linalg.norm(err[:, :2], axis=1).mean(), frame_yaw_rad_s=abs(err[:, 2]).mean(),
                tilt_rms_deg=np.degrees(np.mean(np.square(tilt))**.5),
                peak_height_mm=np.mean(np.max(height[50:], axis=0))*1000)


def summary(rows):
    done = [r for r in rows if not r['fallen']]
    result = dict(completed=len(done), trials=len(rows))
    if not done:
        return result
    for k in ('touchdown_m_s', 'peaks_N'):
        x = np.concatenate([r[k] for r in done])
        if len(x):
            result[k] = dict(mean=x.mean(), p95=np.percentile(x, 95), maximum=x.max())
    result['worst_N'] = max(r['worst_N'] for r in done)
    for k in ('events', 'slip_m_s', 'steady_xy_m_s', 'steady_yaw_rad_s', 'frame_xy_m_s',
              'frame_yaw_rad_s', 'tilt_rms_deg', 'peak_height_mm'):
        result[k] = np.mean([r[k] for r in done])
    return result


def evaluate(package, seed, random_count=0):
    commands = COMMANDS
    if random_count:
        low, high = COMMAND_RANGES['opensprite']
        samples = np.random.default_rng(seed).uniform(low, high, (random_count, 3))
        commands = {f'random_{i}': sample.tolist() for i, sample in enumerate(samples)}
    ctrl = Controller(package)
    field = terrain.generate(seed)
    rows = []
    for kind, name in enumerate(('plane', *terrain.KINDS[1:])):
        if kind == 1:
            ctrl.model = terrain.replay_model(field)
            ctrl.data = mj.MjData(ctrl.model)
            ctrl.root = ctrl.model.body('robot/pelvis_link').id
        origins = field.origins[field.types == kind] if kind else [np.zeros(3)]
        for i, (label, cmd) in enumerate(commands.items()):
            row = trial(ctrl, cmd, origins[i % len(origins)])
            rows.append(dict(terrain=name, motion=label, command=cmd, **row))
    report = summary(rows)
    report['plane'] = summary(rows[:len(commands)])
    report['uneven'] = summary(rows[len(commands):])
    contract = json.loads((package / 'contract.json').read_text())
    return dict(sha256=contract['policy_onnx_sha256'], seed=seed, random_count=random_count, summary=report, trials=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('package', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--seed', type=int, default=2047)
    p.add_argument('--random-count', type=int, default=0, help="Replace scripted commands with seeded samples")
    args = p.parse_args()
    result = evaluate(args.package, args.seed, args.random_count)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['summary'], indent=2))
