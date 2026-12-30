"""Fine-tune an OpenSprite XSoma checkpoint on measured substep contact costs."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import engine, terrain
from .assets import ACTION_SCALE, CMD_LIMIT, FRAME, HISTORY, OBS_SCALE, Q0
from .contacts import touchdowns

# Each population member sees the same 12 nominal and 4 wide-range commands.
NOMINAL = 12
STRESS = 4
METRICS = ("touchdown_rms_m_s", "peak_bw", "excess_peak_rms_bw", "slip_m_s",
           "steady_xy_m_s", "steady_yaw_rad_s", "frame_xy_m_s", "tilt_rad",
           "fallen", "events", "air_fraction", "frame_yaw_rad_s", "peak_sole_z_m",
           "mean_landing_peak_bw")


CENTERS = np.arange(-.18, .14, .04)


def phase_basis(hidden, trace):
    """Regress time-localized landing features on the frozen actor's last hidden layer."""
    steps, worlds, width = hidden.shape
    load = trace[:, :, :, :, 0].transpose(1, 3, 0, 2).reshape(worlds, 2, -1)
    env, foot, t = touchdowns(load)
    # Targets are smooth pulses centered relative to touchdown. They are
    # supervision during calibration only. No future information enters the actor.
    labels = np.zeros((worlds, 2, steps, len(CENTERS)), 'f')
    times = .02*np.arange(steps)
    for w, side, tick in zip(env, foot, t):
        delta = times[:, None] - tick*.002 - CENTERS
        labels[w, side] += np.exp(-.5*(delta/.036)**2)
    x = hidden[10:-10].reshape(-1, width).astype(float)
    y = labels.transpose(2, 0, 1, 3)[10:-10].reshape(len(x), -1)
    gram = x.T @ x
    return np.linalg.solve(gram + .0003*len(x)*np.eye(width), x.T @ y).astype('f')


def adaptations(params):
    """Mirror a shared leg correction and leave upper body output columns intact."""
    n = len(params)
    sign = np.array([-1, -1, -1, -1, 1, -1], 'f')
    a = np.tile(np.eye(31, dtype='f'), (n, 1, 1))
    b = np.zeros((n, 1, 31), 'f')
    delta = params[:, :36].reshape(n, 6, 6) * .016
    a[:, :6, :6] += delta
    a[:, 6:12, 6:12] += delta * sign[:, None] * sign
    cross = params[:, 45:81].reshape(n, 6, 6) * .011
    a[:, 6:12, :6] = cross * sign[:, None]
    a[:, :6, 6:12] = cross * sign
    b[:, 0, :6] = params[:, 36:42] * .032
    b[:, 0, 6:12] = b[:, 0, :6] * sign
    if params.shape[1] > 81:
        # Retraction bends the knee and compensates hip and ankle pitch.
        pattern = np.array([[-.05, 0, 0, .10, .05, 0], [.027, 0, 0, 0, 0, 0],
                            [0, 0, 0, 0, .04, 0], [0, .018, 0, 0, 0, 0],
                            [0, 0, 0, 0, 0, .028]], 'f')
        left = params[:, 81:].reshape(n, len(CENTERS), len(pattern)) @ pattern
        extra = np.zeros((n, 2*len(CENTERS), 31), 'f')
        extra[:, :len(CENTERS), :6] = left
        extra[:, len(CENTERS):, 6:12] = left*sign
        a = np.concatenate((a, extra), axis=1)
    return a, b, 1 + .025 * params[:, 42:45]


def fold(weights, params, basis=None, fraction=1.):
    """Fold all training-only outputs into the unchanged inference graph."""
    a, b, gain = adaptations(params[None])
    out = {k: v.copy() for k, v in weights.items()}
    out['avg/0/w'][-3:] *= gain[0, :, None]
    out['avg/3/w'] = out['avg/3/w'] @ a[0, :31]
    out['avg/3/b'] = out['avg/3/b'] @ a[0, :31] + b[0, 0]
    if basis is not None:
        out['avg/3/w'] += basis @ a[0, 31:]
    if fraction != 1:
        out = {k: weights[k] + np.float32(fraction)*(v-weights[k]) for k, v in out.items()}
    return out


def actor(weights, basis=None, calibration=False):
    w = {k: mx.array(v) for k, v in weights.items()}

    if basis is not None:
        w['avg/3/w'] = mx.concatenate([w['avg/3/w'], mx.array(basis)], axis=1)
        w['avg/3/b'] = mx.concatenate([w['avg/3/b'], mx.zeros(basis.shape[1])])

    @mx.compile
    def policy(x):
        x = x * mx.array(OBS_SCALE)
        for i in range(4):
            if calibration and i == 3:
                hidden = x
            x = x @ w[f'avg/{i}/w'] + w[f'avg/{i}/b']
            if i == 0:
                x = x * mx.rsqrt(mx.mean(x*x, -1, keepdims=True) + 1e-6) * w['avg/0/rms_g']
            if i < 3:
                x = mx.where(x > 0, x, mx.expm1(x))
        return (x, hidden) if calibration else x

    return policy


def objective(trace, motion, height, cmd, bw):
    # World x foot x time, with no averaging across solver substeps.
    f, closing, slip = trace.transpose(4, 1, 3, 0, 2).reshape(3, len(cmd), 2, -1)
    env, foot, t = touchdowns(f)
    keep = t >= 100
    env, foot, t = env[keep], foot[keep], t[keep]
    n = np.bincount(env, minlength=len(cmd))
    speed = np.sqrt(np.bincount(env, closing[env, foot, t]**2, minlength=len(cmd)) / np.maximum(n, 1))
    # Measure the same complete 60 ms landing windows as the CPU evaluator.
    valid = t + 30 <= f.shape[-1]
    e = env[valid]
    window = f[e[:, None], foot[valid, None], t[valid, None] + np.arange(30)]
    hits = np.bincount(e, minlength=len(cmd))
    landing = np.bincount(e, window.max(1), minlength=len(cmd)) / (bw * np.maximum(hits, 1))
    load = f[:, :, 100:]
    sliding = (load * slip[:, :, 100:]).sum((1, 2)) / np.maximum(load.sum((1, 2)), 1)
    peaks = load.reshape(len(cmd), 2, -1, 10).max(-1) / bw
    peak = peaks.max((1, 2))
    impacts = np.sqrt(np.mean(np.maximum(peaks - 1., 0)**2, (1, 2)))
    err = motion[30:, :, :3] - cmd
    steady = np.linalg.norm(err[:, :, :2].mean(0), axis=1)
    yaw = abs(err[:, :, 2].mean(0))
    frame = np.linalg.norm(err[:, :, :2], axis=2).mean(0)
    tilt = np.sqrt(motion[10:, :, 3].mean(0))
    fallen = motion[:, :, 4].max(0)
    # Resist shuffling and loss of tracking relative to the matched parent.
    lift = height[30:].max(0).mean(1)
    return np.stack([speed, peak, impacts, sliding, steady, yaw, frame, tilt, fallen, n,
                     (load < 2).mean((1, 2)), abs(err[:, :, 2]).mean(0), lift, landing], axis=1)


def costs(stats, force_ratio=None):
    (speed, peak, impacts, slip, xy, yaw, frame, tilt, fallen, count, air,
     yaw_frame, lift, landing) = stats.transpose(2, 0, 1)

    def excess(x, tol):
        return np.maximum(0, x - x[0] - tol)

    if force_ratio is not None:
        # Keep the cost of a missed step high. A stationary foot cannot win
        # by producing an empty set of landing windows.
        target = force_ratio * landing[0]
        residual = np.where((landing == 0) & (landing[0] > 0), 2., np.maximum(0, landing-target))
        return (3.6*residual + .55*peak + 2*impacts + 1.2*speed + 14*slip
                + 13*xy + 2*yaw + 5*frame + 6*tilt + 2*yaw_frame
                + 18*excess(xy, .005) + 18*excess(tilt, .005) + 4*excess(yaw, .01)
                + 5*excess(yaw_frame, .012) + 6*excess(frame, .005)
                + .12*excess(abs(count-count[0]), 1) + 9*excess(-air, .045)
                + 240*np.maximum(0, .72*lift[0] - lift) + 100*fallen)
    return (2*speed + .31*peak + 2*impacts + 18*slip
            + 12*xy + 2*yaw + 4*frame + 5*tilt + 3*yaw_frame
            + 18*excess(xy, .002) + 20*excess(tilt, .002) + 3*excess(yaw, .01)
            + 6*excess(yaw_frame, .005) + 4*excess(frame, .003)
            + .13*excess(abs(count-count[0]), 1) + 8*excess(-air, .025)
            + 115*np.maximum(0, .77*lift[0] - lift) + 100*fallen)


def rollout(e, m, field, policy, params, rng, steps, force_ratio=None, calibration=False):
    commands = np.array([[.25, 0, 0], [.45, 0, 0], [.6, 0, 0], [-.28, 0, 0],
                         [0, .2, 0], [0, -.2, 0], [0, 0, .55], [.38, 0, -.4],
                         [-.2, .13, -.35], [.48, -.16, .35], [.7, .1, 0], [0, 0, 0]], 'f')
    commands *= rng.uniform(.8, 1.1, (len(commands), 1))
    commands[:, 1:] *= rng.choice([-1, 1], (len(commands), 1))
    commands[0, 0] = rng.uniform(.12, .32)
    commands[-2] = rng.uniform([-.45, -.28, -.8], [.75, .28, .8])
    limit = np.asarray(CMD_LIMIT, "f")
    stress = rng.uniform(-limit, limit, (STRESS, 3)).astype("f")
    stress[0, 0] = rng.choice([-1., 1.]) * rng.uniform(.65, .9)
    stress[1:, 1] = rng.choice([-1., 1.], 3) * rng.uniform(.4, .55, 3)
    stress[2:, 2] = rng.choice([-1., 1.], 2) * rng.uniform(1., 1.5, 2)
    commands = np.vstack((commands, stress))
    batch, pop = len(commands), len(params)
    n = pop * batch
    a, b, scale = adaptations(params)
    cmd = np.tile(commands, (pop, 1))
    obs = np.empty((n, len(OBS_SCALE)), 'f')
    obs[:, -3:] = (commands[None] * scale[:, None]).reshape(n, 3)
    hist = obs[:, :-3].reshape(n, HISTORY, FRAME)
    state = e.state(0)
    q, v = state['qpos'], state['qvel']
    q[:] = m.key_qpos[0]
    origins = field.origins.reshape(-1, 3)[rng.choice(20, batch, replace=False)]
    q[:, :2] = np.tile(origins[:, :2], (pop, 1))
    v[:] = 0
    state['warm'][:] = 0
    e.com[:] = 0
    e.fric[:] = np.tile(rng.uniform(.75, 1.15, batch), pop)
    prev = np.zeros((n, 31), 'f')
    trace = np.empty((steps, n, 10, 2, 3), 'f')
    height = np.empty((steps, n, 2), 'f')
    motion = np.empty((steps, n, 5), 'f')
    if calibration:
        hidden = []
    for t in range(steps):
        w, x, y, z = q[:, 3:7].T
        up = np.stack([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], axis=1)
        heading = np.arctan2(2*(x*y+w*z), 1-2*(y*y+z*z))
        c, s = np.cos(heading), np.sin(heading)
        motion[t] = np.stack([c*v[:, 0]+s*v[:, 1], -s*v[:, 0]+c*v[:, 1], (up*v[:, 3:6]).sum(1),
                              2*(1-up[:, 2]).clip(0), (q[:, 2] < .25) | (up[:, 2] < .3)], axis=1)
        hist[:, :-1] = hist[:, 1:]
        hist[:, -1] = np.concatenate([q[:, 7:]-Q0, v[:, 6:], prev, v[:, 3:6], -up], axis=1)
        if not t:
            hist[:] = hist[:, -1:]
        output = policy(mx.array(obs))
        if calibration:
            output, features = output
            hidden.append(np.asarray(features))
        raw = np.asarray(output).reshape(pop, batch, -1)
        prev = (raw @ a + b).reshape(n, 31)
        e.ctrl[0][:] = Q0 + ACTION_SCALE * prev
        e.forward(iterations=m.opt.iterations)
        height[t] = e.con.reshape(n, -1)[:, 60:62]
        trace[t] = e.con.reshape(n, -1)[:, :60].reshape(n, 10, 2, 3)
        for key in ('qpos', 'qvel', 'warm'):
            state[key][:] = e.state(1)[key]
    if calibration:
        return phase_basis(np.stack(hidden), trace)
    stats = objective(trace, motion, height, cmd, m.body_mass.sum()*9.81).reshape(pop, batch, -1)
    return costs(stats, force_ratio), stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--seed', type=int, default=78)
    p.add_argument('--pairs', type=int, default=24)
    p.add_argument('--iters', type=int, default=100)
    p.add_argument('--steps', type=int, default=150)
    p.add_argument('--force-ratio', type=float, help='Target mean landing peak relative to the input actor')
    p.add_argument('--landing-phase', action='store_true', help='Adapt the final layer around predicted touchdowns')
    p.add_argument('--weight-fraction', type=float, default=1.,
                   help='Fraction of the learned change to retain in exported checkpoints')
    args = p.parse_args()
    if not 0 < args.weight_fraction <= 1:
        p.error("Expected a weight fraction in (0, 1]")
    if args.force_ratio is not None and not 0 < args.force_ratio < 1:
        p.error("Expected a force ratio strictly between zero and one")
    if min(args.iters, args.pairs) < 1 or args.steps < 50:
        p.error("Expected positive generations and pairs, and at least 50 steps")
    meta = json.loads(args.checkpoint.with_suffix('.json').read_text())
    if (meta.get("robot"), meta.get("terrain"), meta.get("actor_input")) != ("opensprite", "mix", "full_history"):
        p.error("Expected an OpenSprite mixed-terrain full-history checkpoint")
    with np.load(args.checkpoint) as z:
        weights = {k: z[k] for k in z.files if k.startswith('avg/')}
    rng = np.random.default_rng(args.seed)
    field, m = terrain.generate(meta['terrain_seed']), engine.model()
    dest = args.out / 'ckpt'
    dest.mkdir(parents=True)
    start = time.monotonic()
    basis = None
    if args.landing_phase:
        calibration = engine.build(m, NOMINAL+STRESS, field, contact_trace=True)
        try:
            basis = rollout(calibration, m, field, actor(weights, calibration=True), np.zeros((1, 81), 'f'),
                            np.random.default_rng(args.seed+1000), 260, calibration=True)
            np.save(args.out / 'basis.npy', basis)
        finally:
            calibration.close()
    policy = actor(weights, basis)
    e = engine.build(m, (2*args.pairs+2)*(NOMINAL+STRESS), field, contact_trace=True)
    center = np.zeros(81 + (5*len(CENTERS) if args.landing_phase else 0), 'f')
    try:
        for i in range(1, args.iters+1):
            noise = rng.standard_normal((args.pairs, len(center))).astype('f')
            sigma = .55 - .47 * (i-1)/args.iters
            perturb = np.concatenate([noise, -noise]) * sigma
            if args.landing_phase:
                perturb[:, :81] *= .4
            params = np.vstack([center*0, center, center + perturb])
            loss, stats = rollout(e, m, field, policy, params, rng, args.steps, args.force_ratio)
            if not np.isfinite(loss).all():
                raise FloatingPointError('Nonfinite rollout')
            difference = (loss - loss[0]).clip(-2, 5)
            if args.force_ratio is not None:
                difference = (loss - loss[0]).clip(-5, 10)
                difference[:, NOMINAL:] *= .6
            # Anchor the wide command envelope to the parent without rewarding
            # contact gains at the expense of control near the limits.
            score = difference[:, :NOMINAL].mean(1) + .45*difference[:, NOMINAL:].clip(0).mean(1)
            elite = np.argsort(score[2:])[:max(1, args.pairs//3)]
            center += .7 * perturb[elite].mean(0)
            # Metrics describe the rollout before the generation update.
            parent, candidate = stats[:2].mean(1).round(5).tolist()
            print(json.dumps(dict(generation=i, seconds=round(time.monotonic()-start, 2),
                                  score_delta=round(score[1], 5), parent=dict(zip(METRICS, parent)),
                                  candidate=dict(zip(METRICS, candidate)))), flush=True)
            if i % 10 == 0 or i == args.iters:
                path = dest / f'{i:06d}.npz'
                np.savez(path, **fold(weights, center, basis, args.weight_fraction))
                info = dict(method='mirrored ES', generations=i, pairs=args.pairs, steps=args.steps,
                            seed=args.seed, schedule=args.iters, parameters=center.tolist(),
                            base_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
                if args.force_ratio is not None:
                    info.update(target_force_ratio=args.force_ratio, peak_window_ms=60)
                if args.landing_phase:
                    info.update(landing_phase=True)
                if args.weight_fraction != 1:
                    info.update(weight_fraction=args.weight_fraction)
                if 'contact_finetune' in meta:
                    info['parent'] = meta['contact_finetune']
                path.with_suffix('.json').write_text(json.dumps(dict(meta, contact_finetune=info), indent=2))
    finally:
        e.close()


if __name__ == '__main__':
    main()
