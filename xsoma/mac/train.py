"""Train the G1 velocity task with NablaEngine Metal and MLX on Apple silicon."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import mlx.core as mx
import numpy as np
from mlx.utils import tree_map

from .. import sym
from ..train import Config, XSoma, save_ckpt
from . import data
from .learner import Learner
from .physics import MetalSim


def to_mlx(tree):
    return tree_map(lambda x: mx.array(np.asarray(x)), tree)


def config(args):
    return Config(num_envs=args.envs, seed=args.seed, physics="nabla", stagger=1, buffer_steps=50, warmup_steps=16,
                  wm_only_iters=args.warmup, wm_norm="rms", pi_norm="rms", wm_hidden="512,512",
                  wm_batch=args.wm_batch, pi_batch=args.pi_batch, horizon=args.horizon,
                  pi_muon=1, pi_mom=0.9, pi_lr=0.0052, pi_ema=0.9, wm_lr=0.0047, wm_lr_end=0.25,
                  pi_lr_end=0.3, pi_decay_at=300, pi_decay_len=300, action_noise=0.2702, cmd_fresh=0.4011,
                  track_dense=0.3, jax_cache="runs/.jax")


def train(args, *, trainer=XSoma, simulator=MetalSim, configure=config, **loop_options):
    start = time.perf_counter()
    c = configure(args)
    directory = args.log_dir
    (directory / "ckpt").mkdir(parents=True, exist_ok=True)
    if any((directory / "ckpt").glob("*.npz")):
        raise FileExistsError(f"Existing checkpoints in {directory}. Choose another --log-dir.")
    (directory / "args.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    print(mx.device_info()["device_name"], "NablaEngine Metal + MLX", vars(args), flush=True)
    xs = trainer(c, sim_class=simulator)
    try:
        train_loop(args, xs, start, **loop_options)
    finally:
        xs.sim.engine.close()


def train_loop(args, xs, start, *, learner_class=Learner, symmetry=sym.build, rollout=data.rollout, tie_until=400):
    c, directory = xs.cfg, args.log_dir
    init = jax.jit(xs.init)(jax.random.PRNGKey(c.seed))
    # The SVD in tie_init runs on the host, outside the compiled initializer.
    c.pi_sym, c.pi_sym_until = 1, tie_until
    xs.sym = symmetry(xs)
    pi = avg = to_mlx(sym.tie_init(init["pi"], xs.sym["pi"]))
    wm, opt_pi, opt_wm = to_mlx((init["wm"]["net"], init["opt_pi"], init["opt_wm"]))
    opt_wm["leaves"] = opt_wm["leaves"]["net"]
    gate = mx.array(0.)
    learner = learner_class(xs)
    key = init["key"]
    state = {k: init[k] for k in ("env", "env_steps", "wm_b", "buf")}
    del init

    @jax.jit
    def sample_wm(buf, h, key):
        return data.window(xs, buf, h, key)

    @jax.jit
    def sample_pi(buf, h, key):
        return rollout(xs, buf, h, key)

    normalize = jax.jit(lambda wb, scale: data.norms(xs, wb, scale))

    def collect(state, policy, key):
        new, stats = xs.collect_step({**state, "pi": policy}, key)
        del new["pi"]
        return new, stats

    collect = jax.jit(collect, donate_argnums=(0,))
    policy = tree_map(lambda x: jnp.array(np.asarray(x)), pi)
    for _ in range(c.warmup_steps):
        key, kc = jax.random.split(key)
        state, _ = collect(state, policy, kc)
    jax.block_until_ready(state)
    clock = last = time.perf_counter()
    print(f"Setup and {c.warmup_steps} collection steps took {clock-start:.2f}s", flush=True)

    last_it, wm_ema, accepted = 0, 0., 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        for it in range(args.iters):
            key, kc, kw, kp = jax.random.split(key, 4)
            buf, heights = state["buf"], state["env"].world.heights
            norms = to_mlx(normalize(state["wm_b"], state["env"].scale))
            windows = [to_mlx(sample_wm(buf, heights, k)) for k in jax.random.split(kw, c.wm_batches)]
            starts = []
            if it >= c.wm_only_iters:
                starts = [to_mlx(sample_pi(buf, heights, k)) for k in jax.random.split(kp, c.pi_updates)]

            # Sample before donation. The next collection uses the current
            # policy while MLX updates it from the completed replay window.
            future = pool.submit(collect, state, policy, kc)
            losses = []
            rate = mx.array(float(xs.wm_lr_now(np.int32(it))))
            for batch in windows:
                wm, opt_wm, loss, gn = learner.fit(wm, opt_wm, batch, norms, rate)
                losses.append(loss)
            mx.eval(wm, opt_wm, losses, gn)
            loss = np.mean([float(x) for x in losses]).item()
            if not np.isfinite(loss + float(gn)):
                raise FloatingPointError(f"Nonfinite model update at {it}")
            healthy = not wm_ema or loss < c.wm_gate * wm_ema
            wm_ema = (0.98 * (wm_ema or loss) + 0.02 * loss) if healthy else 1.005 * wm_ema
            ret = None
            if healthy and starts:
                rate = mx.array(float(xs.pi_lr_now(np.int32(it))))
                for batch in starts:
                    pi, opt_pi, avg, gate, ret, gn, ok = learner.improve(
                        pi, opt_pi, avg, gate, wm, batch, norms, rate, mx.array(it < c.pi_sym_until))
                    mx.eval(pi, opt_pi, avg, gate, ret, gn, ok)
                    accepted += int(ok.item())
                    if not np.isfinite(float(ret) + float(gn)):
                        raise FloatingPointError(f"Nonfinite policy update at {it}")
                policy = tree_map(lambda x: jnp.array(np.asarray(x)), pi)
            state, stats = jax.block_until_ready(future.result())
            step = it + 1
            if step % args.log_every == 0 or step == args.iters or step == c.wm_only_iters:
                now = time.perf_counter()
                meta = dict(iteration=step, it=step, train_s=now-clock, wall_s=now-start, env_steps=int(state["env_steps"]),
                            it_s=(step-last_it)/(now-last), wm_loss=loss, policy_updates=accepted,
                            imagined_return=None if ret is None else float(ret), reward=float(stats["reward"]),
                            avg_len=float(stats["avg_len"]), seed=c.seed, physics="nabla-metal", **getattr(xs.sim, "metadata", {}))
                print(json.dumps(meta), flush=True)
                with (directory / "train.jsonl").open("a") as log:
                    print(json.dumps(meta), file=log)
                save_ckpt(str(directory / "ckpt" / f"{step:06d}"), avg, pi, meta)
                last, last_it = now, step


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log-dir", type=Path, default=Path("runs") / time.strftime("mac-%Y%m%d-%H%M%S"))
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--envs", type=int, default=2048)
    p.add_argument("--wm-batch", type=int, default=2048)
    p.add_argument("--pi-batch", type=int, default=512)
    p.add_argument("--horizon", type=int, default=48)
    p.add_argument("--warmup", type=int, default=18, help="World-model-only iterations")
    args = p.parse_args()
    if min(args.envs, args.wm_batch, args.pi_batch, args.iters, args.log_every, args.horizon) < 1:
        p.error("Expected positive batch sizes, steps and log interval")
    if args.horizon > 500 or args.warmup < 0:
        p.error("Horizon must be <= 500 and warmup must be nonnegative")
    train(args)


if __name__ == "__main__":
    main()
