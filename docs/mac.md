# XSoma on Apple silicon

This port trains the upstream **Unitree G1, 29 DoF**, on the mixed heightfield at scale 0.5.
It uses the G1 MJCF and velocity task from XSoma commit `f05c912`. See [OpenSprite v5](opensprite.md) for the MacMimic-based velocity task.

## Quick start

Use an arm64 Mac with Metal access, Xcode Command Line Tools, uv and Python 3.12.
Run the following from the repository root. The first invocation builds the Swift host and compiles kernels.
NablaEngine caches builds under `~/.cache/nablaengine_metal`. JAX caches CPU programs in `runs/.jax`.

```sh
uv venv --python 3.12 .venv
uv pip install -r requirements-mac.txt
.venv/bin/python -m xsoma.mac.train --iters 200 --log-dir runs/g1
.venv/bin/python -m xsoma.mac.evaluate runs/g1/ckpt/000200.npz --n 128
```

Omit `--log-dir` for a timestamped run. The trainer writes `args.json`, `train.jsonl` and
`ckpt/<iteration>.{npz,json}`. The NPZ contains the live and averaged policies in upstream format.
These are inference checkpoints. They omit the world model, optimizer state and replay buffer.
The evaluator accepts one or more files or run directories, defaults to the averaged policy and writes
one JSON record per checkpoint to stdout. Use `--which live` to inspect the current policy.

For a small installation check or a full test run, use

```sh
.venv/bin/python -m xsoma.mac.train --iters 8 --warmup 3 --envs 128 --wm-batch 128 --pi-batch 64 --horizon 8
.venv/bin/python -m pytest -q tests
```

## Measured on an M4 Pro with 48 GB

Training seed 0, evaluation seed 1, mixed terrain, FastSAC reward, 2,048 training environments.
The default run took 41.36 s from trainer entry through iteration 200, including 4.24 s of setup and
16 initial collection steps. The 37.12 s training interval includes first calls to the compiled updates.
Iteration 200 represents 442,368 physical environment steps and 364 accepted policy updates.
Throughput settled near 5.5 iterations/s, about 11,300 physical environment steps/s. Evaluation ran
separately. Compilation time varies with the installed tools and cache.

The table uses 128 CPU MuJoCo episodes per averaged policy. Success means reaching the time limit without
falling. Tracking rewards include the task weights and use the fixed 20 s denominator. Higher is better.

| Iteration | Wall time (s) | Linear reward | Angular reward | Success | Velocity error (m/s) |
|---:|---:|---:|---:|---:|---:|
| 100 | 23.34 | 0.116 | 0.175 | 0.0% | 0.959 |
| 120 | 26.93 | 0.496 | 0.643 | 27.3% | 0.675 |
| 140 | 30.53 | 0.822 | 1.009 | 78.9% | 0.543 |
| 160 | 34.15 | 1.028 | 1.081 | 85.2% | 0.442 |
| 180 | 37.76 | 1.295 | 1.198 | 96.1% | 0.349 |
| 200 | 41.36 | 1.415 | 1.234 | 95.3% | 0.307 |

On the larger 2,048-episode CPU evaluation at iteration 200, 95.17% finished without falling.
The mean velocity error was 0.313 m/s. Linear and angular tracking rewards were 1.397 and 1.209.

A second run with the same seed and `--iters 800 --log-every 50` took 171.60 s including setup.
It shared the machine with CPU evaluation for part of the run. At iteration 800, 98.88% of 2,048 episodes
finished without a fall, with 0.223 m/s mean velocity error and tracking rewards of 1.621 and 1.357.
[Raw training and evaluation records](../results/mac/)

Upstream reports multiple seeds with MuJoCo Warp on H100s. This local measurement uses a single training
seed and native CPU MuJoCo, so it cannot establish a matched time-to-target comparison.

## Implementation

- **Collection** uses [NablaEngine](https://github.com/sailab-ai/NablaEngine) 1.0.5 forest physics on Metal.
  The 1.0.5 MLX wrapper rejects terrain. The adapter calls the underlying MetalEngine with shared buffers,
  four 5 ms substeps, a fresh PD torque each substep, solver warm starts and contact forces.
  The model uses 48 contacts and 256 constraint rows per world. Capacity checks remain enabled.
  The standard 12-word forest contact record includes world-frame forces and fits the Swift host allocation.
  The optional terrain element ID would require a 13th word.
- **Build** uses the package's private Metal API. The pinned translator emits invalid address spaces for
  several G1 declarations and an unreachable equality-constraint call with incompatible pointer types.
  The adapter corrects a temporary copy of the generated shader, with a guard against models with equality
  constraints. Recheck these fixes, the contact layout and the tests before changing NablaEngine versions.
- **Training** follows the single-GPU `best1` recipe. JAX runs task logic, replay, collection inference,
  normalization and sampling on CPU. Following [MacMimic](https://github.com/TonyInvent/MacMimic),
  a worker collects the next batch concurrently with MLX learning on the last completed batch.
  MLX uses bfloat16 matrix products, RMSNorm, MuonAdam, mirror tying for 400 iterations and a policy EMA.
  Each iteration fits three 8-step world-model batches. After 18 model-only iterations the policy gets
  two updates through 48 imagined steps. Metal forward and reverse kernels use XSoma's original scalar tapes.
  MLX handles network gradients directly. Sampling order and floating-point reductions differ from CUDA.
- **Evaluation** uses the original deterministic episode loop, with MuJoCo Batch stepping the G1 on CPU,
  sole friction 0.8, randomized world parameters and the accelerometer enabled for post-constraint forces.
  Validation covers the Metal tail against JAX including its vector-Jacobian product, falls and resets,
  end-to-end updates and checkpoint loading.
