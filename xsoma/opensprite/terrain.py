"""Seeded OpenSprite terrain shared by Metal physics, imagination and CPU replay."""

import mujoco
import numpy as np

from ..scene import _hfield
from ..terrain import Terrain, TerrainCfg
from .assets import scene

KINDS = ("flat", "rough_3mm", "rough_6mm", "pits_and_bumps")
COUNTS = (8, 6, 4, 2)
# OpenSprite is 0.95 m tall with 104 x 44 mm foot boxes.
MAX_MM = (0, 3, 6, 12)


def generate(seed):
    """Shuffle twenty 8 m tiles with level seams and a small level reset patch."""
    cfg = TerrainCfg(num_rows=5, num_cols=4, tile=8., border=2., horizontal_scale=.1,
                     vertical_scale=.001, proportions=tuple(n / sum(COUNTS) for n in COUNTS), seed=seed)
    rng = np.random.default_rng(seed)
    kinds = rng.permutation(np.repeat(np.arange(len(KINDS)), COUNTS)).reshape(cfg.num_rows, cfg.num_cols)
    size = round(cfg.tile / cfg.horizontal_scale)
    center = size // 2
    landing = slice(center - 2, center + 3)
    pad = round(cfg.border / cfg.horizontal_scale)
    heights = np.zeros(tuple(n * size + 2 * pad + 1 for n in kinds.shape), dtype=np.int16)
    origins = np.zeros((*kinds.shape, 3))
    for (i, j), kind in np.ndenumerate(kinds):
        origins[i, j, :2] = [(i + .5) * cfg.tile, (j + .5) * cfg.tile]
        x, y = pad + i * size, pad + j * size
        tile = heights[x:x+size, y:y+size]
        if kind in (1, 2):
            mm = MAX_MM[kind]
            tile[1:, 1:] = rng.integers(-mm, mm + 1, (size - 1, size - 1))
        elif kind == 3:
            # Leave two empty samples between features so that a foot cannot
            # span a pit and a bump. Keep the landing patch free of features.
            for _ in range(160):
                width = rng.integers(3, 7)
                a, b = rng.integers(2, size - width, 2)
                if (a < landing.stop and a + width > landing.start and
                        b < landing.stop and b + width > landing.start):
                    continue
                if tile[a-2:a+width+2, b-2:b+width+2].any():
                    continue
                tile[a:a+width, b:b+width] = rng.choice([-1, 1]) * rng.integers(8, MAX_MM[kind] + 1)
        tile[landing, landing] = 0
    return Terrain(cfg, heights, origins, kinds, np.array(MAX_MM)[kinds] * cfg.vertical_scale)


def add_ground(spec, terrain):
    """Install the same x-major, triangle-interpolated field used by XSoma."""
    return _hfield(spec, "terrain", terrain.heights_m, terrain.x0, terrain.x0, terrain.cfg.horizontal_scale)


def ground_model(terrain):
    spec = mujoco.MjSpec()
    add_ground(spec, terrain)
    return spec.compile()


def collision_spec(terrain=None):
    spec = scene.scene_spec()
    if terrain is not None:
        spec.delete(spec.geom("terrain"))
        add_ground(spec, terrain)
    for geom in list(spec.geoms):
        if not geom.contype and not geom.conaffinity:
            spec.delete(geom)
    for mesh in list(spec.meshes):
        spec.delete(mesh)
    return spec


def replay_model(terrain):
    model = collision_spec(terrain).compile()
    scene.apply_options(model)
    return model
