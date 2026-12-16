"""Generate NablaEngine's forest simulator for MacMimic's full OpenSprite scene."""

import json
import os
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from nablaengine import terrain as nb_terrain
from nablaengine.envs import convert
from nablaengine.metal import ffi
from nablaengine.metal.engine import MetalEngine
from nablaengine.metal.ffi_source import metal_source

from ..mac.build import prepare
from .assets import scene, robot
from .terrain import collision_spec, ground_model


def model():
    spec = collision_spec()
    original = spec.compile()
    m = convert.to_engine(spec.to_xml(), assets={}).model
    scene.apply_options(m)
    assert not m.neq and m.body(1).name == "robot/pelvis_link"
    assert [m.joint(i).name for i in range(1, m.njnt)] == ["robot/" + n for n in robot.JOINT_NAMES]
    np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(1, m.njnt))
    # MjSpec.to_xml rounds gain and bias parameters to six significant digits.
    # Restore these controls from the in-memory MacMimic model after conversion.
    for field in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "key_qpos", "key_ctrl"):
        getattr(m, field)[:] = getattr(original, field)
    return m


def generate(m, d, terrain=None):
    if version("nablaengine") != "1.0.5":
        raise RuntimeError("OpenSprite Metal translation requires nablaengine==1.0.5")
    os.environ["DK_ENGINE"] = "forest"
    ffi.metal_defaults(True)
    pairs = np.flatnonzero(m.pair_geom1 == m.geom("terrain").id).tolist()
    # The plane supplies pair parameters only. Terrain builds replace its contacts.
    cfg = nb_terrain.TerrainConfig(geoms="body", floor=False, mode="analytic") if terrain is not None else None
    src, consts, defs, meta = metal_source(m, pairs, "robot/" + robot.COM_BODY, max_contacts=32, max_rows=192,
                                          terrain=cfg)
    # Above 32 bodies the ancestry masks are 64-bit. The loader supplies
    # pairs of 32-bit words, the bundled Metal constant emitter only handles uint.
    assert m.nbody == 33 and "DKC unsigned long long c_ancmask[NB]" in src
    src = src.replace("DKC unsigned long long c_ancmask[NB]", "DKC unsigned int c_ancmask[2 * NB]")
    if terrain is not None:
        # Both self-collision and terrain boxes emit sink_put with distinct f3
        # types. A shared preprocessor guard otherwise removes tccd's overload.
        start = src.index("namespace tccd {")
        end = src.index("}  // namespace tccd", start)
        src = src[:start] + src[start:end].replace("CSINK_DEFINED", "TCCD_CSINK_DEFINED") + src[end:]
    (d / "engine.cu").write_text(src)
    consts.tofile(d / "consts.bin")
    meta.update(gu_words=ffi._gu_words(src, m.nu))
    (d / "meta.json").write_text(json.dumps(meta))
    defines = " ".join(["DK_ADJ_CLAMP_KV=0", "DK_ADJ_NORMAL=3", *[v[2:] for v in defs]])
    subprocess.run([sys.executable, ffi.HERE / "to_metal.py", d / "engine.cu", d / "consts.bin", d / "engine.metal"],
                   check=True, env=dict(os.environ, DK_DEFINES=defines))
    (d / "prelude.metal").write_bytes((ffi.HERE / "prelude.metal").read_bytes())
    path = d / "sprite.metal"
    prepare(d, path)
    shader = path.read_text()
    match = re.search(r"constant uint c_ancmask\[66\] = \{([^}]+)\};", shader)
    if match is None:
        raise RuntimeError("Missing 33-body ancestry table in NablaEngine Metal source")
    words = [int(x.rstrip("u")) for x in match[1].split(", ")]
    masks = [lo | (hi << 32) for lo, hi in zip(words[::2], words[1::2])]
    decl = "constant ulong c_ancmask[33] = {" + ", ".join(f"{x}ul" for x in masks) + "};"
    shader = shader.replace(match[0], decl)
    shader = shader.replace("__ffsll(hb)", "((uint)hb ? __ffs((uint)hb) : (hb ? 32 + __ffs((uint)(hb >> 32)) : 0))")
    if terrain is not None:
        surface = nb_terrain.Terrain.from_model(ground_model(terrain))
        shader = ffi._terrain_text(surface.pack()) + shader
    path.write_text(shader)
    return path


def build(m, n, terrain=None):
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        return MetalEngine(generate(m, d, terrain), d, n, nsub=robot.DECIMATION)
