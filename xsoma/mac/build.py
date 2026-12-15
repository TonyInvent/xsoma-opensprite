"""Metal source fixes for the pinned NablaEngine 1.0.5 translator."""

import re
from pathlib import Path


def prepare(directory: Path, path: Path):
    src = (directory / "engine.metal").read_text()
    src = re.sub(r"^__device__ const (un)?signed char ", r"constant \1signed char ", src, flags=re.M)
    # Infer the address space from the Jacobian array. The G1 has no
    # equality constraints, but the compiler still checks these templates.
    src = src.replace("float* ec_J(", "auto ec_J(")
    src = re.sub(r"return \(float\*\)\(s.con_J \+ (\d+)\);", r"return &s.con_J[\1][0][0];", src)
    src = src.replace("int i, threadgroup float& acc)", "int i, thread float& acc)")
    # This branch has zero rows for G1. The emitted call mixes thread
    # scratch arrays and a device pointer and fails overload resolution.
    src = re.sub(r"ec_eval<float>\(c, s.Q, s.X, s.qvel, p3, v3, jd3, ec_J\(s\).*?;", "", src)
    src = src.replace('#include "prelude.metal"', (directory / "prelude.metal").read_text())
    path.write_text(src)
