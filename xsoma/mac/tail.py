"""Compile XSoma's scalar tapes into a fused pair of MLX Metal kernels."""

import re

import mlx.core as mx
import numpy as np

from .. import tailgen, tailk


def _switch(programs):
    cases = [f"case {i}: {{\n" + "\n".join(body) + "\n} break;" for i, body in enumerate(programs)]
    return "if (ok) switch (lane) {\n" + "\n".join(cases) + "\n}"


def _kernel(k, name, inputs, outputs, first, second, slots):
    widths = dict(S=k.NS, Y=k.NY, A=k.J, AL=k.J, CX=k.NCX, S1=k.NS, FE=k.nF, R=1, DN=1,
                  EX=k.nE, GS1=k.NS, GFE=k.nF, GR=1, GDN=1, GS=k.NS, GY=k.NY, GA=k.J, GAL=k.J)
    code = [f"threadgroup float sh[{slots * 32}];",
            "int lane = thread_index_in_threadgroup / 32;",
            "int slot = thread_index_in_threadgroup % 32;",
            "int row = threadgroup_position_in_grid.x * 32 + slot;",
            "bool ok = row < S_shape[0];"]
    for a in inputs:
        off = "" if a in ("TAB", "C") else f" + row * {widths[a]}"
        code.append(f"auto p{a} = {a}{off};")
    for a in outputs:
        code.append(f"auto q{a} = {a} + row * {widths[a]};")
    code += [_switch(first), "threadgroup_barrier(mem_flags::mem_threadgroup);", _switch(second)]
    source = re.sub(r"\b(sin|cos|exp|sqrt|floor|atan2)f\(", r"metal::\1(", "\n".join(code))
    kernel = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs, source=source)

    def launch(*args):
        b = args[0].shape[0]
        group = k.L * 32
        shapes = [(b, widths[a]) if widths[a] > 1 else (b,) for a in outputs]
        return tuple(kernel(inputs=args, grid=(((b + 31) // 32) * group, 1, 1), threadgroup=(group, 1, 1),
                            output_shapes=shapes, output_dtypes=[mx.float32] * len(outputs)))

    return launch


def make(xs):
    k = tailk.consts_of(xs)
    old = tailgen.OPT.copy()
    try:
        tailgen.OPT.update(rcp=True, sc=0)
        p = tailgen.programs(k, "c")
    finally:
        tailgen.OPT.update(old)
    fwd = _kernel(k, "xsoma_fwd", tailgen.FWD_IN, tailgen.FWD_OUT, p["fwd"], [p["comb"]], k.nE)
    bwd = _kernel(k, "xsoma_bwd", tailgen.BWD_IN, tailgen.BWD_OUT, p["bwd_a"], p["bwd_b"], p["nslot"])
    h = xs.sim.heights
    table = mx.array(np.stack((h[:-1, :-1], h[1:, :-1], h[:-1, 1:], h[1:, 1:]), -1))

    @mx.custom_function
    def core(s, y, a, prev, ctx, constants):
        return fwd(s, y, a, prev, ctx, table, constants)

    @core.vjp
    def backward(primals, cotangents, outputs):
        s, y, a, prev, ctx, constants = primals
        grad = bwd(s, y, outputs[0], outputs[4], a, prev, ctx, table, constants, *cotangents[:4])
        return (*grad, mx.zeros_like(ctx), mx.zeros_like(constants))

    return lambda *args: core(*args)[:4]
