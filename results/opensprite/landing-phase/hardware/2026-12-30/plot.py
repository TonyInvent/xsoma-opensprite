"""Rebuild the Landing Phase hardware trace with NumPy and Matplotlib."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    folder = Path(__file__).resolve().parent
    report = json.loads((folder / "trial.json").read_text())
    data = np.genfromtxt(folder / "trace.csv", delimiter=",", names=True)
    time = data["time_s"]
    latency = data["feedback_to_accept_ms"]
    clip = np.column_stack([data[name] for name in data.dtype.names if name.endswith("_clip_rad")])
    limits = report["position_limits"]
    np.testing.assert_array_equal(data["sequence"], np.arange(1, len(time) + 1))
    assert np.all(np.diff(time) > 0) and len(time) == report["commissioning"]["recorded_frames"]
    assert np.isnan(clip[0]).all() and np.isfinite(clip[1:]).all()
    assert (clip[1:].max(axis=1) > limits["threshold_rad"]).sum() == limits["frames_clipped"]
    assert latency.max() == report["can"]["oldest_feedback_to_target_accept_max_ms"]

    ink, muted, teal, orange = "#16324a", "#50697b", "#00796d", "#b74c1a"
    fig, axes = plt.subplots(4, 1, figsize=(11, 7.6), sharex=True)
    fig.subplots_adjust(left=.08, right=.965, top=.835, bottom=.093, hspace=.68)
    fig.text(.043, .94, "Landing Phase on OpenSprite v5", color=ink, size=21, weight="bold")
    fig.text(.044, .899, "30 Dec 2026   /   50 Hz   /   Xbox commands and controller telemetry",
             color=muted, size=12)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=muted)
        ax.set_xlim(0, 240)
        ax.set_xticks(np.arange(0, 241, 30))
        ax.grid(color="#e1e9ed", lw=.8)
        ax.axhline(0, color="#9aafb9", lw=.8)
        ax.axvline(time[-1], color=muted, linestyle=":", lw=1.2)
    a, b, c, d = axes
    for ax, title in zip(axes, ("Planar velocity commands  (m/s)", "Yaw rate command  (rad/s)",
                               "Largest ankle target correction per frame  (rad)",
                               "Oldest feedback to target acceptance  (ms)")):
        ax.set_title(title, loc="left", color=ink, weight="bold", size=11, pad=8)
    a.plot(time, data["command_vx_m_s"], color=teal, lw=1.7, label="Forward")
    a.plot(time, data["command_vy_m_s"], color="#6554a4", lw=1.5, label="Lateral")
    a.legend(loc="lower right", ncol=2, frameon=False, bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    a.set_yticks([-.25, 0, .25, .5])
    b.plot(time, data["command_yaw_rad_s"], color=ink, lw=1.4)
    b.set_yticks([-.6, 0, .6])
    c.vlines(time[1:], 0, clip[1:].max(axis=1), color=orange, lw=.85)
    c.set_yticks([0, .25, .5])
    d.plot(time, latency, color=teal, lw=.65)
    d.axhline(20, color=orange, ls="--", lw=1.2)
    d.text(2, 17.8, "20 ms deadline", color=orange, va="top", size=10)
    d.text(232, 10, f"Peak {latency.max():.2f} ms", color=teal, ha="right", size=10)
    d.set_ylim(0, 21)
    d.set_yticks([0, 10, 20])
    d.set_xlabel("Seconds from first feedback   /   Operator stop at the end of the trace", color=muted, labelpad=9)
    fig.savefig(folder / "trace.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
