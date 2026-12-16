"""Render the recorded reverse-to-forward transition with NumPy and Matplotlib."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    here = Path(__file__).resolve().parent
    data = np.genfromtxt(here / "pitch.csv", delimiter=",", names=True)
    t = data["time_s"]
    vx = data["command_vx_m_s"]
    pitch = np.degrees(np.arctan2(data["gravity_x"], np.hypot(data["gravity_y"], data["gravity_z"])))
    np.testing.assert_allclose(pitch, data["pitch_deg"], rtol=0, atol=1e-6)
    mean = np.convolve(pitch, np.ones(25) / 25, mode="valid")
    center = t[12:-12]

    ink, teal = "#19344c", "#007669"
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, height_ratios=(1, 1.45))
    fig.subplots_adjust(left=.09, right=.96, top=.79, bottom=.16, hspace=.39)
    fig.text(.04, .92, "OpenSprite v5   /   Reverse to forward", color=ink, size=19, weight="bold")
    fig.text(.04, .86, "Hardware trial   •   16 Dec 2026   /   Swing 1000   /   50 Hz", color="#476378")
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, colors="#476378")
        ax.set_xlim(center[0], center[-1])
        ax.set_xticks(np.arange(58, 69))
        ax.grid(axis="y", color="#e3ebee")
        ax.axhline(0, color="#92aab7", lw=.9)
        for mask, color in [(vx < 0, "#fff1e0"), (vx > 0, "#e6f5f1")]:
            ax.fill_between(t, 0, 1, where=mask, transform=ax.get_xaxis_transform(),
                            color=color, lw=0, zorder=-2)
    a.set_title("Forward velocity command  (m/s)", loc="left", color=ink, weight="bold")
    a.plot(t, vx, lw=2.4, color=ink)
    a.set_ylim(-.13, .28)
    a.text(60.63, .17, "Reverse", ha="center", color="#964b0a", weight="bold")
    a.text(63, .17, "Forward", ha="center", color=teal, weight="bold")
    b.set_title("Body pitch from projected gravity  (°)", loc="left", color=ink, weight="bold")
    b.plot(t, pitch, color="#98b5bd", lw=1.2, label="Raw")
    b.plot(center, mean, color=teal, lw=2.5, label="0.5 s mean")
    b.set_ylim(-8.5, 5)
    b.legend(loc="upper left", frameon=False, ncol=2)
    for time in (61.36, 63.76):
        value = mean[np.argmin(abs(center - time))]
        b.scatter(time, value, s=55, edgecolor="white", color=teal, zorder=4)
        b.annotate(f"{value:+.1f}°", (time, value), xytext=(6, 12 if value > 0 else -20),
                   textcoords="offset points", ha="center", weight="bold", color=ink)
    b.set_xlabel("Time since the Xbox control window opened  (s)", labelpad=10, color=ink)
    fig.savefig(here / "pitch.png", dpi=144)


if __name__ == "__main__":
    main()
