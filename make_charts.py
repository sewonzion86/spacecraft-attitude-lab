from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aerospace_lab.flights import navigate, random_turns, turn_to
from aerospace_lab.math3d import conjugate, multiply

IMAGES = Path(__file__).resolve().parent / "images"
INK, BLUE, COPPER, GREY, SOFT, GRID = "#1B2530", "#1B5E9B", "#C4561B", "#8A949D", "#5B6670", "#E3E7EA"
plt.rcParams.update({"font.family": ["Fira Sans", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GREY,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})


def save(fig, name):
    fig.savefig(IMAGES / name, dpi=170, facecolor="white")
    plt.close(fig)


def first_error(target, actual):
    q = multiply(target, conjugate(actual))
    return 2 * np.copysign(1, q[0]) * q[1:]


def any_target():
    turns = random_turns(12)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, error, color, title in zip(axes, (first_error, None), (COPPER, BLUE), ("First version: error in the wrong axes", "Now: error in the axes of the body")):
        for target, start in turns:
            r = turn_to(target, start, **({"error": error} if error else {}))
            ax.plot(r["time_s"], r["error_deg"], color=color, lw=1.4, alpha=0.8)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel("Time (s)")
        ax.set_xlim(0, 40)
        ax.set_ylim(0, 180)
        ax.set_yticks(range(0, 181, 45))
        ax.grid(axis="y", color=GRID, lw=0.8)
    axes[0].set_ylabel("Angle to the target (°)")
    save(fig, "any_target.png")


def two_controllers():
    target, start = random_turns(1, 90.0, seed=4)[0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for law, color, label in (("pid", BLUE, "PID"), ("lqr", COPPER, "LQR")):
        r = turn_to(target, start, law=law)
        left.semilogy(r["time_s"], r["error_deg"], color=color, lw=2, label=label)
        right.plot(r["time_s"], np.linalg.norm(r["state"][:, 13:16], axis=1), color=color, lw=2, label=label)
    left.axhline(1, color=GREY, lw=1, ls=(0, (4, 3)))
    left.text(39.5, 1.12, "1°", ha="right", color=SOFT)
    left.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    left.set_ylim(0.03, 130)
    left.set_ylabel("Angle to the target (°)")
    right.set_ylabel("Torque of all axes (N m)")
    right.set_ylim(0, None)
    right.legend(frameon=False)
    for ax in (left, right):
        ax.set_xlim(0, 40)
        ax.set_xlabel("Time (s)")
        ax.grid(axis="y", color=GRID, lw=0.8)
    save(fig, "two_controllers.png")


def navigation():
    r = navigate()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    raw = np.linalg.norm(r["fixes"] - r["truth"][:, :3], axis=1)
    left.plot(r["time_s"], raw, "o", ms=4, color=GREY, label="position fixes, one per second")
    left.plot(r["time_s"], np.linalg.norm(r["estimate"][:, :3] - r["truth"][:, :3], axis=1), color=BLUE, lw=2, label="filter")
    left.set_ylabel("Position error (m)")
    left.set_ylim(0, 8.5)
    left.legend(frameon=False, loc="upper right")
    for i, (axis, color) in enumerate(zip("xyz", (BLUE, COPPER, GREY))):
        right.plot(r["time_s"], 1000 * r["bias_estimate"][:, i], color=color, lw=2)
        right.axhline(1000 * r["bias"][i], color=color, lw=1, ls=(0, (4, 3)))
        right.text(60.6, 1000 * r["bias"][i], axis, va="center")
    right.set_ylim(-60, 60)
    right.set_ylabel("Sensor bias: true (dashed) and found (mm/s²)")
    for ax in (left, right):
        ax.set_xlim(0, 60)
        ax.set_xlabel("Time (s)")
        ax.grid(axis="y", color=GRID, lw=0.8)
    save(fig, "navigation.png")


if __name__ == "__main__":
    any_target()
    two_controllers()
    navigation()
