from pathlib import Path

G, MASS, THRUST = 9.81, 5.0, 70.0
CLIMB_S, MARGIN, DT = 5.0, 1.2, 0.01


def fly():
    brake = THRUST / MASS - G
    time, height, speed, burning = 0.0, 10.0, 4.0, False
    log = []
    while height > 0.001 and time < 30:
        if burning and speed >= 0:
            burning = False
        if speed < 0 and height <= MARGIN * speed ** 2 / (2 * brake):
            burning = True
        if time < CLIMB_S:
            thrust = THRUST
        elif burning:
            thrust = min(THRUST, MASS * (G + speed ** 2 / (2 * height)))
        else:
            thrust = 0.0
        speed += (thrust / MASS - G) * DT
        height += speed * DT
        time += DT
        log.append((time, height, speed, thrust))
    return log


def draw(log, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from make_charts import BLUE, COPPER, GRID, INK
    t, h, v, f = zip(*log)
    fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True, layout="constrained")
    for ax, y, label, color in zip(axes, (h, v, f), ("Height (m)", "Speed (m/s)", "Thrust (N)"), (BLUE, BLUE, COPPER)):
        ax.plot(t, y, color=color, lw=2)
        ax.set_ylabel(label)
        ax.grid(axis="y", color=GRID, lw=0.8)
    axes[1].axhline(0, color=INK, lw=0.8)
    axes[2].set_xlabel("Time (s)")
    axes[2].set_xlim(0, t[-1])
    fig.savefig(path, dpi=170, facecolor="white")


if __name__ == "__main__":
    log = fly()
    start = next(row for row in log if row[0] > CLIMB_S + 0.05 and row[3] > 0)
    print(f"highest point {max(r[1] for r in log):.1f} m, engine on again at {start[1]:.1f} m and {start[2]:.1f} m/s, touchdown after {log[-1][0]:.1f} s with {log[-1][2]:.2f} m/s")
    draw(log, Path(__file__).resolve().parent / "images" / "hop_and_land.png")
