# Attitude lab: turn a spacecraft and know where it is

[![tests](https://github.com/sewonzion86/spacecraft-attitude-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/sewonzion86/spacecraft-attitude-lab/actions/workflows/tests.yml)

A small simulator that I built to learn guidance and control from the ground up: a rigid body that moves in six degrees of freedom, a motor that takes time to react, noisy sensors, two controllers and a navigation filter. Every part is checked against something known.

## Turn to any target

![Angle to the target for twelve random targets, before and after the correction](images/any_target.png)

*Twelve random targets, each 30° away. Left: my first version. Right: the corrected one.*

The first version passed all its tests, and it still had an error. It calculated the remaining turn in the axes of the outside world, but the motors sit in the axes of the body. In my test the target was the starting attitude of the world, where both are the same. With any other target the spacecraft tumbled. The lesson: test with random targets, not with the simplest one.

## Two controllers for the same turn

![Angle and torque of the PID and the LQR controller during a turn of 90 degrees](images/two_controllers.png)

| Turn of 90° | PID, tuned by hand | LQR, calculated |
|---|---:|---:|
| Below 1° after | 29.7 s | 3.7 s |

The PID controller has too little damping and swings for half a minute. The LQR controller gets its gains from the inertia of the body. It uses the motors harder at first and is done in 4 s.

## Where am I?

![Position error of the filter and the estimated sensor bias](images/navigation.png)

The accelerometer has a small constant error, and the position is measured only once per second, wrong by 2 m in each direction. A Kalman filter combines both. After 20 s the position error is 1.7 m instead of 3.6 m, and at the end the filter knows the error of the accelerometer to within 3 mm/s².

## A first hop

![Height, speed and thrust of the hop](images/hop_and_land.png)

`hop_and_land.py` flies a 5 kg vehicle straight up, lets it fall, and starts the engine again at the last sensible moment. It touches the ground with 6 cm/s.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q
python make_charts.py
python hop_and_land.py
```

| Path | Content |
|---|---|
| `aerospace_lab/sixdof.py`, `math3d.py`, `models.py` | Equations of motion, quaternions, vehicle, motor and gyro |
| `aerospace_lab/controllers.py`, `lqr.py` | PID and LQR attitude control |
| `aerospace_lab/estimation.py`, `imu.py` | Navigation filter with nine states, and the sensor model |
| `aerospace_lab/flights.py`, `monte_carlo.py` | Turns to random targets, the navigation run, flights with random inertia |
| `hop_and_land.py` | The vertical hop |
| `test_lab.py` | Eleven checks, for example free tumbling (constant angular momentum) and the exact precession of a spinning body |

## Limits

- No gravity, air or orbit in the attitude part, and no thrust that acts off-centre.
- The navigation filter takes the attitude as known. The next step is one filter for both.
- The hop is one-dimensional and has perfect sensors.

---

Sewon Zion S, B.E. Aeronautical Engineering. More projects: [github.com/sewonzion86](https://github.com/sewonzion86)
