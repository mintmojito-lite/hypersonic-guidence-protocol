import numpy as np
import matplotlib.pyplot as plt
from pykalman import KalmanFilter

dt = 0.1
time = np.arange(0, 25, dt)

g = 9.81
mass = 20
thrust = 4000
Cd = 0.8
A = 0.05
rho = 1.225

velocity = 0
alt = 0
alt_true = []

for t in time:
    T = thrust if t < 10 else 0
    D = 0.5 * rho * velocity**2 * Cd * A
    a = (T - D - mass*g) / mass
    velocity += a * dt
    velocity = max(0, velocity)
    alt += velocity * dt
    alt_true.append(alt)

alt_true = np.array(alt_true)

blackout_start = 4
blackout_end = 12

alt_sensor = []
for t, h in zip(time, alt_true):
    if blackout_start < t < blackout_end:
        alt_sensor.append(np.nan)
    else:
        alt_sensor.append(h)

alt_sensor = np.array(alt_sensor)

mask = ~np.isnan(alt_sensor)

transition = np.array([[1, dt], [0, 1]])
observe = np.array([[1, 0]])

kf = KalmanFilter(
    transition_matrices=transition,
    observation_matrices=observe,
    initial_state_mean=[alt_true[0], 0]
)

state_means, _ = kf.smooth(alt_sensor)
alt_kalman = state_means[:, 0]

plt.figure(figsize=(12,6))

plt.plot(time[time < blackout_start],
         alt_true[time < blackout_start],
         'b', linewidth=2)

plt.plot(time[time > blackout_end],
         alt_true[time > blackout_end],
         'b', label="True Altitude (Physics)", linewidth=2)

plt.plot(time[(time > blackout_start) & (time < blackout_end)],
         np.full_like(time[(time > blackout_start) & (time < blackout_end)], np.nan),
         'r--', linewidth=2, label="GPS Lost (Blackout)")

plt.plot(time[(time > blackout_start) & (time < blackout_end)],
         alt_kalman[(time > blackout_start) & (time < blackout_end)],
         'g', linewidth=4, label="Kalman AI Reconstruction")

plt.title("Ghost Guidance v1 — AI Navigation During Blackout")
plt.xlabel("Time (s)")
plt.ylabel("Altitude (m)")
plt.grid(True)
plt.legend()
plt.show()

print("Ghost Guidance AI Working")
