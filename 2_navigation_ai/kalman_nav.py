import numpy as np
import matplotlib.pyplot as plt
from pykalman import KalmanFilter
import pickle

data = pickle.load(open("../1_simulation/blackout_data.pkl", "rb"))

time = data["time"]
alt_true = data["alt_true"]
alt_sensor = data["alt_sensor"]

mask = ~np.isnan(alt_sensor)

dt = time[1] - time[0]
transition_matrix = [[1, dt], [0, 1]]
observation_matrix = [[1, 0]]

kf = KalmanFilter(
    transition_matrices=transition_matrix,
    observation_matrices=observation_matrix,
    initial_state_mean=[alt_sensor[mask][0], 0],
)

state_means, _ = kf.smooth(alt_sensor)
alt_kalman = state_means[:, 0]

plt.figure(figsize=(12,6))
plt.plot(time, alt_true, label="True Altitude")
plt.plot(time, alt_sensor, "r--", label="GPS Lost")
plt.plot(time, alt_kalman, "g-", label="Kalman Estimate")
plt.title("Ghost Navigation v1: Kalman Dead-Reckoning")
plt.xlabel("Time (s)")
plt.ylabel("Altitude (m)")
plt.grid(True)
plt.legend()
plt.show()

print("Kalman AI Complete")
