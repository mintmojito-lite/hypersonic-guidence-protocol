import numpy as np
import matplotlib.pyplot as plt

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

vel_list = []
alt_list = []

for t in time:
    if t < 10:
        T = thrust
    else:
        T = 0
    
    D = 0.5 * rho * velocity**2 * Cd * A
    
    a = (T - D - mass*g) / mass
    
    velocity += a * dt
    if velocity < 0: velocity = 0
    
    alt += velocity * dt
    if alt < 0: alt = 0
    
    vel_list.append(velocity)
    alt_list.append(alt)

alt_true = np.array(alt_list)

blackout_start = 4.0
blackout_end = 12.0

alt_sensor = []
for t, zp in zip(time, alt_true):
    if blackout_start < t < blackout_end:
        alt_sensor.append(np.nan)
    else:
        alt_sensor.append(zp)
alt_sensor = np.array(alt_sensor)

plt.figure(figsize=(12,6))
plt.plot(time, alt_true, label="True Altitude (Physics)")
plt.plot(time, alt_sensor, 'r--', label="GPS Lost (Blackout)")
plt.xlabel("Time (s)")
plt.ylabel("Altitude (m)")
plt.title("Simulated GPS Blackout During High-Speed Climb")
plt.grid(True)
plt.legend()
plt.show()

print("Simulation complete  Data ready for navigation AI.")
import pickle
pickle.dump({"time": time, "alt_true": alt_true, "alt_sensor": alt_sensor},
            open("blackout_data.pkl", "wb"))
