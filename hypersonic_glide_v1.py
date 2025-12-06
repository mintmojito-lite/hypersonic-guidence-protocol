import numpy as np
import matplotlib.pyplot as plt

g = 9.81
rho0 = 1.225
H = 8500.0
m = 1000.0
S = 2.0
CL = 0.6
CD = 0.1

x0 = 0.0
z0 = 50000.0
V0 = 4000.0
gamma0 = -5.0*np.pi/180.0

dt = 0.05
t_end = 400.0
N = int(t_end / dt)

t_arr = np.zeros(N)
x_arr = np.zeros(N)
z_arr = np.zeros(N)
V_arr = np.zeros(N)
gamma_arr = np.zeros(N)


z = z0
V = V0
gamma = gamma0

def atmosphere_density(alt):
    return rho0 * np.exp(-alt / H)

for i in range(N):
    t_arr[i] = i*dt
    x_arr[i] = x
    z_arr[i] = z
    V_arr[i] = V
    gamma_arr[i] = gamma

    if z <= 0:
        break

    rho = atmosphere_density(z)
    q = 0.5 * rho * V**2
    L = q * S * CL
    D = q * S * CD

    dxdt = V * np.cos(gamma)
    dzdt = V * np.sin(gamma)
    dVdt = -D/m - g*np.sin(gamma)
    dgamdt = (L/(m*V)) - (g*np.cos(gamma)/V)

    x += dxdt * dt
    z += dzdt * dt
    V += dVdt * dt
    gamma += dgamdt * dt

plt.figure(figsize=(10,5))
plt.plot(x_arr/1000.0, z_arr/1000.0)
plt.xlabel("Downrange (km)")
plt.ylabel("Altitude (km)")
plt.title("Hypersonic Glide Trajectory (Planar, v1)")
plt.grid(True)
plt.show()

plt.figure(figsize=(10,5))
plt.plot(t_arr, V_arr)
plt.xlabel("Time (s)")
plt.ylabel("Speed (m/s)")
plt.title("Speed vs Time")
plt.grid(True)
plt.show()

print("Hypersonic glide simulation complete")
plt.ylabel("Altitude (km)")
