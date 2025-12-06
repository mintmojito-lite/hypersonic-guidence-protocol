import numpy as np
import matplotlib.pyplot as plt

g = 9.81
rho0 = 1.225
H = 8500.0

m = 1000.0
S = 2.0
CL0 = 0.4
CD0 = 0.10
CL_alpha = 0.4

x0 = 0.0
z0 = 50000.0
V0 = 4000.0
gamma0 = -5.0*np.pi/180.0

dt = 0.05
t_end = 400.0
N = int(t_end/dt)

t_arr = np.zeros(N)
x_arr = np.zeros(N)
z_arr = np.zeros(N)
V_arr = np.zeros(N)
gamma_arr = np.zeros(N)
z_ref_arr = np.zeros(N)

def rho_at(alt):
    return rho0 * np.exp(-alt / H)

def z_ref(x_km):
    return 80_000.0 - 10.0 * x_km

K_alt = 1e-4
K_gamma = 4.0

x = x0
z = z0
V = V0
gamma = gamma0

for i in range(N):
    t = i * dt
    t_arr[i] = t
    x_arr[i] = x
    z_arr[i] = z
    V_arr[i] = V
    gamma_arr[i] = gamma

    x_km = x / 1000.0

    if z <= 0:
        z_arr[i:] = 0
        break

    zref = z_ref(x_km)
    z_ref_arr[i] = zref

    alt_err = zref - z
    gamma_cmd = -2.0*np.pi/180.0 + K_alt * alt_err

    gamma_err = gamma_cmd - gamma
    CL = CL0 + K_gamma * gamma_err
    CL = np.clip(CL, -0.5, 1.5)

    CD = CD0 + 0.3 * CL**2

    rho = rho_at(z)
    q = 0.5 * rho * V**2
    L = q * S * CL
    D = q * S * CD

    dxdt = V * np.cos(gamma)
    dzdt = V * np.sin(gamma)
    dVdt = -D/m - g*np.sin(gamma)
    dgamdt = (L/(m*V)) - g*np.cos(gamma)/V

    x += dxdt * dt
    z += dzdt * dt
    V += dVdt * dt
    gamma += dgamdt * dt

plt.figure(figsize=(10,5))
plt.plot(x_arr/1000.0, z_arr/1000.0, label="Actual Path")
plt.plot(x_arr/1000.0, z_ref_arr/1000.0, 'r--', label="Reference Path")
plt.xlabel("Downrange (km)")
plt.ylabel("Altitude (km)")
plt.title("Hypersonic Glide - Aggressive GNC Tracking (Planar)")
plt.grid(True)
plt.legend()
plt.show()

plt.figure(figsize=(10,5))
plt.plot(t_arr, V_arr)
plt.xlabel("Time (s)")
plt.ylabel("Speed (m/s)")
plt.title("Speed vs Time")
plt.grid(True)
plt.show()

print("GNC v1 simulation complete")
