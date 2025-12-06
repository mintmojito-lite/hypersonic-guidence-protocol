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

x = 0.0
z = 50000.0
V = 4000.0
gamma = -5*np.pi/180.0

x_est = x
z_est = z
V_est = V
gamma_est = gamma

dt = 0.05
t_end = 400
N = int(t_end/dt)

t_arr = []
z_true_arr = []
z_est_arr = []
z_ref_arr = []
blackout_flag = []

def rho_at(alt): return rho0 * np.exp(-alt/H)
def z_ref(x_km): return 80000 - 10*x_km

blackout_start = 200_000.0
blackout_end   = 700_000.0

K_alt = 1e-4
K_gamma = 4.0

for i in range(N):
    t = i*dt
    t_arr.append(t)

    if z <= 0: break

    x_km = x/1000.0
    z_ref_val = z_ref(x_km)
    z_ref_arr.append(z_ref_val)

    alt_err = z_ref_val - z_est
    gamma_cmd = -2*np.pi/180.0 + K_alt * alt_err

    gamma_err = gamma_cmd - gamma_est
    CL = CL0 + K_gamma * gamma_err
    CL = np.clip(CL, -0.5, 1.5)

    CD = CD0 + 0.3 * CL**2

    rho = rho_at(z)
    q = 0.5*rho*V**2
    L = q*S*CL
    D = q*S*CD

    dxdt = V*np.cos(gamma)
    dzdt = V*np.sin(gamma)
    dVdt = -D/m - g*np.sin(gamma)
    dgamdt = (L/(m*V)) - g*np.cos(gamma)/V

    x += dxdt * dt
    z += dzdt * dt
    V += dVdt * dt
    gamma += dgamdt * dt

    z_true_arr.append(z)

    if blackout_start < x < blackout_end:
        blackout_flag.append(1)

        x_est += dxdt * dt
        z_est += dzdt * dt
        V_est += dVdt * dt
        gamma_est += dgamdt * dt

    else:
        blackout_flag.append(0)

        z_est = z
        x_est = x
        V_est = V
        gamma_est = gamma

    z_est_arr.append(z_est)

plt.figure(figsize=(12,6))

plt.plot(np.array(t_arr), np.array(z_true_arr)/1000.0, label="True Altitude")
plt.plot(np.array(t_arr), np.array(z_ref_arr)/1000.0, 'r--', label="Reference")
plt.plot(np.array(t_arr), np.array(z_est_arr)/1000.0, 'g', label="Estimated Alt (Ghost DR)")
plt.fill_between(t_arr, 0, 100, where=np.array(blackout_flag)==1, color='black', alpha=0.15, label="GPS Blackout")

plt.xlabel("Time (s)")
plt.ylabel("Altitude (km)")
plt.title("Ghost GNC v2 — Hypersonic Glide under EXTREME GPS Blackout")
plt.legend()
plt.grid(True)
plt.show()

print("Ghost Long Blackout GNC Simulation Complete")
