import numpy as np

g = 9.81
rho0 = 1.225
H = 8500.0

m = 1000.0
S = 2.0
CL0 = 0.6
CD0 = 0.10

dt = 0.05
t_end = 400.0
N = int(t_end / dt)

def rho_at(alt):
    return rho0 * np.exp(-alt / H)

def simulate_glide(V0, gamma0_deg):
    x = 0.0
    z = 50000.0
    V = V0
    gamma = np.deg2rad(gamma0_deg)

    t_arr = np.zeros(N)
    x_arr = np.zeros(N)
    z_arr = np.zeros(N)
    V_arr = np.zeros(N)
    gam_arr = np.zeros(N)

    for i in range(N):
        t = i * dt
        t_arr[i] = t
        x_arr[i] = x
        z_arr[i] = z
        V_arr[i] = V
        gam_arr[i] = gamma

        if z <= 0:
            z_arr[i:] = 0
            break

        rho = rho_at(z)
        q = 0.5 * rho * V**2

        L = q * S * CL0
        D = q * S * CD0

        dxdt = V * np.cos(gamma)
        dzdt = V * np.sin(gamma)
        dVdt = -D/m - g*np.sin(gamma)
        dgamdt = (L/(m*V)) - g*np.cos(gamma)/V

        x += dxdt * dt
        z += dzdt * dt
        V += dVdt * dt
        gamma += dgamdt * dt

    return t_arr, x_arr, z_arr, V_arr, gam_arr

V0_values = np.linspace(3500.0, 4500.0, 5)
gamma0_values = np.linspace(-8.0, -2.0, 5)

all_t = []
all_x = []
all_z = []
all_V = []
all_gamma = []

for V0 in V0_values:
    for g0 in gamma0_values:
        t_arr, x_arr, z_arr, V_arr, gam_arr = simulate_glide(V0, g0)
        all_t.append(t_arr)
        all_x.append(x_arr)
        all_z.append(z_arr)
        all_V.append(V_arr)
        all_gamma.append(gam_arr)

all_t = np.array(all_t, dtype=np.float32)
all_x = np.array(all_x, dtype=np.float32)
all_z = np.array(all_z, dtype=np.float32)
all_V = np.array(all_V, dtype=np.float32)
all_gamma = np.array(all_gamma, dtype=np.float32)

np.savez("ghost_dataset.npz",
         t=all_t,
         x=all_x,
         z=all_z,
         V=all_V,
         gamma=all_gamma,
         dt=dt)

print("Ghost dataset created:")
print("   trajectories:", all_t.shape[0])
print("   time steps per traj:", all_t.shape[1])
print("   saved as: ghost_dataset.npz")
