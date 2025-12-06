import numpy as np
import torch
import matplotlib.pyplot as plt

checkpoint = torch.load("ghost_brain.pt", map_location="cpu")
from torch import nn

class GhostNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    def forward(self, v, g):
        return self.net(torch.cat([v, g], dim=-1))

model = GhostNet()
model.load_state_dict(checkpoint["model"])
model.eval()

V_mean, V_std = checkpoint["V_mean"], checkpoint["V_std"]
g_mean, g_std = checkpoint["g_mean"], checkpoint["g_std"]

g = 9.81
rho0 = 1.225
H = 8500.0
m = 1000.0
S = 2.0
CL0 = 0.4
CD0 = 0.10
dt = 0.05
t_end = 400
N = int(t_end/dt)

def rho_at(z): return rho0 * np.exp(-z/H)
def z_ref(xkm): return 80000 - 10*xkm

x, z, V = 0.0, 50000.0, 4000.0
gamma = -5*np.pi/180.0

x_est, z_est, V_est, gamma_est = x, z, V, gamma

time, z_true_list, z_est_list, z_ref_list, blackout_list = [], [], [], [], []

K_alt = 1e-4
K_gamma = 4.0

blackout_start = 200000.0
blackout_end = 700000.0

print("\n Running Ghost GNC v3...\n")

for i in range(N):
    t = i * dt
    time.append(t)

    if z <= 0:
        z = z_est = 0
        break

    xkm = x / 1000.0
    zref = z_ref(xkm)
    z_ref_list.append(zref)

    alt_err = zref - z_est
    gamma_cmd = -2*np.pi/180.0 + K_alt * alt_err
    gamma_err = gamma_cmd - gamma_est
    CL = np.clip(CL0 + K_gamma * gamma_err, -0.5, 1.5)
    CD = CD0 + 0.3 * CL**2

    rho = rho_at(z)
    q = 0.5 * rho * V**2
    L = q*S*CL
    D = q*S*CD

    dxdt = V*np.cos(gamma)
    dzdt = V*np.sin(gamma)
    dVdt = -D/m - g*np.sin(gamma)
    dgamdt = (L/(m*V)) - g*np.cos(gamma)/V

    x  += dxdt * dt
    z  += dzdt * dt
    V  += dVdt * dt
    gamma += dgamdt * dt

    z_true_list.append(z)

    if blackout_start < x < blackout_end:
        blackout_list.append(1)

        v_norm = torch.tensor((V_est - V_mean)/V_std, dtype=torch.float32).view(1,1)
        g_norm = torch.tensor((gamma_est - g_mean)/g_std, dtype=torch.float32).view(1,1)
        dzdt_ai = model(v_norm, g_norm).item()

        dzdt_est = dzdt_ai
        dxdt_est = V_est * np.cos(gamma_est)
        dVdt_est = dVdt

        x_est += dxdt_est * dt
        z_est += dzdt_est * dt
        V_est += dVdt_est * dt
        gamma_est += dgamdt * dt

    else:
        blackout_list.append(0)
        x_est, z_est, V_est, gamma_est = x, z, V, gamma

    z_est_list.append(z_est)

print("\n Ghost GNC v3 simulation complete\n")

plt.figure(figsize=(12,6))
plt.plot(time, np.array(z_true_list)/1000.0, label="True Altitude")
plt.plot(time, np.array(z_ref_list)/1000.0, 'r--', label="Reference")
plt.plot(time, np.array(z_est_list)/1000.0, 'g', label="Ghost Estimated Alt")
plt.fill_between(time, 0, 100, where=np.array(blackout_list)==1,
                 color='black', alpha=0.15, label="GPS Blackout")
plt.xlabel("Time (s)")
plt.ylabel("Altitude (km)")
plt.title("Ghost GNC v3 — AI-Fusion Navigation During Long Hypersonic Blackout")
plt.grid(True)
plt.legend()
plt.show()

print(" check out the graph")
