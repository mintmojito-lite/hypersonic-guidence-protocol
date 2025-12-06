import numpy as np
import torch
import torch.nn as nn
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
alt_true = []
vel = []

for t in time:
    T = thrust if t < 10 else 0
    D = 0.5 * rho * velocity**2 * Cd * A
    a = (T - D - mass*g) / mass
    velocity = max(0, velocity + a * dt)
    alt = max(0, alt + velocity * dt)
    alt_true.append(alt)
    vel.append(velocity)

alt_true = np.array(alt_true, dtype=np.float32)
vel = np.array(vel, dtype=np.float32)

blackout_start = 4
blackout_end = 12
obs = alt_true.copy()
for i, t in enumerate(time):
    if blackout_start < t < blackout_end:
        obs[i] = np.nan

imu_est = np.zeros_like(alt_true)
imu_est[0] = alt_true[0]

for i in range(1, len(time)):
    imu_est[i] = imu_est[i-1] + vel[i]*dt

class FusionPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(2, 64, 2, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = FusionPINN()
opt = torch.optim.Adam(model.parameters(), lr=0.001)
mse = nn.MSELoss()

seq = 12
X, Y = [], []

for i in range(len(time) - seq):
    if not np.isnan(obs[i:i+seq]).any():
        X.append(np.column_stack((obs[i:i+seq], vel[i:i+seq])))
        Y.append(alt_true[i+seq])

X = torch.tensor(np.array(X), dtype=torch.float32)
Y = torch.tensor(np.array(Y), dtype=torch.float32).view(-1,1)

def physics_alt(vel_prev, vel_now):
    return (vel_prev + vel_now)*0.5 * dt

lam = 0.001

for e in range(450):
    pred = model(X)
    loss_data = mse(pred, Y)

    vel_pred = torch.gradient(pred.squeeze(), spacing=(dt,))[0]
    phys_loss = mse(pred.squeeze(), physics_alt(vel_pred, vel_pred))

    loss = loss_data + lam * phys_loss

    opt.zero_grad()
    loss.backward()
    opt.step()

    if e % 100 == 0:
        print(f"Epoch {e}: Loss={loss.item():.2f} | Phys={phys_loss.item():.2f}")

print("Training Complete")

fusion_alt = imu_est.copy()

for i in range(len(time) - seq):
    if blackout_start < time[i+seq] < blackout_end:
        seq_data = np.column_stack((fusion_alt[i:i+seq], vel[i:i+seq]))
        pred = model(torch.tensor(seq_data, dtype=torch.float32).unsqueeze(0)).item()
        fusion_alt[i+seq] = 0.7 * pred + 0.3 * imu_est[i+seq]

plt.figure(figsize=(12,6))
plt.plot(time, alt_true, 'b', label="True Altitude")
plt.plot(time, obs, 'r--', label="GPS Lost")
plt.plot(time, fusion_alt, 'g-', linewidth=3, label="Hybrid AI (Fusion)")
plt.title("Ghost Guidance v4 — Hybrid Physics + IMU Fusion")
plt.xlabel("Time (s)")
plt.ylabel("Altitude (m)")
plt.legend()
plt.grid(True)
plt.show()

print("Ghost Navigation v4 Fusion COMPLETE")
