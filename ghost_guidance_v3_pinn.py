import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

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
    velocity = max(0, velocity + a*dt)
    alt = max(0, alt + velocity*dt)
    vel.append(velocity)
    alt_true.append(alt)

alt_true = np.array(alt_true, dtype=np.float32)
vel = np.array(vel, dtype=np.float32)

blackout_start = 4
blackout_end = 12
obs = alt_true.copy()
for i, t in enumerate(time):
    if blackout_start < t < blackout_end:
        obs[i] = np.nan

class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(2, 64, num_layers=2, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = PINN()
opt = torch.optim.Adam(model.parameters(), lr=0.001)
mse = nn.MSELoss()

def physics_acc(v, alt):
    return (thrust*(v>0).float() - 0.5*rho*v**2*Cd*A - mass*g) / mass

X = []
Y = []

seq = 12
for i in range(len(time)-seq):
    if not np.isnan(obs[i:i+seq]).any():
        X.append(np.column_stack((obs[i:i+seq], vel[i:i+seq])))
        Y.append(alt_true[i+seq])

X = torch.tensor(X, dtype=torch.float32)
Y = torch.tensor(Y, dtype=torch.float32).view(-1,1)
vel_t = torch.tensor(vel, dtype=torch.float32)

lam = 0.0002

for e in range(600):
    pred = model(X)
    loss_data = mse(pred, Y)

    pred_vel = torch.gradient(pred.squeeze(), spacing=(dt,))[0]
    loss_phys = mse(pred_vel, physics_acc(pred_vel, pred.squeeze()))

    loss = loss_data + lam*loss_phys

    opt.zero_grad()
    loss.backward()
    opt.step()

    if e % 100 == 0:
        print(f"EPOCH {e}: total loss={loss.item():.2f}  physics={loss_phys.item():.2f}")

print("Training Complete")

pred = obs.copy()
pred = pred.astype(np.float32)

for i in range(len(time)-seq):
    if blackout_start < time[i+seq] < blackout_end:
        inp = torch.tensor(np.column_stack((pred[i:i+seq], vel[i:i+seq])),
                           dtype=torch.float32).unsqueeze(0)
        pred[i+seq] = model(inp).item()

plt.figure(figsize=(12,6))
plt.plot(time, alt_true, 'b', label="True Altitude")
plt.plot(time, obs, 'r--', label="GPS Lost")
plt.plot(time, pred, 'g', linewidth=3, label="PINN AI (Physics-Aware)")
plt.title("Ghost Guidance v3 — Physics-Informed Navigation")
plt.xlabel("Time (s)")
plt.ylabel("Altitude (m)")
plt.grid(True)
plt.legend()
plt.show()

print("Ghost Guidance v3 (PINN) WORKING")
