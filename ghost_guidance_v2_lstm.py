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
vel_list = []

for t in time:
    T = thrust if t < 10 else 0
    D = 0.5 * rho * velocity**2 * Cd * A
    a = (T - D - mass*g) / mass
    velocity += a * dt
    velocity = max(0, velocity)
    alt += velocity * dt
    alt_true.append(alt)
    vel_list.append(velocity)

alt_true = np.array(alt_true)
vel_list = np.array(vel_list)

blackout_start = 4
blackout_end = 12

alt_obs = alt_true.copy()
for i, t in enumerate(time):
    if blackout_start < t < blackout_end:
        alt_obs[i] = np.nan

seq_len = 10
X, Y = [], []

for i in range(len(time) - seq_len):
    if not np.isnan(alt_obs[i:i+seq_len]).any():
        X.append(np.column_stack((alt_obs[i:i+seq_len], vel_list[i:i+seq_len])))
        Y.append(alt_true[i+seq_len])

X = np.array(X, dtype=np.float32)
Y = np.array(Y, dtype=np.float32)

X_t = torch.tensor(X)
Y_t = torch.tensor(Y).view(-1, 1)

class LSTMNav(nn.Module):
    def __init__(self):
        super(LSTMNav, self).__init__()
        self.lstm = nn.LSTM(input_size=2, hidden_size=64, num_layers=2, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = LSTMNav()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

epochs = 300
for e in range(epochs):
    model.train()
    pred = model(X_t)
    loss = loss_fn(pred, Y_t)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if e % 50 == 0:
        print(f"Epoch {e}/{epochs} - Loss: {loss.item():.4f}")

print("Training Done")

pred_lstm = alt_obs.copy()

for i in range(len(time) - seq_len):
    if blackout_start < time[i+seq_len] < blackout_end:
        seq = np.column_stack((pred_lstm[i:i+seq_len], vel_list[i:i+seq_len]))
        seq_t = torch.tensor(seq, dtype=torch.float32).unsqueeze(0)
        pred_lstm[i+seq_len] = model(seq_t).item()

plt.figure(figsize=(12,6))
plt.plot(time, alt_true, 'b', label="True Altitude")
plt.plot(time, alt_obs, 'r--', label="GPS Lost")
plt.plot(time, pred_lstm, 'g', linewidth=3, label="LSTM AI")
plt.xlabel("Time (s)")
plt.ylabel("Altitude (m)")
plt.title("Ghost Guidance v2 — Neural AI During GPS Blackout")
plt.grid(True)
plt.legend()
plt.show()

print("Ghost LSTM Navigation Complete")
