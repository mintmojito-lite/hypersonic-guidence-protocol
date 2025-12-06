import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

device = "cpu"

print("Loading dataset...")
data = np.load("ghost_dataset.npz")
z_data = data["z"]
V_data = data["V"]
gamma_data = data["gamma"]
dt = float(data["dt"])

z_tensor = torch.tensor(z_data, dtype=torch.float32, device=device)
V_tensor = torch.tensor(V_data, dtype=torch.float32, device=device)
gamma_tensor = torch.tensor(gamma_data, dtype=torch.float32, device=device)

V_mean, V_std = V_tensor.mean(), V_tensor.std()
g_mean, g_std = gamma_tensor.mean(), gamma_tensor.std()

V_norm = (V_tensor - V_mean) / V_std
gamma_norm = (gamma_tensor - g_mean) / g_std

dzdt_tensor = (z_tensor[:, 1:] - z_tensor[:, :-1]) / dt

V_flat = V_norm[:, :-1].reshape(-1, 1)
gamma_flat = gamma_norm[:, :-1].reshape(-1, 1)
dzdt_flat = dzdt_tensor.reshape(-1, 1)

print(f"Training samples: {V_flat.shape[0]:,}")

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

model = GhostNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

epochs = 400
loss_list = []

print("Training Ghost Brain...")

for ep in range(epochs):
    optimizer.zero_grad()

    pred = model(V_flat, gamma_flat)
    loss = loss_fn(pred, dzdt_flat)

    loss.backward()
    optimizer.step()
    
    loss_list.append(loss.item())
    if ep % 50 == 0:
        print(f"Epoch {ep}/{epochs} - Loss: {loss.item():.6f}")

print("Training Complete")

torch.save({
    "model": model.state_dict(),
    "V_mean": V_mean,
    "V_std": V_std,
    "g_mean": g_mean,
    "g_std": g_std
}, "ghost_brain.pt")

print("Ghost Brain Saved -> ghost_brain.pt")

plt.figure(figsize=(10,4))
plt.plot(loss_list)
plt.title("Ghost Brain Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()
