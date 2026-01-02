# src/train_npy.py
import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_curve

def spec_augment(x, freq_mask=10, time_mask=20):
    # x shape: (B, 1, F, T)
    B, C, F, T = x.shape
    for i in range(B):
        # Frequency mask
        f = torch.randint(0, freq_mask, (1,)).item()
        f0 = torch.randint(0, max(1, F - f), (1,)).item()
        x[i, :, f0:f0+f, :] = 0

        # Time mask
        t = torch.randint(0, time_mask, (1,)).item()
        t0 = torch.randint(0, max(1, T - t), (1,)).item()
        x[i, :, :, t0:t0+t] = 0
    return x


# ------------------------
# Dataset
# ------------------------
class MelNPYDataset(Dataset):
    def __init__(self, root, subset="train"):
        self.items = []
        base = os.path.join(root, subset)
        for label_name in ["real", "fake"]:
            label = 0 if label_name == "real" else 1
            folder = os.path.join(base, label_name)
            for f in os.listdir(folder):
                if f.endswith(".npy"):
                    self.items.append((os.path.join(folder, f), label))
        if len(self.items) == 0:
            raise RuntimeError("No .npy files found in dataset")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        x = np.load(path).astype(np.float32)     # (n_mels, T)
        x = torch.from_numpy(x).unsqueeze(0)     # (1, n_mels, T)
        return x, torch.tensor(label, dtype=torch.float32)

# ------------------------
# Model (simple but strong)
# ------------------------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(128, 1)

    def forward(self, x):
        x = self.net(x)
        x = x.view(x.size(0), -1)
        return torch.sigmoid(self.fc(x)).squeeze(1)

# ------------------------
# Metrics
# ------------------------
def compute_eer(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return max(fpr[idx], fnr[idx])

# ------------------------
# Training
# ------------------------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_ds = MelNPYDataset(args.data_root, "train")
    dev_ds   = MelNPYDataset(args.data_root, "dev")

    train_loader = DataLoader(
    train_ds,
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=4,
    pin_memory=True
)

    dev_loader = DataLoader(
    dev_ds,
    batch_size=args.batch_size,
    num_workers=4,
    pin_memory=True
)
    model = CNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCELoss()

    best_eer = 1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        t0 = time.time()

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            if model.training:
                x = spec_augment(x)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)

        train_loss = total_loss / len(train_loader.dataset)

        model.eval()
        scores, labels = [], []
        with torch.no_grad():
            for x, y in dev_loader:
                x = x.to(device)
                out = model(x).cpu().numpy().tolist()
                scores += out
                labels += y.numpy().tolist()

        eer = compute_eer(np.array(labels), np.array(scores))
        print(f"Epoch {epoch}/{args.epochs}  loss={train_loss:.4f}  val_eer={eer:.4f}  time={time.time()-t0:.1f}s")

        if eer < best_eer:
            best_eer = eer
            os.makedirs("outputs/checkpoints", exist_ok=True)
            torch.save(model.state_dict(), "outputs/checkpoints/best_mel_only.pth")
            print("Saved best_mel_only.pth")

    print("Done. Best EER:", best_eer)

# ------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/spec")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    main(args)
