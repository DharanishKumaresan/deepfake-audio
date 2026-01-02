import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve
import numpy as np
import time

from src.dataset_fusion_ssl import FusionSSLDataset
from src.model_fusion_ssl import FusionSSLNet

def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return max(fpr[i], fnr[i])

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    train_ds = FusionSSLDataset("data/spec", "data/lfcc", "data/ssl", "train")
    dev_ds   = FusionSSLDataset("data/spec", "data/lfcc", "data/ssl", "dev")

    train_dl = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=4, pin_memory=True)
    dev_dl   = DataLoader(dev_ds, batch_size=8, num_workers=4, pin_memory=True)

    model = FusionSSLNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    crit = nn.BCELoss()

    best = 1.0

    for e in range(1, 11):
        t0 = time.time()
        model.train()
        for mel, lfcc, ssl, y in train_dl:
            mel, lfcc, ssl, y = mel.to(device), lfcc.to(device), ssl.to(device), y.to(device)
            opt.zero_grad()
            out = model(mel, lfcc, ssl)
            loss = crit(out, y)
            loss.backward()
            opt.step()

        model.eval()
        scores, labels = [], []
        with torch.no_grad():
            for mel, lfcc, ssl, y in dev_dl:
                mel, lfcc, ssl = mel.to(device), lfcc.to(device), ssl.to(device)
                s = model(mel, lfcc, ssl).cpu().numpy().tolist()
                scores += s
                labels += y.numpy().tolist()

        val_eer = eer(np.array(labels), np.array(scores))
        print(f"Epoch {e} val_eer={val_eer:.4f} time={time.time()-t0:.1f}s")

        if val_eer < best:
            best = val_eer
            torch.save(model.state_dict(), "outputs/checkpoints/best_fusion_ssl.pth")
            print("Saved best SSL fusion model")

    print("Done. Best EER:", best)

if __name__ == "__main__":
    main()
