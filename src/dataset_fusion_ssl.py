import os
import numpy as np
import torch
from torch.utils.data import Dataset

class FusionSSLDataset(Dataset):
    def __init__(self, mel_root, lfcc_root, ssl_root, subset):
        self.items = []

        for label, name in [(0,"real"),(1,"fake")]:
            mel_dir = os.path.join(mel_root, subset, name)
            lfcc_dir = os.path.join(lfcc_root, subset, name)

            for f in os.listdir(mel_dir):
                if not f.endswith(".npy"):
                    continue
                utt = f.replace(".npy", "")
                self.items.append((
                    os.path.join(mel_dir, f),
                    os.path.join(lfcc_dir, f),
                    os.path.join(ssl_root, subset, f"{utt}.npy"),
                    label
                ))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        mel_p, lfcc_p, ssl_p, y = self.items[idx]

        mel  = torch.from_numpy(np.load(mel_p)).unsqueeze(0)
        lfcc = torch.from_numpy(np.load(lfcc_p)).unsqueeze(0)
        ssl  = torch.from_numpy(np.load(ssl_p))

        return mel.float(), lfcc.float(), ssl.float(), torch.tensor(y, dtype=torch.float32)
