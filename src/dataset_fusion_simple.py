import os
import numpy as np
import torch
from torch.utils.data import Dataset

class FusionDataset(Dataset):
    def __init__(self, mel_root, lfcc_root, subset):
        self.items = []
        # DEBUG / GENERALIZATION CHECK
        self.items = self.items[:len(self.items)//2]


        for label, name in [(0,"real"),(1,"fake")]:
            mel_dir = os.path.join(mel_root, subset, name)
            lfcc_dir = os.path.join(lfcc_root, subset, name)

            for f in os.listdir(mel_dir):
                if f.endswith(".npy"):
                    self.items.append((
                        os.path.join(mel_dir, f),
                        os.path.join(lfcc_dir, f),
                        label
                    ))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        mel_path, lfcc_path, label = self.items[idx]

        mel = torch.from_numpy(np.load(mel_path)).unsqueeze(0)    # (1,80,T)
        lfcc = torch.from_numpy(np.load(lfcc_path)).unsqueeze(0)  # (1,20,T)

        return mel.float(), lfcc.float(), torch.tensor(label, dtype=torch.float32)
