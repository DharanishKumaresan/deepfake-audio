import torch
import torch.nn as nn

class CNNBranch(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1),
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
            nn.AdaptiveAvgPool2d((1,1))
        )

    def forward(self, x):
        x = self.net(x)
        return x.view(x.size(0), -1)

class FusionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel_branch = CNNBranch(1)
        self.lfcc_branch = CNNBranch(1)
        self.fc = nn.Linear(256, 1)

    def forward(self, mel, lfcc):
        m = self.mel_branch(mel)
        l = self.lfcc_branch(lfcc)
        x = torch.cat([m,l], dim=1)
        return torch.sigmoid(self.fc(x)).squeeze(1)
