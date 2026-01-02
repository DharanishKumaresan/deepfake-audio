import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNBranch(nn.Module):
    """
    CNN branch for 2D features (Mel / LFCC)
    Input shape: (B, 1, F, T)
    Output: 128-d embedding
    """
    def __init__(self, in_channels=1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1))
        )

    def forward(self, x):
        x = self.net(x)
        return x.view(x.size(0), -1)  # (B, 128)


class FusionSSLNet(nn.Module):
    """
    Mel + LFCC + Wav2Vec2 (SSL) fusion model
    """
    def __init__(self):
        super().__init__()

        # Spectrogram branches
        self.mel_branch = CNNBranch(1)
        self.lfcc_branch = CNNBranch(1)

        # SSL projection
        self.ssl_fc = nn.Sequential(
            nn.Linear(768, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128)
        )

        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(128 + 128 + 128, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 1)
        )

    def forward(self, mel, lfcc, ssl):
        mel_feat = self.mel_branch(mel)
        lfcc_feat = self.lfcc_branch(lfcc)
        ssl_feat = self.ssl_fc(ssl)

        fused = torch.cat([mel_feat, lfcc_feat, ssl_feat], dim=1)
        out = self.classifier(fused)

        return torch.sigmoid(out).squeeze(1)
