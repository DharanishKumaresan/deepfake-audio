# src/model_fusion.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class SEBlock(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc1 = nn.Linear(ch, max(ch//r,1))
        self.fc2 = nn.Linear(max(ch//r,1), ch)
    def forward(self, x):
        # x: (B,C,H,W) or (B,C,T)
        if x.dim()==4:
            s = x.mean(-1).mean(-1)
        else:
            s = x.mean(-1)
        s = F.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s)).unsqueeze(-1).unsqueeze(-1)
        return x * s

class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)
        self.down = None
        if in_ch != out_ch:
            self.down = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        if self.down is not None:
            x = self.down(x)
        return F.relu(out + x)

class AttPool(nn.Module):
    def __init__(self, dim, att_dim=128):
        super().__init__()
        self.att = nn.Sequential(nn.Conv1d(dim, att_dim, 1), nn.Tanh(), nn.Conv1d(att_dim, 1, 1))
    def forward(self, x):
        # x: (B, C, T)
        w = self.att(x).squeeze(1)
        w = torch.softmax(w, dim=-1).unsqueeze(1)
        pooled = torch.sum(x * w, dim=-1)
        return pooled

class ResCNNBackbone(nn.Module):
    def __init__(self, in_ch=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, 32, 3, padding=1)
        self.bn = nn.BatchNorm2d(32)
        self.l1 = BasicBlock(32,64)
        self.l2 = BasicBlock(64,128)
        self.l3 = BasicBlock(128,256)
        self.pool = nn.AdaptiveAvgPool2d((1, None))
        self.att = AttPool(256)
    def forward(self, x):
        # x: (B,1,n_mels,T)
        x = F.relu(self.bn(self.conv(x)))
        x = self.l1(x)
        x = F.max_pool2d(x,(2,2))
        x = self.l2(x)
        x = F.max_pool2d(x,(2,2))
        x = self.l3(x)
        x = self.pool(x)  # (B, C, 1, T)
        x = x.squeeze(2)  # (B, C, T)
        x = self.att(x)   # (B, C)
        return x  # (B, C)

class FusionModel(nn.Module):
    def __init__(self, wav2vec_dim=768, cnn_out=256, hidden=256):
        super().__init__()
        self.cnn = ResCNNBackbone(in_ch=1)
        # combine CNN embedding (cnn_out) + wav2vec embedding (wav2vec_dim)
        self.fc1 = nn.Linear(cnn_out + wav2vec_dim, hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.head = nn.Linear(hidden, 1)
    def forward(self, spec, wav2vec_emb):
        """
        spec: (B,1,n_mels,T)
        wav2vec_emb: (B, D)
        """
        x_c = self.cnn(spec)               # (B, C)
        x_w = wav2vec_emb                  # (B, D)
        if x_w.dim()==1:
            x_w = x_w.unsqueeze(0)
        x = torch.cat([x_c, x_w.to(x_c.device)], dim=1)
        x = F.relu(self.bn(self.fc1(x)))
        out = torch.sigmoid(self.head(x)).squeeze(-1)
        return out
