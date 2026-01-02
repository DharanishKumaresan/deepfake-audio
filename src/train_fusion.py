# src/train_fusion.py
import argparse, os, time
import torch, numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve
from dataset_fusion import FusionDataset
from model_fusion import FusionModel

def compute_eer(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return max(fpr[idx], fnr[idx])

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    train_ds = FusionDataset(spec_root=args.spec_root, asv_root=args.asv_root, subset="train",
                             cache_embeddings=args.cache_embeddings, device=str(device))
    val_ds = FusionDataset(spec_root=args.spec_root, asv_root=args.asv_root, subset="dev",
                           cache_embeddings=args.cache_embeddings, device=str(device))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = FusionModel(wav2vec_dim=768, cnn_out=256, hidden=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    criterion = torch.nn.BCELoss()
    best_eer = 1.0
    for epoch in range(1, args.epochs+1):
        model.train()
        running_loss = 0.0
        t0 = time.time()
        for spec, emb, lab in train_loader:
            spec = spec.to(device)
            emb = emb.to(device)
            lab = lab.to(device)
            opt.zero_grad()
            out = model(spec, emb)
            loss = criterion(out, lab)
            loss.backward()
            opt.step()
            running_loss += loss.item() * spec.size(0)
        train_loss = running_loss / len(train_loader.dataset)
        model.eval()
        scores, labels = [], []
        with torch.no_grad():
            for spec, emb, lab in val_loader:
                spec = spec.to(device)
                emb = emb.to(device)
                out = model(spec, emb).cpu().numpy().tolist()
                scores += out
                labels += lab.numpy().tolist()
        eer = compute_eer(np.array(labels), np.array(scores))
        print(f"Epoch {epoch}/{args.epochs} loss={train_loss:.4f} val_eer={eer:.4f} time={(time.time()-t0):.1f}s")
        if eer < best_eer:
            best_eer = eer
            os.makedirs("outputs/checkpoints", exist_ok=True)
            torch.save(model.state_dict(), "outputs/checkpoints/best_fusion.pth")
            print("Saved checkpoint best_fusion.pth")
    print("Done. Best EER:", best_eer)

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--spec-root", default="data/spec")
    p.add_argument("--asv-root", default="datasets/asvspoof")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--cache-embeddings", action="store_true", help="cache wav2vec embeddings in RAM")
    args = p.parse_args()
    train(args)
