#!/usr/bin/env python3
"""
scripts/asvspoof_to_spectrograms.py

Usage examples (from project root):
python scripts/asvspoof_to_spectrograms.py --asv-root datasets/asvspoof --protocol-folder datasets/asvspoof/ASVspoof2019_LA_cm_protocols --out data/spec --subset train
python scripts/asvspoof_to_spectrograms.py --asv-root datasets/asvspoof --protocol-folder datasets/asvspoof/ASVspoof2019_LA_cm_protocols --out data/spec --subset dev
python scripts/asvspoof_to_spectrograms.py --asv-root datasets/asvspoof --protocol-folder datasets/asvspoof/ASVspoof2019_LA_cm_protocols --out data/spec --subset eval

What it does:
- Parses protocol file(s) to get uttid -> label (bona/spoof)
- Finds audio files in ASVspoof folders (train/dev/eval)
- Loads, resamples to target_sr, pads/truncates to duration
- Computes log-mel spectrogram (n_mels, n_fft, hop_length)
- Saves normalized spectrogram as .npy; optionally saves .png for inspection
"""
import os
import argparse
from glob import glob
from pathlib import Path
import soundfile as sf
import numpy as np
import librosa
import warnings
import sys
warnings.filterwarnings("ignore")

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def load_audio_fix(path, sr=16000, duration=4.0):
    x, orig_sr = sf.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if orig_sr != sr:
        x = librosa.resample(x.astype(float), orig_sr, sr)
    target_len = int(sr * duration)
    if len(x) < target_len:
        x = np.pad(x, (0, target_len - len(x)))
    else:
        x = x[:target_len]
    return x.astype(np.float32)

def make_mel(x, sr=16000, n_mels=80, n_fft=1024, hop_length=256):
    S = librosa.feature.melspectrogram(y=x, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length, power=2.0)
    S_db = librosa.power_to_db(S, ref=np.max)
    return S_db

def parse_cm_protocol(protocol_path):
    """
    Parse a CM (countermeasure) protocol file. ASVspoof CM protocol lines contain the uttid and a label token.
    We return list of (uttid, label) where label is 'real' or 'fake'.
    """
    out = []
    with open(protocol_path, 'r', encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if not line or line.startswith('#'):
                continue
            tok = line.split()
            # ASVspoof CM protocol format example (train/dev): uttid <some fields> bona/spoof
            uttid = tok[0]
            # attempt to locate bona/bonafide/genuine or spoof in tokens
            label = None
            for t in tok:
                lt = t.lower()
                if lt.startswith('bon') or 'genuine' in lt:
                    label = 'real'; break
                if 'spoof' in lt or 'fake' in lt:
                    label = 'fake'; break
            if label is None:
                # fallback: last token
                last = tok[-1].lower()
                if 'bon' in last or 'genuine' in last:
                    label = 'real'
                elif 'spoof' in last or 'fake' in last:
                    label = 'fake'
                else:
                    label = 'unknown'
            out.append((uttid, label))
    return out

def find_audio(asv_root, uttid):
    """
    Search common ASVspoof subfolders for uttid.* (wav/flac). Return first match.
    """
    patterns = [
        f"**/{uttid}.*",
        f"**/{uttid}.*",  # redundant but explicit
    ]
    for pat in patterns:
        matches = glob(os.path.join(asv_root, pat), recursive=True)
        if matches:
            # prefer wav or flac
            for m in matches:
                if m.lower().endswith('.wav') or m.lower().endswith('.flac'):
                    return m
            return matches[0]
    return None

def process_set(asv_root, protocol_folder, out_root, subset,
                sr=16000, duration=4.0, n_mels=80, n_fft=1024, hop=256, save_png=True):
    """
    subset: 'train', 'dev', or 'eval'
    protocol_folder: contains CM protocol files like ASVspoof2019.LA.cm.train.trn.txt etc.
    """
    ensure_dir(out_root)
    # find relevant protocol file for the subset
    # common naming: ASVspoof2019.LA.cm.dev.trl.txt or similar; we'll search for files containing subset name
    prot_files = sorted(glob(os.path.join(protocol_folder, f"*{subset}*.txt")))
    if len(prot_files) == 0:
        # sometimes naming differs; list all files and pick those with 'cm' and subset string
        all_files = sorted(glob(os.path.join(protocol_folder, "*.txt")))
        prot_files = [p for p in all_files if ('cm' in p.lower() or 'protocol' in p.lower()) and (subset in p.lower())]
    if len(prot_files) == 0:
        print("No protocol files matching subset found in", protocol_folder, "Searched for:", subset)
        print("Protocol folder contents:")
        for f in sorted(glob(os.path.join(protocol_folder, "*"))):
            print("  ", os.path.basename(f))
        sys.exit(1)

    print("Using protocol file(s):")
    for p in prot_files:
        print("  ", p)

    # parse all protocol entries
    pairs = []
    for p in prot_files:
        pairs.extend(parse_cm_protocol(p))
    print("Total protocol lines parsed:", len(pairs))

    missing = 0
    processed = 0
    for uttid, label in pairs:
        # find audio file under asv_root, restricted to the subset path if present
        # ASVspoof files are usually under folders ASVspoof2019_LA_train, _dev, _eval
        # try subset-specific folder first
        candidate = find_audio(os.path.join(asv_root), uttid)
        if candidate is None:
            missing += 1
            # don't spam for each missing; continue
            continue
        try:
            x = load_audio_fix(candidate, sr=sr, duration=duration)
            S_db = make_mel(x, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop)
            S_norm = (S_db - S_db.mean()) / (S_db.std() + 1e-9)
            # save path: out_root/subset/label/uttid.npy
            out_dir = os.path.join(out_root, subset, label)
            ensure_dir(out_dir)
            out_path = os.path.join(out_dir, f"{uttid}.npy")
            np.save(out_path, S_norm.astype(np.float32))
            # optional PNG for quick visual check
            if save_png:
                try:
                    import matplotlib.pyplot as plt
                    import librosa.display
                    png_dir = os.path.join(out_root, subset, label, "pngs")
                    ensure_dir(png_dir)
                    png_path = os.path.join(png_dir, f"{uttid}.png")
                    plt.figure(figsize=(3,3))
                    plt.axis('off')
                    librosa.display.specshow(S_db, sr=sr, hop_length=hop, x_axis=None, y_axis=None)
                    plt.tight_layout(pad=0)
                    plt.savefig(png_path, bbox_inches='tight', pad_inches=0)
                    plt.close()
                except Exception as e:
                    # not fatal
                    pass
            processed += 1
            if processed % 200 == 0:
                print("Processed", processed, "files...")
        except Exception as e:
            print("Failed", uttid, "->", candidate, "error:", e)
    print("Done. Processed:", processed, "Missing:", missing)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--asv-root", required=True, help="Path to top-level folder containing extracted ASVspoof2019_LA_* folders")
    p.add_argument("--protocol-folder", required=True, help="Path to ASVspoof2019_LA_cm_protocols (folder with protocol *.txt files)")
    p.add_argument("--out", required=True, help="Output folder for spectrograms (e.g. data/spec)")
    p.add_argument("--subset", choices=['train','dev','eval'], required=True, help="Which subset to process")
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--duration", type=float, default=4.0)
    p.add_argument("--n-mels", type=int, default=80)
    p.add_argument("--n-fft", type=int, default=1024)
    p.add_argument("--hop", type=int, default=256)
    p.add_argument("--no-png", dest="save_png", action="store_false", help="Do not save png images")
    args = p.parse_args()
    process_set(args.asv_root, args.protocol_folder, args.out, args.subset,
                sr=args.sr, duration=args.duration, n_mels=args.n_mels, n_fft=args.n_fft, hop=args.hop, save_png=args.save_png)
