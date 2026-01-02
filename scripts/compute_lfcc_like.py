#!/usr/bin/env python3
"""
Compute a linear-frequency (LFCC-like) log-spectrogram and save as .npy next to your mel .npy files.

Usage (from project root C:\deepfake_detector):
python scripts/compute_lfcc_like.py --asv-root datasets/asvspoof --protocol-folder datasets/asvspoof/ASVspoof2019_LA_cm_protocols --out data/spec --subset train

This will produce files like:
data/spec/train/real/<uttid>.npy   # mel (existing)
data/spec/train/real/<uttid>_lfcc.npy  # new linear-log spectrogram (same shape as mel)
"""
import os, argparse, sys
from glob import glob
from pathlib import Path
import soundfile as sf
import numpy as np
import librosa
import warnings
warnings.filterwarnings("ignore")

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def load_fix(path, sr=16000, duration=4.0):
    x, orig_sr = sf.read(path)
    if x.ndim>1: x = x.mean(axis=1)
    if orig_sr != sr:
        x = librosa.resample(x.astype(float), orig_sr, sr)
    target_len = int(sr*duration)
    if len(x) < target_len:
        x = np.pad(x, (0, target_len-len(x)))
    else:
        x = x[:target_len]
    return x.astype(np.float32)

def make_linear_log_spec(x, sr=16000, n_fft=1024, hop_length=256, n_mels=80):
    # compute power spectrogram (linear freq)
    S = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop_length))**2  # shape: (n_freq_bins, T)
    # convert to log scale
    S_db = librosa.power_to_db(S, ref=np.max)
    # resample frequency axis to n_mels rows to match mel height (linear-frequency)
    # axis 0 is frequency; we resample each column across freq bins to n_mels
    # use numpy.interp by computing new freq indices
    old_bins = S_db.shape[0]
    T = S_db.shape[1]
    # create new array
    new = np.zeros((n_mels, T), dtype=np.float32)
    old_idx = np.linspace(0, old_bins-1, old_bins)
    new_idx = np.linspace(0, old_bins-1, n_mels)
    for t in range(T):
        new[:, t] = np.interp(new_idx, old_idx, S_db[:, t])
    return new

def find_audio(asv_root, uttid):
    matches = glob(os.path.join(asv_root, "**", f"{uttid}.*"), recursive=True)
    if matches:
        for m in matches:
            if m.lower().endswith(('.wav','.flac')):
                return m
        return matches[0]
    # try relaxed numeric search
    import re
    m = re.search(r"(\d+)", uttid)
    if not m: return None
    digits = m.group(1)
    candidates = glob(os.path.join(asv_root, "**", f"*{digits}*"), recursive=True)
    for c in candidates:
        if c.lower().endswith(('.wav','.flac')):
            return c
    return None

def parse_cm_protocol(protocol_path):
    out=[]
    with open(protocol_path,'r',encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if not line or line.startswith('#'): continue
            tok=line.split()
            uttid=tok[0]
            label=None
            for t in tok:
                lt=t.lower()
                if lt.startswith('bon') or 'genuine' in lt: label='real'; break
                if 'spoof' in lt or 'fake' in lt: label='fake'; break
            if label is None:
                last=tok[-1].lower()
                label='fake' if ('spoof' in last or 'fake' in last) else 'real'
            out.append((uttid,label))
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--asv-root", required=True)
    p.add_argument("--protocol-folder", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--subset", choices=['train','dev','eval'], required=True)
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--duration", type=float, default=4.0)
    p.add_argument("--n-mels", type=int, default=80)
    p.add_argument("--n-fft", type=int, default=1024)
    p.add_argument("--hop", type=int, default=256)
    args=p.parse_args()

    prot_files = sorted(glob(os.path.join(args.protocol_folder, f"*{args.subset}*.txt")))
    if len(prot_files)==0:
        print("No protocol files for", args.subset); sys.exit(1)
    pairs=[]
    for pf in prot_files:
        pairs += parse_cm_protocol(pf)
    print("Will compute lfcc-like for", len(pairs), "items")

    processed=0; missing=0
    for utt, label in pairs:
        audio = find_audio(args.asv_root, utt)
        if audio is None:
            missing += 1
            continue
        try:
            x = load_fix(audio, sr=args.sr, duration=args.duration)
            lin = make_linear_log_spec(x, sr=args.sr, n_fft=args.n_fft, hop_length=args.hop, n_mels=args.n_mels)
            # normalize per-sample (zero mean unit std)
            lin_norm = (lin - lin.mean()) / (lin.std() + 1e-9)
            out_dir = os.path.join(args.out, args.subset, label)
            ensure_dir(out_dir)
            out_path = os.path.join(out_dir, f"{utt}_lfcc.npy")
            np.save(out_path, lin_norm.astype(np.float32))
            processed += 1
            if processed % 500 == 0:
                print("Processed", processed)
        except Exception as e:
            print("Fail", utt, e)
    print("Done processed:", processed, "missing:", missing)

if __name__=="__main__":
    main()
