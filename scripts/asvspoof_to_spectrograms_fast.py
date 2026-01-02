#!/usr/bin/env python3
"""
Parallel spectrogram converter (no PNGs by default).
Usage (from project root):
python scripts/asvspoof_to_spectrograms_fast.py --asv-root datasets/asvspoof --protocol-folder datasets/asvspoof/ASVspoof2019_LA_cm_protocols --out data/spec --subset train --workers 6 --no-png
"""
import os, argparse, sys, math
from glob import glob
from multiprocessing import Pool, cpu_count
from pathlib import Path
import soundfile as sf
import numpy as np
import librosa
import re
from glob import glob
import os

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
    pairs=[]
    with open(protocol_path,'r',encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if not line or line.startswith('#'): continue
            tok=line.split()
            uttid=tok[0]
            lab=None
            for t in tok:
                lt=t.lower()
                if lt.startswith('bon') or 'genuine' in lt:
                    lab='real'; break
                if 'spoof' in lt or 'fake' in lt:
                    lab='fake'; break
            if lab is None:
                last=tok[-1].lower()
                lab='fake' if ('spoof' in last or 'fake' in last) else 'real'
            pairs.append((uttid, lab))
    return pairs


def find_audio(asv_root, uttid):
    """
    Try strict match first (existing behavior). If not found,
    extract digits from uttid and do a relaxed search for any file
    whose name contains that digit sequence (e.g. 'LA_0079' -> '0079').
    This handles naming differences like 'LA_T_1001074.flac'.
    """
    # strict search first
    matches = glob(os.path.join(asv_root, "**", f"{uttid}.*"), recursive=True)
    if matches:
        for m in matches:
            if m.lower().endswith(('.wav', '.flac')):
                return m
        return matches[0]

    # relaxed numeric search: find digits in uttid
    m = re.search(r"(\d+)", uttid)
    if not m:
        return None
    digits = m.group(1)
    # search for any file containing that digits substring
    candidates = glob(os.path.join(asv_root, "**", f"*{digits}*"), recursive=True)
    # prefer .flac or .wav
    for c in candidates:
        if c.lower().endswith(('.wav', '.flac')):
            return c
    # fallback to first candidate if any
    if candidates:
        return candidates[0]
    return None
def process_one(args):
    uttid,label,asv_root,out_root,sr,duration,n_mels,n_fft,hop = args
    try:
        audio = find_audio(asv_root, uttid)
        if audio is None:
            return (uttid, "missing")
        x = load_audio_fix(audio, sr=sr, duration=duration)
        S_db = make_mel(x, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop)
        S_norm = (S_db - S_db.mean()) / (S_db.std() + 1e-9)
        out_dir = os.path.join(out_root, label)
        ensure_dir(out_dir)
        np.save(os.path.join(out_dir, f"{uttid}.npy"), S_norm.astype(np.float32))
        return (uttid, "ok")
    except Exception as e:
        return (uttid, f"err:{e}")

def chunkify(lst, n):
    k, m = divmod(len(lst), n)
    for i in range(n):
        start = i*k + min(i, m)
        end = start + k + (1 if i < m else 0)
        yield lst[start:end]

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
    p.add_argument("--workers", type=int, default=max(1, cpu_count()-1))
    p.add_argument("--no-png", dest="png", action="store_false")
    args=p.parse_args()

    # find protocol files
    prot_files = sorted(glob(os.path.join(args.protocol_folder, f"*{args.subset}*.txt")))
    if len(prot_files)==0:
        allf = sorted(glob(os.path.join(args.protocol_folder,"*.txt")))
        prot_files = [f for f in allf if args.subset in f.lower()]
    if len(prot_files)==0:
        print("No protocol files found in", args.protocol_folder); sys.exit(1)
    print("Using protocol:", prot_files[0])
    pairs=[]
    for pf in prot_files:
        pairs += parse_cm_protocol(pf)
    print("Total items:", len(pairs))
    # prepare args for pool
    pool_args = [(utt,label,args.asv_root, os.path.join(args.out, args.subset), args.sr, args.duration, args.n_mels, args.n_fft, args.hop) for utt,label in pairs]

    workers = max(1, min(args.workers, len(pool_args)))
    print(f"Starting pool with {workers} workers...")
    with Pool(workers) as pool:
        for i, res in enumerate(pool.imap_unordered(process_one, pool_args, chunksize=8), start=1):
            if i % 200 == 0 or i==1:
                print(f"Processed {i}/{len(pool_args)} last={res}")
    print("Done.")

if __name__=="__main__":
    main()
