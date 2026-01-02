#!/usr/bin/env python3
# scripts/compute_lfcc_fast.py
import os, argparse, sys, math, time
from glob import glob
from multiprocessing import Pool, cpu_count
from pathlib import Path
import soundfile as sf
import numpy as np
import librosa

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
    S = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop_length))**2
    S_db = librosa.power_to_db(S, ref=np.max)
    old_bins = S_db.shape[0]
    T = S_db.shape[1]
    old_idx = np.linspace(0, old_bins-1, old_bins)
    new_idx = np.linspace(0, old_bins-1, n_mels)
    new = np.zeros((n_mels, T), dtype=np.float32)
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

def process_one(args):
    utt, label, asv_root, out_root, sr, duration, n_mels, n_fft, hop = args
    try:
        audio = find_audio(asv_root, utt)
        if audio is None:
            return (utt, "missing")
        x = load_fix(audio, sr=sr, duration=duration)
        lin = make_linear_log_spec(x, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels)
        lin_norm = (lin - lin.mean()) / (lin.std() + 1e-9)
        out_dir = os.path.join(out_root, label)
        ensure_dir(out_dir)
        out_path = os.path.join(out_dir, f"{utt}_lfcc.npy")
        np.save(out_path, lin_norm.astype(np.float32))
        return (utt, "ok")
    except Exception as e:
        return (utt, f"err:{e}")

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
    args=p.parse_args()

    prot_files = sorted(glob(os.path.join(args.protocol_folder, f"*{args.subset}*.txt")))
    if len(prot_files)==0:
        allf = sorted(glob(os.path.join(args.protocol_folder,"*.txt")))
        prot_files = [f for f in allf if args.subset in f.lower()]
    if len(prot_files)==0:
        print("No protocol files found in", args.protocol_folder); sys.exit(1)
    pairs=[]
    for pf in prot_files:
        pairs += parse_cm_protocol(pf)
    print("Total items:", len(pairs))
    pool_args = [(utt,label,args.asv_root, os.path.join(args.out, args.subset), args.sr, args.duration, args.n_mels, args.n_fft, args.hop) for utt,label in pairs]
    workers = max(1, min(args.workers, len(pool_args)))
    print(f"Starting pool with {workers} workers...")
    t0=time.time()
    with Pool(workers) as pool:
        for i, res in enumerate(pool.imap_unordered(process_one, pool_args, chunksize=8), start=1):
            if i % 200 == 0 or i==1:
                print(f"[{time.strftime('%H:%M:%S')}] Processed {i}/{len(pool_args)} last={res}")
    print("Done. Elapsed(s):", time.time()-t0)

if __name__=="__main__":
    main()
