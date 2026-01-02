import os
import numpy as np
import librosa
import soundfile as sf
from glob import glob
from tqdm import tqdm
import scipy.fftpack as fft

ASV_ROOT = "datasets/asvspoof"
PROTOCOL_DIR = "datasets/asvspoof/ASVspoof2019_LA_cm_protocols"
OUT_ROOT = "data/lfcc"

SR = 16000
DURATION = 4.0
N_FFT = 1024
HOP = 256
N_LFCC = 20

def ensure(p):
    os.makedirs(p, exist_ok=True)

def load_audio(path):
    x, sr = sf.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = librosa.resample(x.astype(float), sr, SR)
    max_len = int(SR * DURATION)
    if len(x) < max_len:
        x = np.pad(x, (0, max_len - len(x)))
    else:
        x = x[:max_len]
    return x.astype(np.float32)

def find_audio(utt, subset):
    return os.path.join(
        ASV_ROOT,
        f"ASVspoof2019_LA_{subset}",
        "flac",
        f"{utt}.flac"
    )

def parse_protocol(p):
    items = []
    with open(p) as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split()
            utt = parts[1]
            label = "real" if "bonafide" in line.lower() else "fake"
            items.append((utt, label))
    return items

def lfcc(x):
    S = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP))**2
    S = np.log(S + 1e-9)
    cep = fft.dct(S, axis=0, norm="ortho")[:N_LFCC]
    return cep.astype(np.float32)

def process(subset):
    prot = glob(os.path.join(PROTOCOL_DIR, f"*{subset}*.txt"))[0]
    items = parse_protocol(prot)

    for lbl in ["real","fake"]:
        ensure(os.path.join(OUT_ROOT, subset, lbl))

    for utt, lbl in tqdm(items):
        audio = load_audio(find_audio(utt, subset))
        feat = lfcc(audio)
        out = os.path.join(OUT_ROOT, subset, lbl, f"{utt}.npy")
        np.save(out, feat)

def main():
    for s in ["train","dev"]:
        process(s)
    print("LFCC generation complete")

if __name__ == "__main__":
    main()
