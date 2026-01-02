import sys 
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import torch
import soundfile as sf
import librosa
from glob import glob
from tqdm import tqdm

from src.wav2vec_extractor import Wav2VecExtractor

ASV_ROOT = "datasets/asvspoof"
OUT_ROOT = "data/ssl"
SR = 16000
DURATION = 4.0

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

def process_subset(subset, extractor):
    audio_dir = os.path.join(ASV_ROOT, f"ASVspoof2019_LA_{subset}", "flac")
    files = glob(os.path.join(audio_dir, "*.flac"))

    for f in tqdm(files, desc=f"SSL {subset}"):
        utt = os.path.basename(f).replace(".flac", "")
        out = os.path.join(OUT_ROOT, subset, f"{utt}.npy")
        if os.path.exists(out):
            continue

        x = load_audio(f)
        emb = extractor.extract(x).cpu().numpy()[0]
        np.save(out, emb)

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = Wav2VecExtractor(device)

    for s in ["train", "dev"]:
        ensure(os.path.join(OUT_ROOT, s))
        process_subset(s, extractor)

    print("Wav2Vec2 caching complete")

if __name__ == "__main__":
    main()
