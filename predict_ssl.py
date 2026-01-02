import sys
import os
import numpy as np
import torch
import librosa
import soundfile as sf

from src.model_fusion_ssl import FusionSSLNet
from src.wav2vec_extractor import Wav2VecExtractor

# ---------------- CONFIG ----------------
SR = 16000
DURATION = 4.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = "outputs/checkpoints/best_fusion_ssl.pth"
# ----------------------------------------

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

def mel_spec(x):
    mel = librosa.feature.melspectrogram(
        y=x, sr=SR, n_fft=512, hop_length=160, n_mels=80
    )
    mel = librosa.power_to_db(mel, ref=np.max)
    mel = (mel - mel.mean()) / (mel.std() + 1e-9)
    return mel

def lfcc_feat(x):
    import librosa
    spec = librosa.stft(x, n_fft=512, hop_length=160)
    mag = np.abs(spec)
    lfcc = np.log(mag + 1e-6)
    lfcc = lfcc[:20, :251]
    lfcc = (lfcc - lfcc.mean()) / (lfcc.std() + 1e-9)
    return lfcc

def main(audio_path):
    print("Using device:", DEVICE)

    x = load_audio(audio_path)
    mel = mel_spec(x)
    lfcc = lfcc_feat(x)

    mel = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(DEVICE)
    lfcc = torch.from_numpy(lfcc).unsqueeze(0).unsqueeze(0).to(DEVICE)

    extractor = Wav2VecExtractor(DEVICE)
    ssl = extractor.extract(x).to(DEVICE)

    model = FusionSSLNet().to(DEVICE)
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
    model.eval()

    with torch.no_grad():
        prob = model(mel, lfcc, ssl).item()

    print("\n=== SSL FUSION PREDICTION ===")
    print("File       :", audio_path)
    print(f"Fake prob  : {prob:.4f}")
    print("Prediction :", "FAKE" if prob > 0.5 else "REAL")
    print("============================")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict_ssl.py <audio.wav/mp3>")
        sys.exit(1)
    main(sys.argv[1])
