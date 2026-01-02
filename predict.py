import argparse
import torch
import numpy as np
import librosa
import soundfile as sf
import scipy.fftpack as fft

from src.model_fusion_simple import FusionNet

# ---------------- CONFIG ----------------
SR = 16000
DURATION = 4.0
N_MELS = 80
N_FFT = 1024
HOP = 256
N_LFCC = 20
MODEL_PATH = "outputs/checkpoints/best_fusion_simple.pth"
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


def mel_spectrogram(x):
    mel = librosa.feature.melspectrogram(
        y=x,
        sr=SR,
        n_fft=N_FFT,
        hop_length=HOP,
        n_mels=N_MELS,
        power=2.0
    )
    mel = np.log(mel + 1e-9)
    mel = (mel - mel.mean()) / (mel.std() + 1e-9)
    return mel.astype(np.float32)


def lfcc(x):
    S = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP)) ** 2
    S = np.log(S + 1e-9)
    cep = fft.dct(S, axis=0, norm="ortho")[:N_LFCC]
    cep = (cep - cep.mean()) / (cep.std() + 1e-9)
    return cep.astype(np.float32)


def main(audio_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model
    model = FusionNet().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    # Preprocess audio
    x = load_audio(audio_path)
    mel = mel_spectrogram(x)
    lf = lfcc(x)

    mel = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(device)
    lf  = torch.from_numpy(lf).unsqueeze(0).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        score = model(mel, lf).item()

    label = "FAKE" if score >= 0.5 else "REAL"

    print("\n=== PREDICTION ===")
    print(f"File        : {audio_path}")
    print(f"Fake prob   : {score:.4f}")
    print(f"Prediction  : {label}")
    print("==================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", help="Path to audio file (.wav or .flac)")
    args = parser.parse_args()

    main(args.audio)
