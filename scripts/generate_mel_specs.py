import os
import numpy as np
import librosa
import soundfile as sf
from glob import glob
from tqdm import tqdm

# ================= CONFIG =================
ASV_ROOT = "datasets/asvspoof"
PROTOCOL_DIR = "datasets/asvspoof/ASVspoof2019_LA_cm_protocols"
OUT_ROOT = "data/spec"

SR = 16000
DURATION = 4.0          # seconds
N_MELS = 80
N_FFT = 1024
HOP = 256
# ==========================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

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

def find_audio(uttid, subset):
    """
    Robust resolver for ASVspoof2019 LA audio files.
    Handles both normal and nested Windows extraction layouts.
    """

    candidates = [
        # Normal layout
        os.path.join(
            ASV_ROOT,
            f"ASVspoof2019_LA_{subset}",
            "flac",
            f"{uttid}.flac"
        ),
        # Nested layout (common on Windows unzip)
        os.path.join(
            ASV_ROOT,
            f"ASVspoof2019_LA_{subset}",
            f"ASVspoof2019_LA_{subset}",
            "flac",
            f"{uttid}.flac"
        ),
        # WAV fallback (rare)
        os.path.join(
            ASV_ROOT,
            f"ASVspoof2019_LA_{subset}",
            "wav",
            f"{uttid}.wav"
        )
    ]

    for path in candidates:
        if os.path.exists(path):
            return path

    return None

    return None

def parse_protocol(protocol_path):
    items = []
    with open(protocol_path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split()
            uttid = parts[1]
            label = "fake"
            for p in parts:
                if "bonafide" in p.lower():
                    label = "real"
                if "spoof" in p.lower():
                    label = "fake"
            items.append((uttid, label))
    return items

def extract_mel(audio):
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SR,
        n_mels=N_MELS,
        n_fft=N_FFT,
        hop_length=HOP,
        power=2.0
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db.astype(np.float32)

def process_subset(subset):
    print(f"\nProcessing {subset.upper()} set")
    protocol_files = glob(os.path.join(PROTOCOL_DIR, f"*{subset}*.txt"))
    if len(protocol_files) == 0:
        raise RuntimeError(f"No protocol file found for {subset}")

    items = []
    for pf in protocol_files:
        items.extend(parse_protocol(pf))

    out_real = os.path.join(OUT_ROOT, subset, "real")
    out_fake = os.path.join(OUT_ROOT, subset, "fake")
    ensure_dir(out_real)
    ensure_dir(out_fake)

    missing = 0

    for uttid, label in tqdm(items):
        audio_path = find_audio(uttid, subset)
        if audio_path is None:
            missing += 1
            continue

        audio = load_audio(audio_path)
        mel = extract_mel(audio)

        out_dir = out_real if label == "real" else out_fake
        out_path = os.path.join(out_dir, f"{uttid}.npy")
        np.save(out_path, mel)

    print(f"{subset}: saved {len(items) - missing}, missing {missing}")

def main():
    for subset in ["train", "dev"]:
        process_subset(subset)

    print("\n✅ Mel spectrogram generation COMPLETE")

if __name__ == "__main__":
    main()
