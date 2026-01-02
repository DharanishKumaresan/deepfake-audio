# scripts/debug_lfcc_one.py
import os, sys, time
from glob import glob

PROT = "datasets/asvspoof/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"
ASVROOT = "datasets/asvspoof"
OUTROOT = "data/spec"
SR = 16000
DURATION = 4.0
N_MELS = 80
N_FFT = 1024
HOP = 256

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

if not os.path.exists(PROT):
    print("ERROR: protocol missing at", PROT); sys.exit(1)

# read first non-comment line
with open(PROT,'r',encoding='utf-8') as f:
    for line in f:
        line=line.strip()
        if not line or line.startswith('#'): continue
        first_utt = line.split()[0]
        break

print("First protocol uttid:", first_utt)
audio = find_audio(ASVROOT, first_utt)
print("Found audio path:", audio)
if audio is None:
    print("=> No audio found for that uttid. STOP.")
    sys.exit(0)

# now do the exact processing for LFCC-like and write result
import soundfile as sf, numpy as np, librosa
t0 = time.time()
print("Loading audio...")
x, orig_sr = sf.read(audio)
print("orig_sr, shape:", orig_sr, getattr(x,'shape',None))
if x.ndim>1:
    print("Converting to mono")
    x = x.mean(axis=1)
if orig_sr != SR:
    print("Resampling", orig_sr, "->", SR)
    x = librosa.resample(x.astype(float), orig_sr, SR)
target_len = int(SR * DURATION)
print("Target length (samples):", target_len, "current len:", len(x))
if len(x) < target_len:
    print("Padding audio")
    x = np.pad(x, (0, target_len - len(x)))
else:
    print("Trimming audio")
    x = x[:target_len]
print("Computing STFT...")
S = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP))**2
print("STFT done shape:", S.shape)
print("Converting to dB...")
S_db = librosa.power_to_db(S, ref=np.max)
print("Resampling freq axis to n_mels:", N_MELS)
old_bins = S_db.shape[0]
T = S_db.shape[1]
old_idx = np.linspace(0, old_bins-1, old_bins)
new_idx = np.linspace(0, old_bins-1, N_MELS)
new = np.zeros((N_MELS, T), dtype=np.float32)
for tt in range(T):
    new[:, tt] = np.interp(new_idx, old_idx, S_db[:, tt])
print("Normalizing")
new_norm = (new - new.mean()) / (new.std() + 1e-9)
out_dir = os.path.join(OUTROOT, "train", "debug")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, f"{first_utt}_lfcc_debug.npy")
np.save(out_path, new_norm.astype(np.float32))
dt = time.time() - t0
print("Saved debug LFCC to:", out_path, "time(s):", dt)
print("SAMPLE stats: min,max,mean,std", new_norm.min(), new_norm.max(), new_norm.mean(), new_norm.std())
