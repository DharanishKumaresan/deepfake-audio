# src/dataset_fusion.py
import os
from glob import glob
import numpy as np
import torch
from torch.utils.data import Dataset
import soundfile as sf
import librosa
from transformers import Wav2Vec2Processor, Wav2Vec2Model
import torch.nn.functional as F

# Warning: this class will extract wav2vec2 embeddings on-the-fly.
# For large datasets, consider extracting embeddings offline and saving .npy to speed training.

class FusionDataset(Dataset):
    def __init__(self, spec_root, asv_root=None, subset="train",
                 sr=16000, duration=4.0, n_mels=80,
                 wav2vec_name="facebook/wav2vec2-base-960h", cache_embeddings=False, device="cpu"):
        """
        spec_root: folder where spectrogram .npy files live (data/spec)
        asv_root: if you want to load raw audio files for wav2vec (optional). If None, we assume .npy names map to audio filenames.
        subset: 'train'/'dev'/'eval'
        cache_embeddings: if True, will store embeddings in memory (RAM) after first load (useful if you have memory)
        device: 'cpu' or 'cuda' to run wav2vec on
        """
        self.items = []
        base = os.path.join(spec_root, subset)
        if not os.path.exists(base):
            raise ValueError("Spec subset not found: "+base)
        for cls in sorted(os.listdir(base)):
            cls_path = os.path.join(base, cls)
            if not os.path.isdir(cls_path):
                continue
            for p in glob(os.path.join(cls_path, "*.npy")):
                label = 0 if cls.lower().startswith("real") else 1
                # store corresponding npy path and optional wav path (try to find wav by replacing .npy -> .flac/.wav)
                wav_path = None
                if asv_root:
                    # try to find audio with same base name anywhere under asv_root
                    base_name = os.path.splitext(os.path.basename(p))[0]
                    matches = glob(os.path.join(asv_root, "**", f"{base_name}.*"), recursive=True)
                    wav_path = matches[0] if matches else None
                self.items.append((p, float(label), wav_path))
        if len(self.items)==0:
            raise ValueError("No items found under " + base)
        # wav2vec processor/model (load once)
        self.processor = Wav2Vec2Processor.from_pretrained(wav2vec_name)
        self.wav2vec = Wav2Vec2Model.from_pretrained(wav2vec_name).to(device).eval()
        self.device = device
        self.sr = sr
        self.duration = duration
        self.n_mels = n_mels
        self.cache_embeddings = cache_embeddings
        self._emb_cache = {} if cache_embeddings else None

    def __len__(self):
        return len(self.items)

    def _load_audio_for_wav2vec(self, path):
        # load raw waveform, mono, resample to sr, pad/truncate
        x, orig_sr = sf.read(path)
        if x.ndim>1:
            x = x.mean(axis=1)
        if orig_sr != self.sr:
            x = librosa.resample(x.astype(float), orig_sr, self.sr)
        target = int(self.sr * self.duration)
        if len(x) < target:
            x = np.pad(x, (0, target-len(x)))
        else:
            x = x[:target]
        return x.astype(np.float32)

    def _get_wav2vec_emb(self, wav_path, npy_path):
        # wav_path preferred; if None, attempt to reconstruct from npy filename (may not be available)
        key = wav_path if wav_path else npy_path
        if self.cache_embeddings and key in self._emb_cache:
            return self._emb_cache[key]
        # load waveform
        if wav_path and os.path.exists(wav_path):
            speech = self._load_audio_for_wav2vec(wav_path)
        else:
            # attempt to infer audio path by replacing .npy -> .flac/.wav near spec location (best-effort)
            base = os.path.splitext(os.path.basename(npy_path))[0]
            # search nearby directories (slow but fallback)
            candidates = glob(os.path.join(os.path.dirname(npy_path), "..", "..", "**", f"{base}.*"), recursive=True)
            candidates = [c for c in candidates if c.lower().endswith(('.wav','.flac'))]
            if candidates:
                speech = self._load_audio_for_wav2vec(candidates[0])
            else:
                # if nothing found, generate silence (shouldn't happen for ASVspoof if audio present)
                speech = np.zeros(int(self.sr*self.duration), dtype=np.float32)
        # prepare and run wav2vec
        inputs = self.processor(speech, sampling_rate=self.sr, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(self.device)
        with torch.no_grad():
            out = self.wav2vec(input_values).last_hidden_state  # (1, T, D)
        emb = out.mean(dim=1).squeeze(0).cpu()  # (D,)
        if self.cache_embeddings:
            self._emb_cache[key] = emb
        return emb

    def __getitem__(self, idx):
        npy_path, label, wav_path = self.items[idx]
        spec = np.load(npy_path)   # (n_mels, time)
        spec_t = torch.from_numpy(spec).unsqueeze(0).float()  # (1, n_mels, time)
        # wav2vec embedding
        emb = self._get_wav2vec_emb(wav_path, npy_path)  # torch tensor (D,)
        return spec_t, emb, torch.tensor(label, dtype=torch.float32)
