import torch
from transformers import Wav2Vec2Processor, Wav2Vec2Model

class Wav2VecExtractor:
    def __init__(self, device):
        self.device = device
        self.processor = Wav2Vec2Processor.from_pretrained(
            "facebook/wav2vec2-base-960h"
        )
        self.model = Wav2Vec2Model.from_pretrained(
            "facebook/wav2vec2-base-960h"
        ).to(device)
        self.model.eval()

        for p in self.model.parameters():
            p.requires_grad = False

    def extract(self, audio):
        inputs = self.processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True
        )
        with torch.no_grad():
            out = self.model(inputs.input_values.to(self.device))
        return out.last_hidden_state.mean(dim=1)
