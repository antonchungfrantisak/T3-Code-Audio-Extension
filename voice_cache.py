"""Per-recording Cam++ vectors. Only immutable audio intervals can be reused."""
import numpy as np

class VoiceCache:
    def __init__(self, extract):
        self.extract = extract
        self.vectors = {}

    def __call__(self, audio, windows, model, rate):
        keys = [(str(model),rate,max(0,round(start*rate)),min(len(audio),round(end*rate)))
                for start,end in windows]
        missing = {key:window for key,window in zip(keys,windows) if key not in self.vectors}
        if missing:
            vectors = self.extract(audio,list(missing.values()),model,rate)
            self.vectors.update(zip(missing,vectors,strict=True))
        if not keys:
            return self.extract(audio,windows,model,rate)
        return np.stack([self.vectors[key] for key in keys])
