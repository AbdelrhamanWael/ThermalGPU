"""Push-to-talk voice recognizer: record a few seconds, extract MFCC, classify
with the trained GMM-HMM command bank.

The microphone is only touched inside :meth:`listen` (lazy ``sounddevice``
import), so importing this module and calling :meth:`classify` are safe on
machines without audio hardware -- including CI.
"""
from pathlib import Path

from .gmm_hmm_model import VoiceHMM
from .mfcc_extractor import SR, extract_mfcc, speech_quality

DEFAULT_MODEL_PATH = "models/voice_hmm_v2.pkl"
LISTEN_SECONDS = 3.0


class VoiceListener:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, min_margin: float = 0.05):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"voice model not found: {self.model_path}")
        self.model = VoiceHMM.load(self.model_path)
        self.min_margin = min_margin

    @classmethod
    def available(cls, model_path: str | Path = DEFAULT_MODEL_PATH) -> bool:
        return Path(model_path).exists()

    def classify(self, y):
        """y: float32 mono 16 kHz. Returns (command|None, scores, margin).
        Empty scores = no speech detected."""
        peak, snr = speech_quality(y)
        if peak < 0.002 or snr < 6:                  # nothing but background noise
            return None, {}, 0.0
        return self.model.predict(extract_mfcc(y), self.min_margin)

    def listen(self, seconds: float = LISTEN_SECONDS):
        """Record ``seconds`` from the default microphone and classify.

        Raises whatever ``sounddevice`` raises when no input device exists;
        callers (the GUI) catch it and fall back to the on-screen buttons.
        """
        import sounddevice as sd
        y = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32")
        sd.wait()
        return self.classify(y[:, 0])
