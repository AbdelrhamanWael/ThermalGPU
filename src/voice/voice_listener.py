"""Push-to-talk voice recognizer: record a few seconds, extract MFCC, classify
with the trained GMM-HMM command bank.

The microphone is only touched inside :meth:`listen` (lazy ``sounddevice``
import), so importing this module and calling :meth:`classify` are safe on
machines without audio hardware -- including CI.
"""
import math
from pathlib import Path

import numpy as np

from .gmm_hmm_model import VoiceHMM
from .mfcc_extractor import SR, extract_mfcc, speech_quality, trim_and_normalize

DEFAULT_MODEL_PATH = "models/voice_hmm_v3.pkl"
LISTEN_SECONDS = 3.0


class VoiceListener:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, min_margin: float = 0.05):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"voice model not found: {self.model_path}")
        self.model = VoiceHMM.load(self.model_path)
        self.min_margin = min_margin
        print(f"[VOICE] loaded model: {self.model_path.resolve()}")

    @classmethod
    def available(cls, model_path: str | Path = DEFAULT_MODEL_PATH) -> bool:
        return Path(model_path).exists()

    @staticmethod
    def _active_speech(y):
        """Crop to the same energy-based speech window training uses.

        ``record_dataset`` saves a short validated take (2 s, 16 kHz, mono
        float32). ``train_model`` then feeds it through ``extract_mfcc``, which
        trims leading/trailing silence with ``trim_and_normalize`` before the
        GMM-HMM. A live ``Listen`` buffer is 3 s and is mostly silence, so the
        identical crop runs here before MFCC. ``extract_mfcc`` trims again;
        that second pass is idempotent on this window.
        """
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        return y, trim_and_normalize(y)

    def classify(self, y):
        """y: float32 mono 16 kHz. Returns (command|None, scores, margin).
        Empty scores = no speech detected."""
        peak, snr = speech_quality(y)
        if peak < 0.002 or snr < 6:                  # nothing but background noise
            return None, {}, 0.0
        _, speech = self._active_speech(y)
        return self.model.predict(extract_mfcc(speech), self.min_margin)

    def listen(self, seconds: float = LISTEN_SECONDS):
        """Record ``seconds`` from the default microphone and classify.

        Raises whatever ``sounddevice`` raises when no input device exists;
        callers (the GUI) catch it and fall back to the on-screen buttons.
        """
        import sounddevice as sd
        device_name = self._input_device_name(sd)
        y = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32")
        sd.wait()
        # Same capture format as record_dataset.record: 16 kHz, mono, float32.
        mono, speech = self._active_speech(y[:, 0])
        peak, snr = speech_quality(mono)
        print(
            f"[VOICE DEBUG] AUDIO: device={device_name}, "
            f"peak={peak:.6g}, snr={snr:.6g} dB, "
            f"raw={len(mono) / SR:.3f}s, speech={len(speech) / SR:.3f}s, "
            f"model={self.model_path.as_posix()}"
        )

        if peak < 0.002 or snr < 6:
            print(
                f"[VOICE DEBUG] REJECTED (audio gate): "
                f"peak={peak:.6g}, snr={snr:.6g}"
            )
            return None, {}, 0.0

        # Keep VoiceHMM.predict's public return contract and use its returned
        # scores/margin for the diagnostic output. Features come from the
        # trimmed speech window, not the raw 3 s buffer.
        result = self.model.predict(extract_mfcc(speech), self.min_margin)
        command, scores, margin = result
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if not ranked:
            print("[VOICE DEBUG] REJECTED (model): no command scores available")
            return result

        command1, score1 = ranked[0]
        if len(ranked) > 1:
            command2, score2 = ranked[1]
            score2_text = f"{score2:.6g}"
        else:
            command2, score2 = "<none>", -math.inf
            score2_text = "-inf"
        margin_text = f"{margin:.6g}"
        print(
            f"[VOICE DEBUG] SCORES: top1={command1} loglik={score1:.6g}, "
            f"top2={command2} loglik={score2_text}, margin={margin_text}, "
            f"min_margin={self.min_margin:.6g}"
        )

        if command is None:
            print(
                f"[VOICE DEBUG] REJECTED (low margin): "
                f"top1={command1}({score1:.6g}), "
                f"top2={command2}({score2_text}), "
                f"margin={margin_text} < min_margin={self.min_margin:.6g}"
            )
        else:
            print(
                f"[VOICE DEBUG] ACCEPTED: {command} "
                f"(margin={margin_text}, top2={command2})"
            )
        return result

    @staticmethod
    def _input_device_name(sd) -> str:
        """Return the name of the input device sounddevice will select."""
        try:
            selected = sd.default.device
            device_id = selected[0] if isinstance(selected, (tuple, list)) else selected
            if device_id is None or int(device_id) < 0:
                device = sd.query_devices(kind="input")
            else:
                device = sd.query_devices(int(device_id), kind="input")
            return str(device.get("name", "unknown"))
        except Exception as exc:
            # Device-name lookup is diagnostic only; don't block microphone use.
            return f"unknown ({type(exc).__name__})"
