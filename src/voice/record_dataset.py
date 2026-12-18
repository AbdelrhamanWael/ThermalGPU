"""Voice command dataset recorder (push-to-talk, 16 kHz WAV).

    python -m src.voice.record_dataset --n 40

Saves ``data/voice/<command>/<command>_<i>.wav``. Each take is checked for
audible speech; bad ones are redone.
"""
import argparse
import os
import time

import soundfile as sf

from .mfcc_extractor import COMMANDS, SR, speech_quality

SECONDS = 2.0
MIN_SNR_DB = 10.0


def record(seconds: float = SECONDS):
    import sounddevice as sd
    y = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    return y[:, 0]


def record_validated(seconds: float = SECONDS, tries: int = 3):
    """Record, check that speech is clearly audible, otherwise ask to repeat."""
    for _ in range(tries):
        y = record(seconds)
        peak, snr = speech_quality(y)
        if snr >= MIN_SNR_DB and peak >= 0.003:
            print(f" ok (level {min(100, int(peak * 300))}%, clarity {snr:.0f} dB)")
            return y
        print(f" too quiet / unclear (level {min(100, int(peak * 300))}%, "
              f"clarity {snr:.0f} dB) -> again, louder and closer")
        time.sleep(0.5)
        print("      speak now...", end="", flush=True)
    print(" (accepted anyway)")
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default="data/voice")
    a = ap.parse_args()
    for cmd in COMMANDS:
        os.makedirs(f"{a.out}/{cmd}", exist_ok=True)
        start = len(os.listdir(f"{a.out}/{cmd}"))
        input(f"\nNext word: '{cmd.upper()}'  -> press Enter, then say it clearly")
        for i in range(start, start + a.n):
            print(f"  [{i - start + 1}/{a.n}] speak now...", end="", flush=True)
            sf.write(f"{a.out}/{cmd}/{cmd}_{i:03d}.wav", record_validated(), SR)
            time.sleep(0.4)


if __name__ == "__main__":
    main()
