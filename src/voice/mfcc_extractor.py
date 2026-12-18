"""MFCC feature extraction (13 + delta + delta-delta = 39 dims, CMVN).

Ported from the F6 voice prototype (``thermalgpu_ui/voice/features.py``).
Uses numpy/scipy/soundfile only -- no extra audio ML dependencies.
"""
from math import gcd

import numpy as np
import soundfile as sf
from scipy.fft import dct, rfft
from scipy.signal import resample_poly

SR = 16000
COMMANDS = ["cool", "eco", "boost", "hold", "status", "reset"]
N_FFT, WIN, HOP, N_MELS = 512, 400, 160, 26      # 25 ms window, 10 ms hop


def load_audio(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR:
        g = gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    return y


def _mel(f):
    return 2595 * np.log10(1 + f / 700)


def _imel(m):
    return 700 * (10 ** (m / 2595) - 1)


def _mel_filterbank():
    hz = _imel(np.linspace(_mel(0), _mel(SR / 2), N_MELS + 2))
    bins = np.floor((N_FFT + 1) * hz / SR).astype(int)
    fb = np.zeros((N_MELS, N_FFT // 2 + 1))
    for i in range(1, N_MELS + 1):
        l, c, r = bins[i - 1], bins[i], bins[i + 1]
        for k in range(l, c):
            fb[i - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[i - 1, k] = (r - k) / max(r - c, 1)
    return fb


_FB = _mel_filterbank()


def trim_and_normalize(y, top_db=30):
    y = np.asarray(y, dtype=np.float32)
    if len(y) == 0:
        return np.zeros(SR // 4, dtype=np.float32)
    fl = 320                                              # 20 ms energy frames
    n = len(y) // fl
    yt = y
    if n >= 2:
        e = (y[: n * fl].reshape(n, fl) ** 2).mean(1) + 1e-12
        idx = np.where(10 * np.log10(e / e.max()) > -top_db)[0]
        cand = y[idx[0] * fl: (idx[-1] + 1) * fl]
        if len(cand) >= SR // 8:
            yt = cand
    return (yt / (np.max(np.abs(yt)) + 1e-9)).astype(np.float32)


def _frames(y):
    if len(y) < WIN:
        y = np.pad(y, (0, WIN - len(y)))
    n = 1 + (len(y) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    return y[idx] * np.hamming(WIN)


def _delta(f, N=2):
    T = len(f)
    pad = np.pad(f, ((N, N), (0, 0)), mode="edge")
    den = 2 * sum(n * n for n in range(1, N + 1))
    return sum(n * (pad[N + n: N + n + T] - pad[N - n: N - n + T]) for n in range(1, N + 1)) / den


def extract_mfcc(y, n_mfcc=13):
    y = trim_and_normalize(y)
    y = np.append(y[0], y[1:] - 0.97 * y[:-1])            # pre-emphasis
    power = np.abs(rfft(_frames(y), n=N_FFT)) ** 2
    logmel = np.log(power @ _FB.T + 1e-10)
    m = dct(logmel, type=2, axis=1, norm="ortho")[:, :n_mfcc]
    f = np.hstack([m, _delta(m), _delta(_delta(m))])      # (T, 39)
    return (f - f.mean(0)) / (f.std(0) + 1e-8)            # CMVN per utterance


def augment(y, rng):
    """Cheap augmentation: gain, time shift, background noise."""
    y = y * rng.uniform(0.6, 1.2)
    y = np.roll(y, rng.integers(-1600, 1600))
    y = y + rng.normal(0, rng.uniform(0.0, 0.01), size=y.shape)
    return y.astype(np.float32)


def speech_quality(y):
    """(peak, snr_db): how loud the clip is and how clearly speech stands out
    from background noise."""
    y = np.asarray(y, dtype=np.float32)
    fl = 320
    n = len(y) // fl
    if n < 4:
        return 0.0, 0.0
    rms = np.sqrt((y[: n * fl].reshape(n, fl) ** 2).mean(1))
    noise = np.percentile(rms, 20) + 1e-8
    speech = np.percentile(rms, 95) + 1e-8
    return float(np.max(np.abs(y))), float(20 * np.log10(speech / noise))
