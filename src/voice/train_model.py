"""Train + evaluate the voice command GMM-HMM bank.

    python -m src.voice.train_model --data data/voice --out models/voice_hmm_v2.pkl

Prints test accuracy, a per-class report and a confusion matrix, then trains
the final model on all recordings and saves it.
"""
import argparse
import glob
import os

import numpy as np

from .gmm_hmm_model import VoiceHMM
from .mfcc_extractor import COMMANDS, augment, extract_mfcc, load_audio


def load_dataset(root):
    return {c: [load_audio(f) for f in sorted(glob.glob(f"{root}/{c}/*.wav"))]
            for c in COMMANDS}


def check_recordings(raw):
    """Warn about unclear / very short recordings (the usual cause of low
    accuracy)."""
    from .mfcc_extractor import SR, speech_quality, trim_and_normalize
    print("Recording quality check (clarity = speech vs background noise, "
          "want > 10 dB):")
    for c, clips in raw.items():
        q = [speech_quality(y) for y in clips]
        unclear = sum(snr < 10 for _, snr in q)
        short = sum(len(trim_and_normalize(y)) < 0.15 * SR for y in clips)
        med = np.median([snr for _, snr in q])
        flag = "  <-- re-record this word" if unclear + short > 0.2 * len(clips) else ""
        print(f"  {c:7s} clips={len(clips):3d}  median clarity={med:4.0f} dB  "
              f"unclear={unclear:2d}  too-short={short:2d}{flag}")
    print()


def report(y_true, y_pred):
    idx = {c: i for i, c in enumerate(COMMANDS)}
    cm = np.zeros((6, 6), int)
    for t, p in zip(y_true, y_pred):
        if p in idx:
            cm[idx[t], idx[p]] += 1
    print("Test accuracy: %.1f%%" % (100 * np.mean([t == p for t, p in zip(y_true, y_pred)])))
    print("\n%-8s %9s %9s %8s" % ("word", "precision", "recall", "support"))
    for i, c in enumerate(COMMANDS):
        tp, col, row = cm[i, i], cm[:, i].sum(), cm[i].sum()
        print("%-8s %9.2f %9.2f %8d" % (c, tp / col if col else 0,
                                        tp / row if row else 0, row))
    print("\nConfusion matrix (rows = true word, cols = heard word):")
    print("%8s" % "" + "".join("%8s" % c for c in COMMANDS))
    for i, c in enumerate(COMMANDS):
        print("%8s" % c + "".join("%8d" % v for v in cm[i]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/voice")
    ap.add_argument("--out", default="models/voice_hmm_v2.pkl")
    ap.add_argument("--states", type=int, default=5)
    ap.add_argument("--mix", type=int, default=2)
    ap.add_argument("--aug", type=int, default=1,
                    help="augmented copies per training clip")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    raw = load_dataset(a.data)
    check_recordings(raw)
    # shuffle so the 20% test split mixes early and late recordings
    for c in raw:
        order = rng.permutation(len(raw[c]))
        raw[c] = [raw[c][i] for i in order]
    train, test = {}, []
    for c, clips in raw.items():
        assert len(clips) >= 6, f"need >=6 recordings for '{c}', found {len(clips)}"
        k = max(2, int(0.2 * len(clips)))               # 80/20 split
        tr, te = clips[:-k], clips[-k:]
        feats = [extract_mfcc(y) for y in tr]
        for y in tr:
            feats += [extract_mfcc(augment(y, rng)) for _ in range(a.aug)]
        train[c] = feats
        test += [(c, extract_mfcc(y)) for y in te]
    print("Training on 80% of the recordings, testing on the other 20%...")
    model = VoiceHMM(a.states, a.mix).fit(train)
    report([c for c, _ in test], [model.predict(f)[0] for _, f in test])
    print("\nTraining final model on all recordings...")
    full = {c: [extract_mfcc(y) for y in clips] +
               [extract_mfcc(augment(y, rng)) for y in clips for _ in range(a.aug)]
            for c, clips in raw.items()}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    VoiceHMM(a.states, a.mix).fit(full).save(a.out)
    print("saved ->", a.out)


if __name__ == "__main__":
    main()
