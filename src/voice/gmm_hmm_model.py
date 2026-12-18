"""Left-to-right GMM-HMM written from scratch (numpy + scipy only, so it
installs on any Python version).

One model per command; classification = max length-normalised log-likelihood.
Training = Baum-Welch (EM) with scaled forward-backward.

Ported from the F6 voice prototype (``thermalgpu_ui/voice/hmm_model.py``).
"""
import pickle

import numpy as np
from scipy.special import logsumexp

LOG2PI = np.log(2 * np.pi)


class GMMHMM:
    def __init__(self, n_states=5, n_mix=2, n_iter=12, min_var=0.05, seed=0):
        self.N, self.M, self.n_iter, self.min_var, self.seed = n_states, n_mix, n_iter, min_var, seed

    # ---------- init ----------
    def _init(self, seqs):
        N, M = self.N, self.M
        rng = np.random.default_rng(self.seed)
        D = seqs[0].shape[1]
        self.pi = np.zeros(N)
        self.pi[0] = 1.0                                      # always start in state 0
        A = np.zeros((N, N))
        for i in range(N - 1):
            A[i, i] = A[i, i + 1] = 0.5                       # stay or move right only
        A[-1, -1] = 1.0
        self.A = A
        self.mu = np.zeros((N, M, D))
        self.var = np.ones((N, M, D))
        self.w = np.full((N, M), 1.0 / M)
        allx = np.vstack(seqs)
        for j in range(N):                                    # uniform segmentation init
            chunk = np.vstack([s[j * len(s) // N:(j + 1) * len(s) // N] for s in seqs])
            if len(chunk) < M:
                chunk = allx
            pick = rng.choice(len(chunk), M, replace=False)
            self.mu[j] = chunk[pick]
            self.var[j] = np.tile(chunk.var(0) + self.min_var, (M, 1))

    # ---------- inference (log domain: numerically stable) ----------
    def _comp_loglik(self, X):
        diff = X[:, None, None, :] - self.mu[None]
        ll = -0.5 * (diff ** 2 / self.var[None] + np.log(self.var[None]) + LOG2PI).sum(-1)
        return ll + np.log(self.w + 1e-300)[None]            # (T, N, M)

    def _logA(self):
        with np.errstate(divide="ignore"):
            return np.log(self.A)

    def _forward_backward(self, X, need_beta=True):
        """Path must start in state 0 and end in the last state (left-to-right)."""
        N, T = self.N, len(X)
        ll = self._comp_loglik(X)
        lb = logsumexp(ll, axis=2)                            # (T, N)
        lA = self._logA()
        stay = np.diag(lA)                                    # log A[i,i]
        move = np.array([lA[i, i + 1] for i in range(N - 1)])  # log A[i,i+1]
        la = np.full((T, N), -np.inf)
        la[0, 0] = lb[0, 0]
        for t in range(1, T):
            from_left = np.concatenate(([-np.inf], la[t - 1, :-1] + move))
            la[t] = lb[t] + np.logaddexp(la[t - 1] + stay, from_left)
        loglik = la[T - 1, N - 1]
        if not need_beta:
            return ll, lb, la, None, loglik
        lbeta = np.full((T, N), -np.inf)
        lbeta[T - 1, N - 1] = 0.0
        for t in range(T - 2, -1, -1):
            nxt = lb[t + 1] + lbeta[t + 1]
            to_right = np.concatenate((move + nxt[1:], [-np.inf]))
            lbeta[t] = np.logaddexp(stay + nxt, to_right)
        return ll, lb, la, lbeta, loglik

    def score(self, X):
        ll = self._forward_backward(X, need_beta=False)[-1]
        return ll if np.isfinite(ll) else -1e9 * len(X)

    # ---------- training (Baum-Welch) ----------
    def fit(self, seqs):
        self._init(seqs)
        N, M, D = self.N, self.M, seqs[0].shape[1]
        seqs = [s for s in seqs if len(s) >= N]
        for _ in range(self.n_iter):
            sg, sgx, sgxx = np.zeros((N, M)), np.zeros((N, M, D)), np.zeros((N, M, D))
            stay_c, move_c = np.zeros(N), np.zeros(N - 1)
            for X in seqs:
                ll, lb, la, lbeta, total = self._forward_backward(X)
                if not np.isfinite(total):
                    continue
                gamma = np.exp(la + lbeta - total)                       # (T, N)
                lA = self._logA()
                nxt = lb[1:] + lbeta[1:]
                stay_c += np.exp(la[:-1] + np.diag(lA)[None] + nxt - total).sum(0)
                mv = np.array([lA[i, i + 1] for i in range(N - 1)])
                move_c += np.exp(la[:-1, :-1] + mv[None] + nxt[:, 1:] - total).sum(0)
                g = gamma[:, :, None] * np.exp(ll - lb[:, :, None])      # (T, N, M)
                sg += g.sum(0)
                sgx += np.einsum("tnm,td->nmd", g, X)
                sgxx += np.einsum("tnm,td->nmd", g, X * X)
            alive = sg > 1e-3
            den = sg[..., None] + 1e-10
            mu = sgx / den
            var = np.maximum(sgxx / den - mu ** 2, self.min_var)
            self.mu = np.where(alive[..., None], mu, self.mu)
            self.var = np.where(alive[..., None], var, self.var)
            w = np.maximum(sg / (sg.sum(1, keepdims=True) + 1e-10), 1e-3)
            self.w = w / w.sum(1, keepdims=True)
            for i in range(N - 1):
                tot = stay_c[i] + move_c[i]
                if tot > 1e-8:
                    self.A[i, i], self.A[i, i + 1] = stay_c[i] / tot, move_c[i] / tot
            self.A[i + 1, i + 1] = 1.0
        return self


class VoiceHMM:
    """Bank of one GMMHMM per command."""

    def __init__(self, n_states=5, n_mix=2):
        self.n_states, self.n_mix = n_states, n_mix
        self.models = {}

    def fit(self, data):
        """data: {command: [feature arrays (T,39), ...]}"""
        for cmd, seqs in data.items():
            self.models[cmd] = GMMHMM(self.n_states, self.n_mix).fit(seqs)
        return self

    def scores(self, feats):
        return {c: m.score(feats) / len(feats) for c, m in self.models.items()}

    def predict(self, feats, min_margin=0.0):
        s = {c: (v if np.isfinite(v) else -1e9) for c, v in self.scores(feats).items()}
        ranked = sorted(s, key=s.get, reverse=True)
        margin = s[ranked[0]] - s[ranked[1]] if len(ranked) > 1 else np.inf
        return (ranked[0] if margin >= min_margin else None), s, margin

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def _register_legacy_aliases() -> None:
        """The shipped ``models/voice_hmm_v2.pkl`` was pickled under the F6
        prototype's package path (``thermalgpu_ui.voice.hmm_model``). Alias the
        old module names to this module so ``pickle`` can resolve the classes.
        """
        import sys
        import types
        for pkg in ("thermalgpu_ui", "thermalgpu_ui.voice"):
            if pkg not in sys.modules:
                sys.modules[pkg] = types.ModuleType(pkg)
        for name in ("thermalgpu_ui.voice.hmm_model", "thermalgpu_ui.voice.features"):
            mod = types.ModuleType(name)
            mod.GMMHMM = GMMHMM
            mod.VoiceHMM = VoiceHMM
            sys.modules[name] = mod

    @staticmethod
    def load(path):
        VoiceHMM._register_legacy_aliases()
        with open(path, "rb") as f:
            return pickle.load(f)
