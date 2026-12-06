"""
Real-time anomaly detection on machine-sensor data with Hidden Markov Models.

Pipeline
--------
1. Simulate normal sensor data (vibration, temperature, motor current) and a test
   stream containing five injected faults.
2. Select the number of hidden states with BIC and held-out log-likelihood.
3. Train a Gaussian-emission HMM (hmmlearn) on normal data only.
4. Derive an anomaly threshold from the distribution of normal window likelihoods.
5. Score the test stream with a sliding window (batch and streaming variants).
6. Evaluate against ground truth and plot results.

Run:  python anomaly_detector.py
"""
from __future__ import annotations

import json
import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SEED = 42
FEATURES = ["Vibration (mm/s)", "Temperature (°C)", "Motor current (A)"]
OUT_DIR = Path("results")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Config:
    window: int = 30              # sliding-window length (time steps)
    stride: int = 1               # window step
    percentile: float = 0.5       # threshold = this percentile of normal window scores
    min_consecutive: int = 3      # consecutive low windows required to raise an alarm
    candidate_states: tuple = (1, 2, 3, 4, 5, 6)
    n_iter: int = 100
    train_len: int = 12_000
    test_len: int = 4_000
    seq_len: int = 500            # training stream is cut into sequences of this length


# --------------------------------------------------------------------------- #
# 1. Data simulation
# --------------------------------------------------------------------------- #
# Three operating regimes of a machine: idle, normal load and high load.
_MEANS = np.array([[0.2, 40.0, 2.0], [1.0, 55.0, 5.0], [1.8, 70.0, 8.0]])
_STDS = np.array([[0.12, 1.5, 0.2], [0.15, 2.0, 0.3], [0.20, 2.5, 0.4]])
_TRANS = np.array([[0.97, 0.03, 0.00],
                   [0.02, 0.96, 0.02],
                   [0.00, 0.04, 0.96]])


def simulate_normal(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample `n` readings from the three-regime Markov process (normal operation)."""
    states = np.empty(n, dtype=int)
    states[0] = 1
    for t in range(1, n):
        states[t] = rng.choice(3, p=_TRANS[states[t - 1]])
    return rng.normal(_MEANS[states], _STDS[states])


def inject_anomalies(x: np.ndarray, rng: np.random.Generator):
    """Corrupt a normal stream with five fault types; return data, labels, event list."""
    x = x.copy()
    labels = np.zeros(len(x), dtype=bool)
    events = []

    def mark(name, a, b):
        labels[a:b] = True
        events.append({"name": name, "start": a, "end": b})

    a, b = 600, 650                                   # bearing-wear vibration burst
    x[a:b, 0] += 1.6
    mark("Vibration burst", a, b)

    a, b = 1500, 1600                                 # cooling failure: temperature drift
    x[a:b, 1] += np.linspace(0, 16, b - a)
    mark("Temperature drift", a, b)

    a, b = 2300, 2360                                 # loose mount: noisy vibration
    x[a:b, 0] += rng.normal(0, 0.7, b - a)
    mark("Variance burst", a, b)

    a, b = 3000, 3060                                 # sensor/regime mismatch (cross-feature)
    x[a:b, 0], x[a:b, 2] = 0.2 + rng.normal(0, 0.1, b - a), 2.0 + rng.normal(0, 0.2, b - a)
    x[a:b, 1] = 70 + rng.normal(0, 2.5, b - a)
    mark("Regime mismatch", a, b)

    a, b = 3500, 3550                                 # electrical fault: current offset
    x[a:b, 2] += 3.0
    mark("Current offset", a, b)
    return x, labels, events


# --------------------------------------------------------------------------- #
# 2. Model selection and training
# --------------------------------------------------------------------------- #
def _n_params(k: int, d: int) -> int:
    """Free parameters of a diagonal-covariance Gaussian HMM."""
    return (k - 1) + k * (k - 1) + 2 * k * d


def fit_hmm(x: np.ndarray, lengths: list[int], k: int, cfg: Config) -> GaussianHMM:
    model = GaussianHMM(n_components=k, covariance_type="diag", n_iter=cfg.n_iter,
                        tol=1e-3, random_state=SEED)
    return model.fit(x, lengths)


def select_model(train, val, train_lengths, val_lengths, cfg: Config):
    """Fit one HMM per candidate size; report BIC, AIC and held-out log-likelihood."""
    n, d = len(train), train.shape[1]
    rows = []
    for k in cfg.candidate_states:
        model = fit_hmm(train, train_lengths, k, cfg)
        ll = model.score(train, train_lengths)
        p = _n_params(k, d)
        rows.append({"k": k, "loglik": ll, "bic": p * np.log(n) - 2 * ll,
                     "aic": 2 * p - 2 * ll,
                     "val_ll_per_step": model.score(val, val_lengths) / len(val)})
    best = min(rows, key=lambda r: r["bic"])["k"]
    return best, rows


# --------------------------------------------------------------------------- #
# 3. Sliding-window scoring and thresholding
# --------------------------------------------------------------------------- #
def window_scores(model: GaussianHMM, x: np.ndarray, window: int, stride: int = 1):
    """Per-step log-likelihood of every window; returns (end_indices, scores)."""
    ends = np.arange(window, len(x) + 1, stride)
    scores = np.array([model.score(x[e - window:e]) / window for e in ends])
    return ends, scores


def set_threshold(scores: np.ndarray, percentile: float) -> float:
    """Anomaly threshold: low percentile of the normal-data window likelihoods."""
    return float(np.percentile(scores, percentile))


def alarms_from_scores(ends, scores, threshold, n, window, min_consecutive):
    """Convert window scores to a per-sample alarm mask.

    A window is 'low' if its score is below the threshold; an alarm requires
    `min_consecutive` low windows in a row (suppresses isolated false alarms).
    Each persistent alarm is attributed to the *centre* sample of its window, which
    halves the localisation error compared with shading the whole window.
    """
    low = scores < threshold
    persistent = np.zeros_like(low)
    run = 0
    for i, flag in enumerate(low):
        run = run + 1 if flag else 0
        if run >= min_consecutive:
            persistent[i - min_consecutive + 1:i + 1] = True
    mask = np.zeros(n, dtype=bool)
    mask[ends[persistent] - window // 2] = True
    return mask, persistent


class StreamingDetector:
    """Real-time detector: feed one sample at a time, get a score and alarm flag."""

    def __init__(self, model, scaler, threshold, window, min_consecutive):
        self.model, self.scaler, self.threshold = model, scaler, threshold
        self.window, self.min_consecutive = window, min_consecutive
        self.buffer = deque(maxlen=window)
        self._run = 0

    def update(self, sample: np.ndarray):
        self.buffer.append(self.scaler.transform(sample.reshape(1, -1))[0])
        if len(self.buffer) < self.window:
            return None, False
        score = self.model.score(np.asarray(self.buffer)) / self.window
        self._run = self._run + 1 if score < self.threshold else 0
        return score, self._run >= self.min_consecutive


# --------------------------------------------------------------------------- #
# 4. Evaluation
# --------------------------------------------------------------------------- #
def evaluate(mask: np.ndarray, labels: np.ndarray, events: list[dict]) -> dict:
    """Point-level precision/recall/F1, event-level detection and false-alarm episodes."""
    tp = int((mask & labels).sum()); fp = int((mask & ~labels).sum())
    fn = int((~mask & labels).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    detected = [bool(mask[e["start"]:e["end"]].any()) for e in events]
    delays = [int(np.argmax(mask[e["start"]:e["end"]])) if d else None
              for e, d in zip(events, detected)]
    # false-alarm episodes = contiguous alarm regions that never overlap a true event
    regions = _regions(mask)
    false_alarms = sum(not labels[a:b].any() for a, b in regions)
    return {"precision": prec, "recall": rec, "f1": f1,
            "events_detected": int(sum(detected)), "events_total": len(events),
            "false_alarm_episodes": int(false_alarms), "per_event": detected,
            "delay_steps": delays}


def _regions(mask: np.ndarray):
    edges = np.diff(mask.astype(int), prepend=0, append=0)
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))


def zscore_baseline(train, test, k=4.0):
    """Univariate baseline: flag a sample if any feature is > k sigma from the mean."""
    mu, sd = train.mean(0), train.std(0)
    return (np.abs((test - mu) / sd) > k).any(axis=1)


# --------------------------------------------------------------------------- #
# 5. Plotting
# --------------------------------------------------------------------------- #
def plot_model_selection(rows, best, path):
    ks = [r["k"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ks, [r["bic"] for r in rows], "o-", label="BIC")
    ax[0].plot(ks, [r["aic"] for r in rows], "s--", label="AIC")
    ax[0].axvline(best, color="green", ls=":", label=f"chosen K = {best}")
    ax[0].set(xlabel="Hidden states K", ylabel="Information criterion (lower is better)",
              title="BIC / AIC"); ax[0].legend()
    ax[1].plot(ks, [r["val_ll_per_step"] for r in rows], "o-", color="darkorange")
    ax[1].axvline(best, color="green", ls=":")
    ax[1].set(xlabel="Hidden states K", ylabel="Log-likelihood per step",
              title="Held-out validation likelihood")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_threshold(normal_scores, threshold, path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(normal_scores, bins=60, color="steelblue", alpha=0.8)
    ax.axvline(threshold, color="red", lw=2, label=f"threshold = {threshold:.2f}")
    ax.set(xlabel="Window log-likelihood per step", ylabel="Count",
           title="Normal-data window likelihood distribution"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_detection(test, labels, mask, events, path):
    fig, axes = plt.subplots(len(FEATURES), 1, figsize=(12, 7.5), sharex=True)
    for i, (ax, name) in enumerate(zip(axes, FEATURES)):
        ax.plot(test[:, i], lw=0.7, color="black")
        for a, b in _regions(mask):
            ax.axvspan(a, b, color="red", alpha=0.25,
                       label="Detected anomaly" if (a, b) == _regions(mask)[0] and i == 0 else None)
        for e in events:
            ax.axvspan(e["start"], e["end"], ymin=0, ymax=0.06, color="limegreen",
                       label="True fault" if e is events[0] and i == 0 else None)
        ax.set_ylabel(name, fontsize=9)
    axes[0].legend(loc="upper right", ncol=2)
    axes[0].set_title("Sensor stream with detected anomaly regions")
    axes[-1].set_xlabel("Time step")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_scores(ends, scores, threshold, events, path):
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.plot(ends, scores, lw=0.8, color="navy", label="Window log-likelihood / step")
    ax.axhline(threshold, color="red", ls="--", label="Threshold")
    for e in events:
        ax.axvspan(e["start"], e["end"], color="limegreen", alpha=0.25)
    ax.set(xlabel="Time step (window end)", ylabel="Log-likelihood / step",
           title="Sliding-window likelihood (green = true faults)")
    ax.set_ylim(max(scores.min(), threshold - 60), scores.max() + 1)
    ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(cfg: Config = Config()):
    OUT_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    # Data: 80% of the normal stream trains the model, 20% calibrates the threshold.
    normal = simulate_normal(cfg.train_len, rng)
    split = int(0.8 * cfg.train_len)
    scaler = StandardScaler().fit(normal[:split])
    train, calib = scaler.transform(normal[:split]), scaler.transform(normal[split:])
    test_raw, labels, events = inject_anomalies(simulate_normal(cfg.test_len, rng), rng)
    test = scaler.transform(test_raw)
    tr_len = [cfg.seq_len] * (len(train) // cfg.seq_len)
    train = train[:sum(tr_len)]
    ca_len = [cfg.seq_len] * (len(calib) // cfg.seq_len)
    calib = calib[:sum(ca_len)]

    # Model selection and final training
    best_k, rows = select_model(train, calib, tr_len, ca_len, cfg)
    model = fit_hmm(train, tr_len, best_k, cfg)

    # Threshold from the normal data's window-likelihood distribution
    _, normal_scores = window_scores(model, calib, cfg.window, cfg.stride)
    threshold = set_threshold(normal_scores, cfg.percentile)

    # Sliding-window detection on the test stream
    ends, scores = window_scores(model, test, cfg.window, cfg.stride)
    mask, _ = alarms_from_scores(ends, scores, threshold, len(test), cfg.window,
                                 cfg.min_consecutive)
    hmm_metrics = evaluate(mask, labels, events)
    base_metrics = evaluate(zscore_baseline(normal[:split], test_raw), labels, events)

    # Streaming demo (verifies online scoring equals batch scoring)
    det = StreamingDetector(model, scaler, threshold, cfg.window, cfg.min_consecutive)
    stream_scores = [s for s, _ in (det.update(s) for s in test_raw) if s is not None]
    assert np.allclose(stream_scores, scores), "streaming and batch scores differ"

    # Figures and summary
    plot_model_selection(rows, best_k, OUT_DIR / "fig1_model_selection.png")
    plot_threshold(normal_scores, threshold, OUT_DIR / "fig2_threshold.png")
    plot_detection(test_raw, labels, mask, events, OUT_DIR / "fig3_detection.png")
    plot_scores(ends, scores, threshold, events, OUT_DIR / "fig4_scores.png")
    summary = {"best_k": best_k, "threshold": threshold, "model_selection": rows,
               "hmm": hmm_metrics, "zscore_baseline": base_metrics, "events": events,
               "transmat": np.round(model.transmat_, 3).tolist(),
               "means_original_units": np.round(scaler.inverse_transform(model.means_), 2).tolist()}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    headline = {k: summary[k] for k in ("best_k", "threshold", "hmm", "zscore_baseline")}
    print(json.dumps(headline, indent=2))


if __name__ == "__main__":
    main()
