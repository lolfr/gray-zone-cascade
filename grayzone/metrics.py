"""metrics.py — is a cheap stage good enough to decide on its own?

Ported from the evaluation script of the shadow mail classifier. The question a
cascade needs answered is not "what is the accuracy" but:

    at confidence threshold s, what share of items would this stage settle alone,
    and how often would it be right on that share?

plus two guards:

* ECE (expected calibration error): does a stated 0.9 really mean 90 %?
* confident errors: how many items are wrong at confidence >= 0.9. These are the
  dangerous ones — a cascade stage that is *sure and wrong* never hands the item on.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.95)


def ece(confidences: Sequence[float], correct: Sequence[bool], bins: int = 10) -> float:
    """Expected calibration error over ``bins`` equal-width confidence bins."""
    n = len(confidences)
    if n == 0:
        return 0.0
    total = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        idx = [k for k, c in enumerate(confidences) if (c > lo or (i == 0 and c == 0)) and c <= hi]
        if idx:
            mean_conf = sum(confidences[k] for k in idx) / len(idx)
            acc = sum(bool(correct[k]) for k in idx) / len(idx)
            total += len(idx) / n * abs(mean_conf - acc)
    return round(total, 4)


def coverage(confidences: Sequence[float], correct: Sequence[bool],
             thresholds: Sequence[float] = THRESHOLDS) -> dict:
    """{threshold: {"share_decided", "accuracy"}} for a stage that decides only
    when its confidence is >= threshold."""
    n = len(confidences)
    out = {}
    for s in thresholds:
        sel = [k for k, c in enumerate(confidences) if c >= s]
        out[str(s)] = {
            "share_decided": round(len(sel) / n, 3) if n else 0.0,
            "accuracy": round(sum(bool(correct[k]) for k in sel) / len(sel), 3) if sel else None,
        }
    return out


def evaluate(predictions: Sequence[tuple[str, float]], truth: Sequence[str],
             confident: float = 0.9) -> dict:
    """Full evaluation of (label, confidence) predictions against true labels."""
    correct = [p == t for (p, _), t in zip(predictions, truth)]
    confs = [c for _, c in predictions]
    confusions = Counter((t, p) for (p, _), t in zip(predictions, truth) if p != t)
    n = len(truth)
    return {
        "n": n,
        "accuracy": round(sum(correct) / n, 3) if n else None,
        "ece": ece(confs, correct),
        f"confident_errors_ge_{confident}": sum(1 for c, ok in zip(confs, correct)
                                                 if c >= confident and not ok),
        "coverage": coverage(confs, correct),
        "top_confusions": [f"{t} -> {p} x{k}" for (t, p), k in confusions.most_common(8)],
    }
