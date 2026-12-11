"""shadow.py — run a second classifier in the SHADOW of the primary one and use their
disagreements as an error signal.

In production the primary mail router (an LLM behind a closed enum) decides and
routes; afterwards a second model (a small fine-tuned encoder that returns a real
probability distribution) is asked the same question. Its answer has NO effect: it
is only journaled next to the primary's. Over weeks, the disagreement log becomes a
labelled review queue: a human checks the disagreements and says who was right, and
the resulting labels train the next version of the shadow model.

``ShadowRunner`` reproduces the operational rules of that setup:

* the shadow is called AFTER the primary decision and can never change it;
* any exception in the shadow is swallowed and opens a circuit breaker for
  ``pause_s`` seconds, so a dead shadow model does not cost one timeout per item;
* everything needed for the report is recorded (both labels and confidences).

``report()`` computes agreement, confident disagreements and — when a ground truth
is available for some items — who was right on each disagreement.
``metrics.py`` holds the calibration metrics used to decide whether the shadow is
good enough to be promoted to a cascade stage.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

# shadow(item) -> (label, confidence, probabilities)
ShadowFn = Callable[[Any], "tuple[str, float, dict]"]


@dataclass
class ShadowRecord:
    item_id: Any
    primary_label: str
    primary_confidence: Optional[float]
    primary_source: str
    shadow_label: str
    shadow_confidence: float
    shadow_probs: dict = field(default_factory=dict)
    latency_ms: float = 0.0

    @property
    def agree(self) -> bool:
        return self.primary_label == self.shadow_label


class ShadowRunner:
    def __init__(self, shadow: ShadowFn, tag: str = "shadow", pause_s: float = 600.0,
                 clock: Callable[[], float] = time.monotonic):
        self.shadow, self.tag, self.pause_s, self.clock = shadow, tag, pause_s, clock
        self.records: list[ShadowRecord] = []
        self.errors = 0
        self._open_until = 0.0

    def observe(self, item_id: Any, item: Any, primary_label: str,
                primary_confidence: Optional[float] = None, primary_source: str = "") -> None:
        """Journal the shadow's opinion on an item the primary has ALREADY decided."""
        if self.clock() < self._open_until:
            return                                         # breaker open: skip silently
        t0 = time.perf_counter()
        try:
            label, conf, probs = self.shadow(item)
        except Exception:                                  # noqa: BLE001 — never propagate
            self.errors += 1
            self._open_until = self.clock() + self.pause_s
            return
        self.records.append(ShadowRecord(
            item_id, primary_label, primary_confidence, primary_source, label, float(conf),
            dict(probs or {}), round((time.perf_counter() - t0) * 1000, 3)))

    def report(self, truth: Optional[dict] = None, confident: float = 0.9) -> dict:
        return agreement_report(self.records, truth=truth, confident=confident)


def agreement_report(records: list[ShadowRecord], truth: Optional[dict] = None,
                     confident: float = 0.9) -> dict:
    """Agreement statistics; with ``truth`` ({item_id: label}), arbitration of the
    disagreements (who was right: primary, shadow, neither)."""
    n = len(records)
    agree = sum(r.agree for r in records)
    sure = [r for r in records if r.shadow_confidence >= confident]
    per_label: dict[str, dict] = {}
    for r in records:
        d = per_label.setdefault(r.primary_label, {"n": 0, "agree": 0})
        d["n"] += 1
        d["agree"] += int(r.agree)
    confusions = Counter((r.primary_label, r.shadow_label) for r in records if not r.agree)
    out = {
        "n": n,
        "agree": agree,
        "agreement_rate": round(agree / n, 3) if n else None,
        f"shadow_confident_ge_{confident}": len(sure),
        f"confident_agreement_rate": round(sum(r.agree for r in sure) / len(sure), 3) if sure else None,
        "per_primary_label": dict(sorted(per_label.items(), key=lambda kv: -kv[1]["n"])),
        "top_confusions": [f"{a} -> {b} x{k}" for (a, b), k in confusions.most_common(8)],
    }
    if truth:
        judged = [r for r in records if not r.agree and r.item_id in truth]
        verdict = Counter()
        confident_wrong = 0
        for r in judged:
            t = truth[r.item_id]
            if t == r.primary_label:
                verdict["primary_right"] += 1
            elif t == r.shadow_label:
                verdict["shadow_right"] += 1
            else:
                verdict["neither"] += 1
            if r.shadow_confidence >= confident and t != r.shadow_label:
                confident_wrong += 1
        out["disagreements_judged"] = len(judged)
        out["arbitration"] = dict(verdict)
        out[f"shadow_wrong_at_ge_{confident}"] = confident_wrong
    return out
