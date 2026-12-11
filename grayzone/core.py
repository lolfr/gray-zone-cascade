"""core.py — the cascade itself: ordered stages of increasing cost, a closed label set,
explicit abstention, and a journal of which stage decided.

Every stage has three possible outcomes:

* return a ``Decision``  -> it decides, the cascade stops;
* return ``None`` or an ``Abstain`` -> "I don't know", the next stage gets the item;
* raise                  -> recorded as an error and treated as an abstention
                            (fail-closed: a broken stage never forces a decision).

A decision whose label is outside the declared label set is *rejected* (recorded,
then treated as an abstention). If every stage abstains, the cascade returns its
``fallback_label`` — typically ``"unknown"``, ``"new"`` or ``"pending_human"`` —
attributed to the pseudo-stage ``"fallback"``.

The cheap deterministic stages come first; the LLM is just another stage near the
end, so it only ever sees what the earlier stages could not settle (the gray zone).
"""
from __future__ import annotations

import json
import logging
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable, Optional, Protocol, Sequence

log = logging.getLogger("grayzone.core")

FALLBACK = "fallback"


@dataclass(frozen=True)
class Decision:
    """A stage settled the item."""
    label: str
    confidence: Optional[float] = None
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Abstain:
    """A stage explicitly passes, with a reason worth keeping in the journal
    (``"below_threshold"``, ``"daily_cap"``, ``"llm_disabled"``...)."""
    reason: str
    meta: dict = field(default_factory=dict)


class Stage(Protocol):
    """Anything with a ``name`` and a ``decide(item, ctx)`` method.

    ``ctx`` is a per-item scratch dict shared by the stages of one run: a cheap stage
    can leave candidates there for a later, more expensive one (e.g. fuzzy matching
    hands its gray-zone candidates to the LLM, which then never has to search)."""
    name: str

    def decide(self, item: Any, ctx: dict) -> "Decision | Abstain | None": ...


@dataclass
class Step:
    """One line of the per-item journal."""
    stage: str
    outcome: str                      # decided | abstained | rejected | error
    label: Optional[str] = None
    confidence: Optional[float] = None
    detail: Optional[str] = None
    ms: float = 0.0


@dataclass
class Result:
    label: str
    decided_by: str                   # stage name, or "fallback"
    confidence: Optional[float]
    meta: dict
    trace: list[Step]

    @property
    def abstained(self) -> bool:
        """True when no stage decided and the fallback label was used."""
        return self.decided_by == FALLBACK

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, default=str)


class Cascade:
    """Run an item through ``stages`` in order; the first decision wins.

    Parameters
    ----------
    stages:          ordered from cheapest/most reliable to most expensive.
    labels:          the closed label set (must contain ``fallback_label``), or a
                     predicate ``str -> bool`` when the set is dynamic (e.g. the ids
                     of catalogue items).
    fallback_label:  what to return when every stage abstains.
    journal:         optional callable receiving every ``Result`` (e.g. a JSONL writer).
    """

    def __init__(self, stages: Sequence[Stage], labels: "Iterable[str] | Callable[[str], bool]",
                 fallback_label: str = "unknown",
                 journal: Optional[Callable[[Result], None]] = None):
        self.stages = list(stages)
        if callable(labels):
            self.label_ok = labels
        else:
            self.labels = frozenset(labels)
            self.label_ok = self.labels.__contains__
        if not self.label_ok(fallback_label):
            raise ValueError(f"fallback label {fallback_label!r} must be in the label set")
        names = [s.name for s in self.stages]
        if len(set(names)) != len(names) or FALLBACK in names:
            raise ValueError(f"stage names must be unique and not {FALLBACK!r}: {names}")
        self.fallback_label = fallback_label
        self.journal = journal
        self.funnel: Counter = Counter()

    def run(self, item: Any, ctx: Optional[dict] = None) -> Result:
        ctx = {} if ctx is None else ctx
        trace: list[Step] = []
        for stage in self.stages:
            t0 = time.perf_counter()
            try:
                out = stage.decide(item, ctx)
            except Exception as exc:                      # noqa: BLE001 — fail-closed by design
                trace.append(Step(stage.name, "error", detail=f"{type(exc).__name__}: {exc}"[:200],
                                  ms=_ms(t0)))
                log.warning("stage %s failed (%s) -> treated as abstention", stage.name, exc)
                continue
            ms = _ms(t0)
            if out is None or isinstance(out, Abstain):
                trace.append(Step(stage.name, "abstained",
                                  detail=out.reason if isinstance(out, Abstain) else None, ms=ms))
                continue
            if not self.label_ok(out.label):
                trace.append(Step(stage.name, "rejected", label=out.label,
                                  confidence=out.confidence, detail="label outside the closed set",
                                  ms=ms))
                continue
            trace.append(Step(stage.name, "decided", out.label, out.confidence, ms=ms))
            return self._finish(Result(out.label, stage.name, out.confidence, dict(out.meta), trace))
        return self._finish(Result(self.fallback_label, FALLBACK, None, {}, trace))

    def _finish(self, res: Result) -> Result:
        self.funnel[res.decided_by] += 1
        if self.journal is not None:
            self.journal(res)
        return res

    def funnel_report(self) -> list[dict]:
        """Share of items settled by each stage, in cascade order (fallback last)."""
        total = sum(self.funnel.values()) or 1
        order = [s.name for s in self.stages] + [FALLBACK]
        return [{"stage": name, "n": self.funnel.get(name, 0),
                 "share": round(self.funnel.get(name, 0) / total, 3)} for name in order]


def jsonl_journal(path: str) -> Callable[[Result], None]:
    """Journal sink appending one JSON line per decision."""
    def write(res: Result) -> None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(res.to_json() + "\n")
    return write


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 3)
