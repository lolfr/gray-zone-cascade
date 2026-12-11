"""incidents.py — correlate incoming events (mails, notifications) into INCIDENTS.

Ported from the "insight-gates" service. A failed-payment alert followed two days
later by a receipt are two fronts of the same signal (SET, then RESET): the useful
object is an incident with a life cycle (open -> resolved), not two events.

The cascade (cost increases downwards, each gate may decide or pass):

    gate 0  exact hash        SHA-256 of normalised text       -> duplicate
    gate 1  deterministic     mail threading, then >= 2 strong  -> attach
                              entities in a time window
    gate 2  lexical           SQLite FTS5/BM25 top-k, then      -> attach (score >= 90)
                              token_set_ratio                    gray zone (70..90) -> gate 3
    gate 3  LLM, gray only    constrained JSON, candidates only -> attach or pass
    fallback                                                    -> new incident

Rules carried over from production:

* a gate never forces an uncertain decision — a false attachment costs more than an
  LLM call, and an LLM call costs more than a new incident;
* gate 3 is fail-closed: low confidence, relation "related"/"new", daily cap reached,
  model error, or an ``incident_id`` that was not among the candidates shown
  (anti-hallucination) -> new incident;
* events are immutable; attachments are reversible (``incident_id`` can be updated);
  nothing is ever deleted;
* every decision stores its gate and its evidence (``decision_meta``), and
  ``v_gate_funnel`` gives the per-gate distribution used to tune thresholds.
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from ..core import Abstain, Cascade, Decision
from ..llm import DisabledLLM, LLMClient
from ..text import dedup_key, token_set_ratio
from . import entities as ent

LABELS = ("duplicate", "attach", "new")

DEFAULT_CONFIG = {
    "window_hours": 72,        # gate 1: open incidents, or closed less than this ago
    "fts_days": 14,            # gate 2: FTS search window
    "fts_top_k": 5,            # gate 2: BM25 candidates
    "fuzz_attach": 90,         # gate 2: score >= -> attach
    "fuzz_gray": 70,           # gate 2: fuzz_gray <= score < fuzz_attach -> gray zone
    "max_candidates": 3,       # gate 3: incidents shown to the model
    "llm_confidence_min": 0.6,
    "llm_daily_cap": 20,
    "denylist_domains": ["mail.example", "bulk-mailer.example"],
}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS incident (
  id              INTEGER PRIMARY KEY,
  correlation_key TEXT,
  state           TEXT NOT NULL DEFAULT 'open' CHECK (state IN ('open','resolved','reopened')),
  severity        TEXT,
  opened_at       TEXT NOT NULL,
  resolved_at     TEXT,
  summary         TEXT
);
CREATE TABLE IF NOT EXISTS event (
  id            INTEGER PRIMARY KEY,
  incident_id   INTEGER REFERENCES incident(id),
  kind          TEXT,
  source        TEXT,
  occurred_at   TEXT NOT NULL,
  dedup_key     TEXT NOT NULL UNIQUE,
  entities_json TEXT,
  raw_text      TEXT NOT NULL,
  message_id    TEXT,
  mail_refs     TEXT,
  gate          TEXT,
  decision      TEXT,
  decision_meta TEXT
);
CREATE INDEX IF NOT EXISTS idx_event_occurred ON event(occurred_at);
CREATE INDEX IF NOT EXISTS idx_event_msgid ON event(message_id);
CREATE VIRTUAL TABLE IF NOT EXISTS event_fts USING fts5(
  raw_text, content='event', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS event_ai AFTER INSERT ON event BEGIN
  INSERT INTO event_fts(rowid, raw_text) VALUES (new.id, new.raw_text);
END;
CREATE TABLE IF NOT EXISTS gate3_journal (
  id INTEGER PRIMARY KEY, occurred_at TEXT NOT NULL, event_key TEXT,
  relation TEXT, confidence REAL, kept INTEGER
);
CREATE VIEW IF NOT EXISTS v_gate_funnel AS
  SELECT date(occurred_at) AS day, COALESCE(gate, 'fallback') AS gate, decision, COUNT(*) AS n
  FROM event GROUP BY 1, 2, 3;
"""

_MSGID = re.compile(r"<[^>]+>")
_WORD = re.compile(r"\w+", re.UNICODE)


@dataclass
class Event:
    """An incoming event, immutable once stored. ``occurred_at`` is ISO 8601 UTC."""
    raw_text: str
    occurred_at: str
    source: str = "mail"
    kind: str = "info"                 # alert | resolution | info
    message_id: Optional[str] = None
    mail_refs: Optional[str] = None    # In-Reply-To + References
    severity: Optional[str] = None
    entities: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return dedup_key(self.raw_text)


def mail_event(subject: str, body: str, sender: str, occurred_at: str, *,
               message_id: Optional[str] = None, mail_refs: Optional[str] = None) -> Event:
    """Factory used by ingestion AND tests (same code path)."""
    text = " ".join(p for p in ((subject or "").strip(), (body or "").strip()) if p)
    return Event(raw_text=text, occurred_at=occurred_at, kind=ent.guess_kind(text),
                 message_id=message_id, mail_refs=mail_refs,
                 entities=ent.extract(text, sender))


def connect(path: str = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    return conn


# ── gates ──────────────────────────────────────────────────────────────────
class _Gate:
    def __init__(self, conn: sqlite3.Connection, cfg: dict):
        self.conn, self.cfg = conn, cfg


class ExactHashGate(_Gate):
    name = "g0_exact_hash"

    def decide(self, ev: Event, ctx: dict):
        row = self.conn.execute("SELECT id, incident_id FROM event WHERE dedup_key = ?",
                                (ev.key,)).fetchone()
        if row is None:
            return None
        return Decision("duplicate", 1.0, {"incident_id": row["incident_id"],
                                           "existing_event": row["id"]})


class DeterministicGate(_Gate):
    """1a: mail threading (In-Reply-To/References -> known Message-ID).
    1b: >= 2 strong entities in common with an event of a live incident, within the window."""
    name = "g1_thread_entities"

    def decide(self, ev: Event, ctx: dict):
        refs = _MSGID.findall(ev.mail_refs or "")
        if refs:
            row = self.conn.execute(
                f"SELECT incident_id FROM event WHERE message_id IN ({','.join('?' * len(refs))}) "
                "AND incident_id IS NOT NULL ORDER BY id LIMIT 1", refs).fetchone()
            if row is not None:
                return Decision("attach", 1.0, {"incident_id": row["incident_id"], "via": "threading"})
        lower = (datetime.fromisoformat(ev.occurred_at)
                 - timedelta(hours=self.cfg["window_hours"])).isoformat()
        rows = self.conn.execute(
            "SELECT e.incident_id, e.entities_json FROM event e JOIN incident i ON e.incident_id = i.id "
            "WHERE e.occurred_at >= ? AND e.occurred_at <= ? "
            "  AND (i.state != 'resolved' OR i.resolved_at >= ?) ORDER BY e.occurred_at",
            (lower, ev.occurred_at, lower)).fetchall()
        deny = self.cfg.get("denylist_domains", ())
        for r in rows:
            n = ent.common_strong(ev.entities, json.loads(r["entities_json"] or "{}"), deny)
            if n >= 2:
                return Decision("attach", 1.0, {"incident_id": r["incident_id"],
                                                "via": "entities", "common": n})
        return None


def _fts_query(text: str, max_terms: int = 24) -> str:
    """Safe FTS5 query: distinct terms of >= 3 chars, each quoted, OR-ed."""
    seen, terms = set(), []
    for t in _WORD.findall(text.lower()):
        if len(t) >= 3 and t not in seen:
            seen.add(t)
            terms.append(t)
            if len(terms) >= max_terms:
                break
    return " OR ".join(f'"{t}"' for t in terms)


class LexicalGate(_Gate):
    """FTS5/BM25 -> top-k, then token_set_ratio. Candidates whose identifying entities
    conflict (different card, different id) are removed BEFORE scoring: a shared
    template must never win over a contradicting identifier."""
    name = "g2_fts_fuzzy"

    def decide(self, ev: Event, ctx: dict):
        q = _fts_query(ev.raw_text)
        if not q:
            return None
        lower = (datetime.fromisoformat(ev.occurred_at)
                 - timedelta(days=self.cfg["fts_days"])).isoformat()
        rows = self.conn.execute(
            "SELECT e.id, e.incident_id, e.raw_text, e.entities_json "
            "FROM event_fts f JOIN event e ON e.id = f.rowid "
            "WHERE event_fts MATCH ? AND e.occurred_at >= ? AND e.occurred_at <= ? "
            "  AND e.incident_id IS NOT NULL ORDER BY bm25(event_fts) LIMIT ?",
            (q, lower, ev.occurred_at, self.cfg["fts_top_k"])).fetchall()
        scored = sorted(((token_set_ratio(ev.raw_text, r["raw_text"]), r) for r in rows
                         if not ent.in_conflict(ev.entities, json.loads(r["entities_json"] or "{}"))),
                        key=lambda x: x[0], reverse=True)
        if not scored:
            return None
        score, best = scored[0]
        if score >= self.cfg["fuzz_attach"]:
            return Decision("attach", round(score / 100, 3),
                            {"incident_id": best["incident_id"], "via": "fuzzy",
                             "score": round(score, 1)})
        if score >= self.cfg["fuzz_gray"]:
            ctx["gray_zone"] = [{"incident_id": r["incident_id"], "score": round(s, 1)}
                                for s, r in scored[: self.cfg["max_candidates"]]]
            return Abstain("gray_zone", {"best_score": round(score, 1)})
        return Abstain("below_gray", {"best_score": round(score, 1)})


ARBITER_SCHEMA = {
    "type": "object",
    "properties": {
        "relation": {"type": "string", "enum": ["duplicate", "update", "related", "new"]},
        "incident_id": {"type": "integer"},
        "new_state": {"type": "string", "enum": ["open", "resolved", "none"]},
        "confidence": {"type": "number"},
    },
    "required": ["relation", "incident_id", "new_state", "confidence"],
    "additionalProperties": False,
}

ARBITER_SYSTEM = (
    "You are an incident-correlation arbiter. You get a NEW event and candidate "
    "INCIDENTS. Decide whether the new event belongs to ONE candidate. You do not "
    "write anything, you CLASSIFY. Answer strictly in JSON following the schema.\n"
    "- relation: \"update\" (same incident progressing or resolving), \"duplicate\" "
    "(same event already present), \"related\" (linked but a DISTINCT incident), "
    "\"new\" (no link).\n"
    "- incident_id: the candidate's id; 0 if relation is \"new\".\n"
    "- new_state: \"resolved\" if the event closes the incident, \"open\" if it opens "
    "or continues it, \"none\" otherwise.\n"
    "- confidence: 0..1. When in doubt, give a LOW confidence.\n"
    "Only attach when sure: a false attachment costs more than a doubt.")


class LLMArbiterGate(_Gate):
    name = "g3_llm"

    def __init__(self, conn, cfg, client: LLMClient):
        super().__init__(conn, cfg)
        self.client = client

    def _under_cap(self, ev: Event) -> bool:
        n = self.conn.execute("SELECT COUNT(*) FROM gate3_journal WHERE substr(occurred_at,1,10)=?",
                              (ev.occurred_at[:10],)).fetchone()[0]
        return n < self.cfg["llm_daily_cap"]

    def _journal(self, ev, relation, conf, kept):
        self.conn.execute("INSERT INTO gate3_journal (occurred_at, event_key, relation, confidence, kept)"
                          " VALUES (?,?,?,?,?)", (ev.occurred_at, ev.key, relation, conf, int(kept)))

    def _candidates(self, gray: list[dict]) -> list[dict]:
        """Each candidate is REDUCED to {id, state, summary, aggregated entities, last
        event}: never the full text of every event."""
        seen, out = set(), []
        for z in gray:
            iid = z["incident_id"]
            if iid in seen:
                continue
            seen.add(iid)
            inc = self.conn.execute("SELECT id, state, summary FROM incident WHERE id=?", (iid,)).fetchone()
            evs = self.conn.execute("SELECT raw_text, entities_json FROM event WHERE incident_id=? "
                                    "ORDER BY occurred_at", (iid,)).fetchall()
            agg: dict = {}
            for e in evs:
                for k, v in json.loads(e["entities_json"] or "{}").items():
                    if isinstance(v, list):
                        agg.setdefault(k, set()).update(v)
                    else:
                        agg[k] = v
            out.append({"id": iid, "state": inc["state"], "summary": (inc["summary"] or "")[:160],
                        "entities": {k: sorted(v) if isinstance(v, set) else v for k, v in agg.items()},
                        "last": evs[-1]["raw_text"][:160] if evs else ""})
        return out

    def decide(self, ev: Event, ctx: dict):
        gray = ctx.get("gray_zone")
        if not gray:
            return Abstain("not_gray")
        if not getattr(self.client, "enabled", True):
            return Abstain("llm_disabled")
        if not self._under_cap(ev):
            return Abstain("daily_cap")
        cands = self._candidates(gray)
        prompt = "\n".join(
            ["NEW EVENT:", f"  text: {ev.raw_text[:200]}",
             f"  entities: {json.dumps(ev.entities, ensure_ascii=False)}", "", "CANDIDATE INCIDENTS:"]
            + [f"  [{c['id']}] state={c['state']} entities={json.dumps(c['entities'], ensure_ascii=False)}\n"
               f"       summary: {c['summary']}\n       last event: {c['last']}" for c in cands])
        try:
            v = self.client.complete_json(ARBITER_SYSTEM, prompt, ARBITER_SCHEMA)
        except Exception as exc:                    # noqa: BLE001 — fail-closed, but journaled
            self._journal(ev, None, None, False)
            raise exc
        relation, conf = v.get("relation"), float(v.get("confidence") or 0)
        try:
            iid = int(v.get("incident_id") or 0)
        except (TypeError, ValueError):
            iid = 0
        kept = (conf >= self.cfg["llm_confidence_min"] and relation in ("update", "duplicate")
                and iid in {c["id"] for c in cands})          # anti-hallucination
        self._journal(ev, relation, conf, kept)
        if not kept:
            return Abstain("arbiter_not_kept", {"relation": relation, "confidence": conf,
                                                "incident_id": iid})
        if v.get("new_state") == "resolved":
            ev.kind = "resolution"
        return Decision("attach", round(conf, 3), {"incident_id": iid, "via": "llm",
                                                   "relation": relation})


# ── engine ─────────────────────────────────────────────────────────────────
class IncidentEngine:
    """Owns the SQLite store and the cascade; ``process`` writes the outcome."""

    def __init__(self, conn: sqlite3.Connection, client: Optional[LLMClient] = None,
                 config: Optional[dict] = None):
        self.conn = conn
        self.cfg = {**DEFAULT_CONFIG, **(config or {})}
        self.cascade = Cascade(
            [ExactHashGate(conn, self.cfg), DeterministicGate(conn, self.cfg),
             LexicalGate(conn, self.cfg), LLMArbiterGate(conn, self.cfg, client or DisabledLLM())],
            labels=LABELS, fallback_label="new")

    def process(self, ev: Event) -> dict:
        res = self.cascade.run(ev)
        if res.label == "duplicate":                 # already stored: write nothing
            return {"decision": "duplicate", "gate": res.decided_by,
                    "incident_id": res.meta.get("incident_id"), "event_id": None, "trace": res.trace}
        if res.label == "attach":
            iid = res.meta["incident_id"]
        else:
            iid = self.conn.execute(
                "INSERT INTO incident (correlation_key, state, severity, opened_at, summary) "
                "VALUES (?, 'open', ?, ?, ?)", (ev.key, ev.severity, ev.occurred_at, ev.raw_text[:200])
            ).lastrowid
        eid = self.conn.execute(
            "INSERT INTO event (incident_id, kind, source, occurred_at, dedup_key, entities_json, raw_text,"
            " message_id, mail_refs, gate, decision, decision_meta) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (iid, ev.kind, ev.source, ev.occurred_at, ev.key,
             json.dumps(ev.entities, ensure_ascii=False) if ev.entities else None, ev.raw_text,
             ev.message_id, ev.mail_refs, None if res.abstained else res.decided_by, res.label,
             json.dumps({**res.meta, "trace": [s.__dict__ for s in res.trace]}, ensure_ascii=False))
        ).lastrowid
        if res.label == "attach":
            self._transition(iid, ev)
        self.conn.commit()
        return {"decision": res.label, "gate": res.decided_by, "incident_id": iid,
                "event_id": eid, "trace": res.trace}

    def _transition(self, iid: int, ev: Event) -> None:
        """State machine: a resolution closes; a new event on a closed incident reopens."""
        state = self.conn.execute("SELECT state FROM incident WHERE id=?", (iid,)).fetchone()["state"]
        if ev.kind == "resolution" and state != "resolved":
            self.conn.execute("UPDATE incident SET state='resolved', resolved_at=? WHERE id=?",
                              (ev.occurred_at, iid))
        elif state == "resolved":
            self.conn.execute("UPDATE incident SET state='reopened' WHERE id=?", (iid,))

    def funnel(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT gate, decision, SUM(n) AS n FROM v_gate_funnel GROUP BY gate, decision ORDER BY gate")]
