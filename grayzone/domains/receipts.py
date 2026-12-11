"""receipts.py — resolve a till-receipt line ("CHOC NOIR 70% 100G") to a catalogue item.

Adapted from the grocery-catalogue service. Five gates:

    1  exact alias            normalised label (+ shop) already seen      -> item
    2  barcode                ``ean:<code>`` alias                         -> item
    3  fuzzy catalogue        token_set_ratio >= 0.90 AND a 0.05 margin    -> item
                              over the runner-up; otherwise keep candidates
    4  grounded LLM           may only pick one of the candidates shown,   -> item, or new
                              or propose a NEW item; >= 0.80 to decide
    5  human queue            everything else, with the LLM's proposal attached

Two production lessons are encoded here:

* **Re-ground before the LLM.** The first night ran gates 1-3 once against an
  empty catalogue, then let gate 4 create items line after line without looking at
  what it had just created: 23 groups of duplicates. Gates 1 and 3 are now replayed
  against the LIVE catalogue right before each LLM call.
* **Grounding is enforced by code.** An ``item_id`` that was not among the candidates
  is treated as an invention and goes to the human queue, whatever its confidence.

The "closed enum" here is dynamic: the candidate ids shown to the model, plus "new"
and "ignore".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from ..core import Abstain, Cascade, Decision
from ..llm import DisabledLLM, LLMClient
from ..text import fold, token_set_ratio

FUZZY_DECIDE = 0.90
FUZZY_CANDIDATE = 0.55
FUZZY_MARGIN = 0.05
LLM_DECIDE = 0.80
PENDING = "pending_human"

_PACK = re.compile(r"\b\d+(?:[.,]\d+)?\s?(?:g|kg|ml|cl|l|x\d+)\b", re.I)
_NOISE = re.compile(r"[^\w\s]")


def norm_label(raw: str) -> str:
    """Alias key: folded, punctuation removed, whitespace collapsed."""
    return re.sub(r"\s+", " ", _NOISE.sub(" ", fold(raw))).strip()


def search_key(raw: str) -> str:
    """Fuzzy key: alias key minus pack sizes (``100G``, ``6X``...)."""
    return re.sub(r"\s+", " ", _PACK.sub(" ", norm_label(raw))).strip()


@dataclass
class Catalogue:
    items: dict[int, str] = field(default_factory=dict)          # id -> label
    aliases: dict[str, int] = field(default_factory=dict)        # alias key -> id
    keys: dict[int, set] = field(default_factory=dict)           # id -> fuzzy keys

    def add_item(self, label: str) -> int:
        iid = max(self.items, default=0) + 1
        self.items[iid] = label
        self.keys[iid] = {search_key(label)}
        return iid

    def add_alias(self, key: str, iid: int, fuzzy_key: Optional[str] = None) -> None:
        self.aliases[key] = iid
        if fuzzy_key:
            self.keys.setdefault(iid, set()).add(fuzzy_key)

    def fuzzy(self, key: str, limit: int = 5) -> list[dict]:
        out = []
        for iid, keys in self.keys.items():
            best = max((token_set_ratio(key, k) / 100 for k in keys if k), default=0.0)
            if best >= FUZZY_CANDIDATE:
                out.append({"id": iid, "label": self.items[iid], "score": round(best, 3)})
        return sorted(out, key=lambda c: -c["score"])[:limit]


def _alias_key(line: dict) -> str:
    return f"{fold(line.get('shop', ''))}|{norm_label(line['label'])}"


class AliasGate:
    name = "g1_alias"

    def __init__(self, cat: Catalogue):
        self.cat = cat

    def decide(self, line, ctx):
        iid = self.cat.aliases.get(_alias_key(line))
        return Decision(str(iid), 1.0) if iid else None


class BarcodeGate:
    name = "g2_barcode"

    def __init__(self, cat: Catalogue):
        self.cat = cat

    def decide(self, line, ctx):
        iid = line.get("ean") and self.cat.aliases.get(f"ean:{line['ean']}")
        return Decision(str(iid), 1.0) if iid else None


class FuzzyGate:
    name = "g3_fuzzy"

    def __init__(self, cat: Catalogue):
        self.cat = cat

    def decide(self, line, ctx):
        cands = self.cat.fuzzy(search_key(line["label"]))
        ctx["candidates"] = cands
        if cands and cands[0]["score"] >= FUZZY_DECIDE and (
                len(cands) == 1 or cands[0]["score"] - cands[1]["score"] >= FUZZY_MARGIN):
            return Decision(str(cands[0]["id"]), cands[0]["score"])
        return Abstain("no_clear_match", {"n_candidates": len(cands)})


LLM_SYSTEM = (
    "You map a till-receipt line to a GENERIC grocery product. You get the line and "
    "candidate catalogue items. Answer in JSON: {\"kind\": \"item\"|\"new\"|\"ignore\", "
    "\"item_id\": <id of a candidate or 0>, \"label\": <generic product name if new>, "
    "\"confidence\": 0..1}. Only use an item_id from the candidate list. If the line "
    "is not a product (deposit, discount, bag), answer \"ignore\".")
LLM_SCHEMA = {
    "type": "object",
    "properties": {"kind": {"type": "string", "enum": ["item", "new", "ignore"]},
                   "item_id": {"type": "integer"}, "label": {"type": "string"},
                   "confidence": {"type": "number"}},
    "required": ["kind", "item_id", "label", "confidence"],
    "additionalProperties": False,
}


class GroundedLLMGate:
    name = "g4_llm"

    def __init__(self, cat: Catalogue, client: LLMClient):
        self.cat, self.client = cat, client

    def decide(self, line, ctx):
        if not getattr(self.client, "enabled", True):
            return Abstain("llm_disabled")
        cands = ctx.get("candidates") or []
        prompt = (f"LINE: {line['label']} (shop: {line.get('shop', '')})\nCANDIDATES:\n"
                  + ("\n".join(f"  [{c['id']}] {c['label']} (score {c['score']})" for c in cands)
                     or "  (none)"))
        ans = self.client.complete_json(LLM_SYSTEM, prompt, LLM_SCHEMA)
        kind, conf = ans.get("kind"), float(ans.get("confidence") or 0)
        if kind == "ignore":
            return Decision("ignore", round(conf, 3), {"via": "llm"})
        if kind == "item":
            iid = int(ans.get("item_id") or 0)
            if iid not in {c["id"] for c in cands}:
                ctx["proposal"] = ans
                return Abstain("not_grounded", {"item_id": iid})     # invention -> human
            proposal = str(iid)
        elif kind == "new" and (ans.get("label") or "").strip():
            proposal = "new"
        else:
            return Abstain("unreadable")
        ctx["proposal"] = ans
        if conf < LLM_DECIDE:
            return Abstain("below_threshold", {"proposal": ans})
        return Decision(proposal, round(conf, 3), {"via": "llm", "new_label": ans.get("label")})


class ReceiptResolver:
    """Wires the gates; applies decisions to the catalogue (aliases, new items).

    The label set is dynamic (item ids), so the cascade gets a predicate instead of a
    fixed set; the per-call grounding check (id among the candidates shown) lives in
    gate 4."""

    def __init__(self, catalogue: Catalogue, client: Optional[LLMClient] = None):
        self.cat = catalogue
        self.llm_gate = GroundedLLMGate(catalogue, client or DisabledLLM())
        self.cascade = Cascade([AliasGate(catalogue), BarcodeGate(catalogue), FuzzyGate(catalogue),
                                self.llm_gate], labels=self._label_ok, fallback_label=PENDING)
        self.human_queue: list[dict] = []

    def _label_ok(self, label: str) -> bool:
        return label in (PENDING, "new", "ignore") or (label.isdigit() and int(label) in self.cat.items)

    def resolve(self, line: dict) -> dict:
        ctx: dict = {}
        res = self.cascade.run(line, ctx)
        out = {"line": line["label"], "decided_by": res.decided_by, "status": "resolved"}
        if res.label == PENDING:
            self.human_queue.append({"line": line, "proposal": ctx.get("proposal"),
                                     "candidates": ctx.get("candidates")})
            out.update(status=PENDING)
        elif res.label == "ignore":
            out.update(status="ignored")
        else:
            iid = self.cat.add_item(res.meta["new_label"].strip()) if res.label == "new" else int(res.label)
            self.cat.add_alias(_alias_key(line), iid, search_key(line["label"]))
            out.update(item_id=iid, item=self.cat.items[iid])
        return out
