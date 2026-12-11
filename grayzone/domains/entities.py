"""entities.py — regex entity extraction ("entity matching" stage).

Ported from the incident-correlation service. Each event gets its STRONG entities:
amount, card last-4, UUID, sender domain. Correlation requires at least TWO strong
entity types in common — one is never enough (two 49 EUR payments a month apart are
two incidents).
"""
from __future__ import annotations

import re
import unicodedata

# amount: a number with thousands separators (space / nbsp / dot / comma) next to
# EUR or the euro sign, on either side: "49,00 €", "€50 000", "1 250,50 EUR".
_NUMBER = r"\d(?:[\s.,]?\d)*"
_AMOUNT = re.compile(rf"(?:(?:€|eur)\s?({_NUMBER}))|(?:({_NUMBER})\s?(?:€|eur))", re.I)
_DECIMAL_END = re.compile(r"[.,](\d{1,2})$")      # decimal part = last separator + 1-2 digits
_LAST4 = re.compile(r"(?:•{2,}|\*{2,4}|[x]{2,4})\s?(\d{4})", re.I)
_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b", re.I)

_RESOLUTION = ("reçu", "receipt", "payé", "paid", "réglé", "confirmation de votre commande",
               "order confirmation", "régularis", "restauré", "restored", "réactiv", "reactivated",
               "resolved", "expédi", "shipped", "livré", "delivered")
# NB: "alert" is deliberately absent: too generic ("Job Alert", "Price Alert",
# marketing) — it let non-incident mail look like incidents. A real alert carries a
# specific word (failed, suspended, declined...).
_ALERT = ("échec", "échoué", "unsuccessful", "failed", "declined", "refus", "suspendu",
          "suspended", "suspension", "impayé", "overdue", "en retard", "anormal", "unusual",
          "expir")

STRONG_LIST_KEYS = ("amount", "last4", "uuid")
IDENTIFYING_KEYS = ("last4", "uuid")


def _norm_amount(raw: str) -> str | None:
    """"50 000" -> "50000.00", "49,00" -> "49.00", "1 250,50" -> "1250.50".
    A zero amount discriminates nothing and is dropped."""
    s = re.sub(r"\s", "", raw or "")
    m = _DECIMAL_END.search(s)
    if m:
        s = f"{re.sub(r'[.,]', '', s[:m.start()])}.{m.group(1)}"
    else:
        s = re.sub(r"[.,]", "", s)
    try:
        val = float(s)
    except (ValueError, TypeError):
        return None
    return f"{val:.2f}" if val != 0 else None


def domain_of(sender_email: str | None) -> str | None:
    if sender_email and "@" in sender_email:
        return sender_email.rsplit("@", 1)[-1].strip().lower() or None
    return None


def extract(text: str, sender_email: str | None = None) -> dict:
    """{amount: [...], last4: [...], uuid: [...], domain: str} (keys only when present)."""
    t = unicodedata.normalize("NFC", text or "")
    amounts = {m for pair in _AMOUNT.findall(t) for v in pair if v and (m := _norm_amount(v))}
    ent: dict = {}
    if amounts:
        ent["amount"] = sorted(amounts)
    last4 = sorted(set(_LAST4.findall(t)))
    if last4:
        ent["last4"] = last4
    uuids = sorted({u.lower() for u in _UUID.findall(t)})
    if uuids:
        ent["uuid"] = uuids
    dom = domain_of(sender_email)
    if dom:
        ent["domain"] = dom
    return ent


def domain_ignored(dom: str | None, denylist=()) -> bool:
    """True if ``dom`` is (a sub-domain of) a non-discriminating domain: personal
    mailbox providers (forwarded mail) or bulk senders (one robot, many distinct mails)."""
    if not dom:
        return False
    d = dom.lower()
    return any(d == n or d.endswith("." + n) for n in denylist)


def common_strong(a: dict, b: dict, denylist=()) -> int:
    """Number of strong entity TYPES shared by ``a`` and ``b``."""
    n = sum(1 for k in STRONG_LIST_KEYS if set(a.get(k) or []) & set(b.get(k) or []))
    da = a.get("domain")
    if da and da == b.get("domain") and not domain_ignored(da, denylist):
        n += 1
    return n


def in_conflict(a: dict, b: dict) -> bool:
    """True if an identifying entity (last4 / uuid) is present on BOTH sides but
    disjoint: different cards or ids, whatever the lexical similarity. Stops a shared
    template (receipts, notifications) from merging two distinct transactions."""
    for k in IDENTIFYING_KEYS:
        sa, sb = set(a.get(k) or []), set(b.get(k) or [])
        if sa and sb and not (sa & sb):
            return True
    return False


def guess_kind(text: str) -> str:
    """alert | resolution | info. Resolution wins ("receipt ... after failed payment"
    is a resolution that mentions the failure)."""
    t = (text or "").lower()
    if any(m in t for m in _RESOLUTION):
        return "resolution"
    if any(m in t for m in _ALERT):
        return "alert"
    return "info"
