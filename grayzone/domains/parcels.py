"""parcels.py — two deterministic decisions from the parcel-tracking service.

1. ``classify_tracking``: is this string a real tracking number, and for which carrier?
   A strict ALLOW-list of formats. The service it comes from originally worked the
   other way round (create, then filter zombies afterwards, with a catch-all carrier
   that accepted anything): 54 of its 69 rows were zombies — order ids and
   notification ids mistaken for tracking numbers. Inverting to an allow-list removed
   that class of error. Here "reject" is the abstention: no format, no parcel.

   Acceptance comes from the FORMAT; attribution may come from the MAIL. The carrier
   named in the mail (extracted upstream, possibly by an LLM) picks a code among the
   formats that match, but it can never make a rejected string acceptable.

2. ``nature``: what was bought? Only a physical object that travels is a parcel.
   Deterministic merchant lists first, then the LLM's opinion if it is in the closed
   set, then a fail-OPEN default (``physical``): a fake parcel closes itself after a
   delay, whereas a real parcel never created disappears without trace.

Carrier codes and formats are generic public formats; merchant names are synthetic.
"""
from __future__ import annotations

import re
from typing import Optional

from ..core import Abstain, Decision
from ..text import fold

# Order of keys = PRIORITY. Country-anchored formats must precede the generic
# UPU S10 pattern (2 letters + 9 digits + 2 letters), which would otherwise swallow
# every foreign postal code.
CARRIER_PATTERNS: dict[str, list[re.Pattern]] = {
    "fr_post": [re.compile(r"^\d{13}$"), re.compile(r"^[0-9A-Z]{2}\d{11}$"),
                re.compile(r"^[A-Z]{2}\d{9}FR$")],
    "de_post": [re.compile(r"^[A-Z]{2}\d{9}DE$")],
    "express_fr": [re.compile(r"^[A-Z]{2}\d{9}FR$"), re.compile(r"^[A-Z]{2}\d{9}[A-Z]{2}$"),
                   re.compile(r"^\d{14}[A-Z]$"), re.compile(r"^\d{13}$")],
    "ups": [re.compile(r"^1Z[A-Z0-9]{16}$")],
    "dhl": [re.compile(r"^\d{10,11}$")],
    "fedex": [re.compile(r"^\d{12}$"), re.compile(r"^\d{15}$")],
    "dpd": [re.compile(r"^\d{14}$")],
    "marketplace_cn": [re.compile(r"^LV\d{9}[A-Z]{2}$"), re.compile(r"^CNG\d{11,14}$"),
                       re.compile(r"^CN[A-Z]{2}\d{10,16}[A-Z]{2}$"), re.compile(r"^YT\d{15,16}$")],
}
AMBIGUOUS_DEFAULT = "fr_post"

# Carrier label as written in a mail -> FAMILY of codes (the format decides inside the
# family). Longest keyword wins, so "dhl global mail" is not captured by "dhl".
HINT_FAMILIES: list[tuple[str, list[str]]] = [
    ("deutsche post", ["de_post"]), ("dhl global mail", ["de_post"]), ("dhl express", ["dhl"]),
    ("dhl", ["dhl", "de_post"]), ("la poste", ["fr_post"]), ("colissimo", ["fr_post"]),
    ("chronopost", ["express_fr"]), ("dpd", ["dpd"]), ("ups", ["ups"]), ("fedex", ["fedex"]),
    ("cainiao", ["marketplace_cn"]),
]

# Known garbage: supplier ids dressed up as tracking numbers (logged with a reason).
KNOWN_GARBAGE = [(re.compile(r"^\d{19,22}$"), "notification_id"),
                 (re.compile(r"^\d{16}$"), "order_id")]


def normalise_tracking(tn: str) -> str:
    """Trim, upper-case, drop whitespace; keep dashes."""
    return re.sub(r"\s", "", (tn or "").strip().upper())


def hint_family(hint: Optional[str]) -> list[str]:
    lbl = (hint or "").strip().lower()
    if not lbl:
        return []
    found = sorted(((kw, codes) for kw, codes in HINT_FAMILIES if kw in lbl),
                   key=lambda kc: len(kc[0]), reverse=True)
    if found:
        return found[0][1]
    return [lbl] if lbl in CARRIER_PATTERNS else []


def classify_tracking(tn: str, carrier_hint: Optional[str] = None) -> dict:
    """{accepted, tracking_number, carrier, reason, candidates?}."""
    norm = normalise_tracking(tn)
    if not norm:
        return {"accepted": False, "tracking_number": "", "carrier": None, "reason": "empty"}
    for pat, why in KNOWN_GARBAGE:
        if pat.match(norm):
            return {"accepted": False, "tracking_number": norm, "carrier": None,
                    "reason": f"garbage:{why}"}
    matches = [c for c, pats in CARRIER_PATTERNS.items() if any(p.match(norm) for p in pats)]
    if not matches:                       # even with a hint: unknown format -> reject
        return {"accepted": False, "tracking_number": norm, "carrier": None,
                "reason": "no_carrier_format"}
    family = hint_family(carrier_hint)
    if family:
        common = [c for c in family if c in matches]
        if common:
            return {"accepted": True, "tracking_number": norm, "carrier": common[0],
                    "reason": "hint_match", "candidates": matches}
        return {"accepted": True, "tracking_number": norm, "carrier": family[0],
                "reason": "hint_override_format", "candidates": matches}
    carrier = AMBIGUOUS_DEFAULT if AMBIGUOUS_DEFAULT in matches else matches[0]
    return {"accepted": True, "tracking_number": norm, "carrier": carrier,
            "reason": "format_match", "candidates": matches}


def carrier_candidates(tn: str, carrier_hint: Optional[str] = None) -> list[str]:
    """Codes to TRY, most likely first: (1) hint confirmed by format, (2) rest of the
    hint's family, (3) other matching formats. Empty if rejected. Used by a retry
    loop when the downstream tracking API refuses a wrong carrier."""
    cl = classify_tracking(tn, carrier_hint)
    if not cl["accepted"]:
        return []
    matches = cl.get("candidates") or [cl["carrier"]]
    family = hint_family(carrier_hint)
    order: list[str] = []
    for c in [c for c in family if c in matches] + family + matches:
        if c and c not in order:
            order.append(c)
    return order


class TrackingStage:
    """Cascade stage: carrier code from the allow-list, or abstain (= rejected)."""
    name = "tracking_allowlist"

    def decide(self, item: dict, ctx: dict):
        cl = classify_tracking(item.get("tracking", ""), item.get("carrier_hint"))
        if not cl["accepted"]:
            return Abstain(cl["reason"])
        return Decision(cl["carrier"], 1.0, {"reason": cl["reason"],
                                             "tracking": cl["tracking_number"]})


# ── nature of the purchase ─────────────────────────────────────────────────
NATURES = ("physical", "digital", "service", "ticket", "groceries", "pickup")

# Synthetic stand-ins for the production lists (which name real local shops).
GROCERY_MERCHANTS = {"freshmart", "corner grocer", "dailybasket"}
TICKET_MERCHANTS = {"railco", "coachline", "trainhub"}
# A mailbox provider is never the merchant (a forwarded in-store pickup once produced
# an order "from" a webmail provider).
MAILBOX_PROVIDERS = {"webmail", "mailbox", "freemail"}

_PLACEHOLDER = re.compile(
    r"^\W*(?:n/?a|null|none|unknown|-+|\?+)\W*$|not\s+(?:specified|available|mentioned)"
    r"|non\s+sp[ée]cifi|dans\s+l.extrait", re.I)


def is_placeholder(text) -> bool:
    """True when an extracted field is only LLM filler ("not specified in the excerpt")."""
    t = (text or "").strip()
    return not t or bool(_PLACEHOLDER.search(t))


class MerchantListStage:
    """Deterministic: these merchants never ship a trackable parcel."""
    name = "merchant_lists"

    def decide(self, item: dict, ctx: dict):
        m = fold(item.get("merchant", ""))
        if m in GROCERY_MERCHANTS:
            return Decision("groceries", 1.0)
        if m in TICKET_MERCHANTS:
            return Decision("ticket", 1.0)
        return None


class ExtractedNatureStage:
    """Accept the upstream extractor's (LLM) opinion only if it is in the closed set."""
    name = "extracted_nature"

    def decide(self, item: dict, ctx: dict):
        n = fold(str(item.get("nature_llm") or ""))
        return Decision(n, None, {"via": "extractor"}) if n in NATURES else Abstain("not_in_set")


def nature_cascade():
    """merchant lists > extractor opinion > fail-open ``physical``."""
    from ..core import Cascade
    return Cascade([MerchantListStage(), ExtractedNatureStage()], labels=NATURES,
                   fallback_label="physical")


# ── the LLM designates, the code verifies ──────────────────────────────────
def link_is_proven(tracking: str, order_number: str, mail_extracts: list[str]) -> bool:
    """Accept an LLM verdict "attach parcel X to order Y" only if the link ALREADY
    exists in our data: one single extracted mail mentions both the tracking number
    and the order number.

    Why so strict: the first production version only checked that the cited order
    existed and that the "proof" string was non-trivial. On its first real run the
    agent attached three parcels to orders they had nothing to do with; all three
    were accepted and had to be removed by hand. Since then the model may only
    POINT at a link; it can no longer create one."""
    trk, onum = normalise_tracking(tracking), (order_number or "").strip()
    if not trk or not onum:
        return False
    return any(trk in normalise_tracking(m) and onum in m for m in mail_extracts)
