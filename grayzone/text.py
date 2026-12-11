"""text.py — pure, deterministic helpers shared by every cascade.

* ``normalise`` / ``dedup_key``: the identity used by "stage 0" (exact duplicate).
  Ported from the incident-correlation service: NFC, tracking URLs removed, lower
  case, whitespace collapsed, then SHA-256. Two receipts that differ only by a
  unique tracking link hash to the same key.
* ``token_set_ratio``: RapidFuzz when installed, otherwise a pure-Python
  re-implementation of the same definition (so the test-suite runs with the
  standard library only and gives the same scores).
* ``demunge`` / ``sender_domain``: decode "hide-my-email" relay addresses before any
  rule or model looks at the sender. A classifier that keys on the sender domain is
  blind if every relayed mail appears to come from the relay host.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

_URL = re.compile(r"https?://\S+")
_SPACES = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Unicode NFC -> URLs removed -> lower case -> whitespace collapsed."""
    t = unicodedata.normalize("NFC", text or "")
    t = _URL.sub("", t)
    t = t.lower()
    return _SPACES.sub(" ", t).strip()


def dedup_key(text: str) -> str:
    """SHA-256 of the normalised text: strict identity for the exact-duplicate stage."""
    return hashlib.sha256(normalise(text).encode("utf-8")).hexdigest()


def fold(text: str) -> str:
    """Lower case + accents stripped (for keyword and list matching)."""
    t = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(c for c in t if not unicodedata.combining(c)).strip()


# ── fuzzy matching ─────────────────────────────────────────────────────────
try:  # pragma: no cover - exercised only when rapidfuzz is installed
    from rapidfuzz.fuzz import token_set_ratio as _rf_token_set_ratio

    def token_set_ratio(a: str, b: str) -> float:
        """0..100, RapidFuzz implementation."""
        return float(_rf_token_set_ratio(a, b))

    FUZZ_BACKEND = "rapidfuzz"
except ImportError:  # pragma: no cover - exercised only without rapidfuzz
    def _lcs(a: str, b: str) -> int:
        """Length of the longest common subsequence (exact, O(len(a)*len(b)))."""
        if len(a) < len(b):
            a, b = b, a
        prev = [0] * (len(b) + 1)
        for ca in a:
            cur = [0]
            for k, cb in enumerate(b):
                cur.append(prev[k] + 1 if ca == cb else max(prev[k + 1], cur[k]))
            prev = cur
        return prev[-1]

    def token_set_ratio(a: str, b: str) -> float:
        """0..100, same definition as RapidFuzz's ``fuzz.token_set_ratio`` with its
        default (no) processor: whitespace tokens, case-sensitive, Indel similarity."""
        ta, tb = set((a or "").split()), set((b or "").split())
        if not ta or not tb:
            return 0.0
        sect = " ".join(sorted(ta & tb))
        ab = " ".join(sorted(ta - tb))
        ba = " ".join(sorted(tb - ta))
        if sect and (not ab or not ba):
            return 100.0                      # one side is a subset of the other
        n = len(sect)
        len_ab = n + (1 if n else 0) + len(ab)
        len_ba = n + (1 if n else 0) + len(ba)
        common = (n + (1 if n else 0)) + _lcs(ab, ba)
        best = 200.0 * common / (len_ab + len_ba)
        if n:
            best = max(best, 200.0 * n / (n + len_ab), 200.0 * n / (n + len_ba))
        return best

    FUZZ_BACKEND = "pure-python"

# ── relay de-munging ───────────────────────────────────────────────────────
# A "hide my email" relay rewrites the From address as
#     <local>_at_<domain_with_underscores>_<hash1>_<hash2>@<relay host>
# e.g. ``billing_at_shop_example_com_k3j9x_a1b2c3@relay.example.net``.
# ``demunge`` returns the original address when it can be decoded, otherwise the
# input unchanged: never raises, never invents, never loses information.
RELAY_HOSTS = frozenset({"relay.example.net"})

# TLDs used to ANCHOR the end of the encoded domain (the first one from the left wins,
# because the domain always precedes the relay hash). Generic TLDs that are also
# common sub-domain labels (email, cloud, shop, app...) are deliberately excluded.
_TLDS = frozenset({
    "com", "fr", "net", "org", "io", "eu", "co", "de", "uk", "es", "it", "be", "ch",
    "nl", "us", "ca", "info", "biz", "me", "tv", "ai", "xyz", "pro", "fi", "se", "no",
    "dk", "pl", "pt", "at", "ie", "au", "jp", "cn", "in", "br", "test",
})
_LOCAL_OK = re.compile(r"^[a-z0-9.+_-]+$", re.I)


def demunge(addr: str | None, relay_hosts=RELAY_HOSTS) -> str:
    """Real address behind a relay, or ``addr`` unchanged if it cannot be decoded."""
    if not addr or "@" not in addr:
        return addr or ""
    local, _, host = addr.rpartition("@")
    if host.lower() not in relay_hosts or "_at_" not in local:
        return addr
    user, _, rest = local.partition("_at_")
    if not user or not rest:
        return addr
    tokens = rest.split("_")
    for i in range(1, len(tokens)):           # need at least one label before the TLD
        if tokens[i].lower() in _TLDS:
            dom = ".".join(tokens[: i + 1]).lower()
            if _LOCAL_OK.match(user) and 3 <= len(dom) <= 253:
                return f"{user.lower()}@{dom}"
            return addr
    return addr                               # no known TLD: do not guess


def sender_domain(addr: str | None, strip_subdomain: bool = True) -> str:
    """Registrable-ish domain of the (de-munged) sender, '' if absent."""
    real = demunge(addr)
    if "@" not in real:
        return ""
    dom = real.rpartition("@")[2].lower()
    if strip_subdomain:
        parts = dom.split(".")
        if len(parts) >= 2:
            dom = ".".join(parts[-2:])
    return dom
