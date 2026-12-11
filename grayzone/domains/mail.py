"""mail.py — route an incoming mail to ONE category of a closed set.

Mirrors the production mail router ("mailroom"): a domain-agnostic spine that sorts
mail by category and publishes it to whichever downstream service declared that
category (parcels, recruiting, health...). The category set, including ``unknown``,
is the same closed list the production LLM is constrained to.

Stages (cheapest first):

    reuse      the same text (SHA-256 of normalised content) was already classified
    blocklist  sender domain on the global blocklist           -> "dropped"
    lexicon    known sender + subject template + structured field, scored
               0.40 * sender_known + 0.30 * template + 0.30 * field;
               decides only at >= 0.80, i.e. when all three signals agree
    llm        closed-enum JSON answer, ``unknown`` allowed
    fallback   ``unknown``

The production router today runs reuse -> blocklist -> LLM; the scored lexicon stage
comes from an earlier regex-then-LLM classifier that was evaluated in shadow. The
second classifier (``NaiveBayesShadow`` here, a fine-tuned 322M-parameter encoder in
production) runs in the shadow of the router — see ``shadow.py``.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Iterable, Optional

from ..core import Abstain, Cascade, Decision
from ..llm import LLMClassifierStage, LLMClient
from ..text import dedup_key, demunge, fold, sender_domain

CATEGORIES = [
    "order_tracking", "recruitment", "medical", "financial", "commercial_pub",
    "service_security", "newsletter_curated", "personal_admin",
    "self_care_appointment", "work", "personal_social", "family", "unknown",
]
DROPPED = "dropped"
LABELS = CATEGORIES + [DROPPED]


def mail_text(mail: dict) -> str:
    return f"{mail.get('subject', '')}\n{mail.get('snippet', '')}"


class ReuseStage:
    """Already classified (same normalised content) -> same label, no model call."""
    name = "reuse"

    def __init__(self):
        self.seen: dict[str, str] = {}

    def decide(self, mail, ctx):
        label = self.seen.get(dedup_key(mail_text(mail)))
        return Decision(label, 1.0) if label else None

    def remember(self, mail, label: str) -> None:
        if label not in (DROPPED, "unknown"):
            self.seen[dedup_key(mail_text(mail))] = label


class BlocklistStage:
    name = "blocklist"

    def __init__(self, domains: Iterable[str]):
        self.domains = {d.lower() for d in domains}

    def decide(self, mail, ctx):
        dom = sender_domain(mail.get("sender"), strip_subdomain=False)
        if any(dom == d or dom.endswith("." + d) for d in self.domains):
            return Decision(DROPPED, 1.0, {"domain": dom})
        return None


class LexiconStage:
    """Scored deterministic rules. ``lexicon`` = {
        "senders":   {domain: category_hint},
        "templates": {category: [regex, ...]},    # subject/body templates
        "fields":    {category: [regex, ...]},    # structured fields (tracking no., amount...)
    }
    The type is chosen template -> field -> sender hint; the score says how sure."""
    name = "lexicon"

    def __init__(self, lexicon: dict, threshold: float = 0.80):
        self.senders = {k.lower(): v for k, v in lexicon.get("senders", {}).items()}
        self.templates = {c: [re.compile(p, re.I) for p in ps]
                          for c, ps in lexicon.get("templates", {}).items()}
        self.fields = {c: [re.compile(p, re.I) for p in ps]
                       for c, ps in lexicon.get("fields", {}).items()}
        self.threshold = threshold

    @staticmethod
    def _first(rules: dict, text: str) -> Optional[str]:
        for cat, pats in rules.items():
            if any(p.search(text) for p in pats):
                return cat
        return None

    def decide(self, mail, ctx):
        text = mail_text(mail)
        hint = self.senders.get(sender_domain(mail.get("sender")))
        tpl, fld = self._first(self.templates, text), self._first(self.fields, text)
        label = tpl or fld or hint
        if label is None:
            return None
        score = (0.40 * (hint == label) + 0.30 * (tpl == label) + 0.30 * (fld == label))
        ctx["lexicon_guess"] = {"label": label, "score": round(score, 2)}
        if score >= self.threshold:
            return Decision(label, round(score, 2), {"sender_hint": hint, "template": tpl, "field": fld})
        return Abstain("below_threshold", {"label": label, "score": round(score, 2)})


LLM_SYSTEM = ("You are a mail router. Put the mail in exactly ONE category among: "
              + ", ".join(CATEGORIES) + ". Use \"unknown\" when none fits. "
              "Answer strictly in JSON: {\"label\": <category>, \"confidence\": <0..1>}.")


def render_mail(mail: dict, ctx: dict) -> str:
    """Same truncations as production: subject[:200], excerpt[:500], sender de-munged."""
    return (f"Sender: {demunge(mail.get('sender', ''))}\nSubject: {(mail.get('subject') or '')[:200]}\n"
            f"Excerpt: {(mail.get('snippet') or '')[:500]}")


def build_router(lexicon: dict, blocklist: Iterable[str], client: LLMClient,
                 llm_daily_cap: Optional[int] = None) -> tuple[Cascade, ReuseStage]:
    reuse = ReuseStage()
    stages = [reuse, BlocklistStage(blocklist), LexiconStage(lexicon),
              LLMClassifierStage(client, CATEGORIES, LLM_SYSTEM, render_mail,
                                 daily_cap=llm_daily_cap)]
    return Cascade(stages, labels=LABELS, fallback_label="unknown"), reuse


# ── shadow classifier ──────────────────────────────────────────────────────
_WORD = re.compile(r"[a-z0-9]{3,}")


class NaiveBayesShadow:
    """Tiny multinomial Naive Bayes over subject+excerpt+sender-domain tokens.

    It stands in for the production shadow model (a fine-tuned multilingual encoder
    with temperature calibration). What matters for the pattern is the interface: it
    returns a full probability distribution over the same closed label set, so its
    confidence can be thresholded and its calibration measured."""

    def __init__(self, labels: Iterable[str] = CATEGORIES, alpha: float = 1.0):
        self.labels, self.alpha = list(labels), alpha
        self.word_counts: dict[str, Counter] = defaultdict(Counter)
        self.doc_counts: Counter = Counter()

    @staticmethod
    def tokens(mail: dict) -> list[str]:
        return _WORD.findall(fold(mail_text(mail))) + ["dom:" + sender_domain(mail.get("sender"))]

    def fit(self, mails: Iterable[dict], labels: Iterable[str]) -> "NaiveBayesShadow":
        for m, y in zip(mails, labels):
            self.doc_counts[y] += 1
            self.word_counts[y].update(self.tokens(m))
        return self

    def __call__(self, mail: dict) -> tuple[str, float, dict]:
        vocab = set().union(*self.word_counts.values()) if self.word_counts else set()
        total_docs = sum(self.doc_counts.values()) or 1
        logp = {}
        for y in self.labels:
            n_y = sum(self.word_counts[y].values())
            lp = math.log((self.doc_counts[y] + self.alpha) / (total_docs + self.alpha * len(self.labels)))
            for t in self.tokens(mail):
                lp += math.log((self.word_counts[y][t] + self.alpha) / (n_y + self.alpha * (len(vocab) + 1)))
            logp[y] = lp
        top = max(logp.values())
        z = sum(math.exp(v - top) for v in logp.values())
        probs = {y: math.exp(v - top) / z for y, v in logp.items()}
        best = max(probs, key=probs.get)
        return best, round(probs[best], 4), {k: round(v, 4) for k, v in probs.items()}
