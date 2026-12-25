"""Hand-crafted features for phishing email detection.

The text itself is handled by a TF-IDF vectoriser in :mod:`phishing_detector.model`.
This module extracts the structured signals that are well known to separate
phishing from legitimate email: link behaviour, urgency language, requests for
credentials or payments, and formatting anomalies.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from urllib.parse import urlparse

import pandas as pd

NUMERIC_FEATURES = [
    "url_count",
    "ip_url_count",
    "suspicious_tld_count",
    "shortener_count",
    "has_mismatched_link",
    "urgency_hits",
    "credential_hits",
    "payment_hits",
    "exclamation_count",
    "uppercase_ratio",
    "html_tag_count",
    "has_attachment",
    "subject_body_reply",
]

URGENCY_WORDS = [
    "urgent", "immediately", "verify", "suspend", "suspended", "locked",
    "within 24 hours", "act now", "final notice", "expire", "expired",
    "unusual activity", "confirm your", "limited time",
]

CREDENTIAL_WORDS = [
    "password", "otp", "one-time password", "login", "sign in", "credentials",
    "username", "verify your account", "ssn", "aadhaar", "pan card", "bank details",
]

PAYMENT_WORDS = [
    "payment", "refund", "invoice attached", "wire transfer", "gift card",
    "bitcoin", "crypto", "prize", "lottery", "you have won", "claim now",
]

SUSPICIOUS_TLDS = {".zip", ".xyz", ".top", ".click", ".link", ".buzz", ".country", ".review"}

SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "ow.ly", "rb.gy", "cutt.ly"}

URL_RE = re.compile(r"https?://[^\s<>\"')]+", re.IGNORECASE)
IP_RE = re.compile(r"^https?://(\d{1,3}\.){3}\d{1,3}", re.IGNORECASE)
HTML_RE = re.compile(r"<(a|img|div|span|p|br|table|script|iframe)\b", re.IGNORECASE)
ANCHOR_RE = re.compile(
    r"<a[^>]+href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>", re.IGNORECASE | re.DOTALL
)


@dataclass
class EmailFeatures:
    url_count: int
    ip_url_count: int
    suspicious_tld_count: int
    shortener_count: int
    has_mismatched_link: int
    urgency_hits: int
    credential_hits: int
    payment_hits: int
    exclamation_count: int
    uppercase_ratio: float
    html_tag_count: int
    has_attachment: int
    subject_body_reply: int

    def to_dict(self) -> dict:
        return asdict(self)


def _count_keywords(text: str, words: list[str]) -> int:
    return sum(text.count(word) for word in words)


def _host(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


def extract_features(subject: str, body: str, sender: str = "") -> EmailFeatures:
    """Extract structured phishing signals from one email."""
    text = f"{subject}\n{body}".lower()
    urls = URL_RE.findall(body) + URL_RE.findall(subject)

    mismatched = 0
    for href, anchor in ANCHOR_RE.findall(body):
        anchor_urls = URL_RE.findall(anchor)
        if not anchor_urls:
            continue
        if _host(anchor_urls[0]) != _host(href):
            mismatched = 1
            break

    raw = f"{subject}\n{body}"
    letters = [c for c in raw if c.isalpha()]
    upper_ratio = (sum(c.isupper() for c in letters) / len(letters)) if letters else 0.0

    reply_markers = sum(
        m in subject.lower() for m in ("re:", "fw:", "fwd:", "reply", "follow up")
    )

    return EmailFeatures(
        url_count=len(urls),
        ip_url_count=sum(bool(IP_RE.match(u)) for u in urls),
        suspicious_tld_count=sum(any(_host(u).endswith(t) for t in SUSPICIOUS_TLDS) for u in urls),
        shortener_count=sum(_host(u) in SHORTENERS for u in urls),
        has_mismatched_link=mismatched,
        urgency_hits=_count_keywords(text, URGENCY_WORDS),
        credential_hits=_count_keywords(text, CREDENTIAL_WORDS),
        payment_hits=_count_keywords(text, PAYMENT_WORDS),
        exclamation_count=body.count("!") + subject.count("!"),
        uppercase_ratio=round(upper_ratio, 4),
        html_tag_count=len(HTML_RE.findall(body)),
        has_attachment=int(bool(re.search(r"attach", text))),
        subject_body_reply=reply_markers,
    )


def features_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame of numeric features for a frame with subject/body columns."""
    rows = [
        extract_features(r.get("subject", ""), r.get("body", ""), r.get("sender", "")).to_dict()
        for r in df.to_dict("records")
    ]
    return pd.DataFrame(rows, columns=NUMERIC_FEATURES)


def combined_text(df: pd.DataFrame) -> pd.Series:
    """Subject and body concatenated into one field for TF-IDF."""
    return (df["subject"].fillna("") + " \n " + df["body"].fillna("")).str.lower()
