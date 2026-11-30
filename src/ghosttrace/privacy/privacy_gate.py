"""Privacy gate evaluation for GhostTrace.

Evaluates captured metadata and extracted text before any persistence occurs,
dropping frames that involve private browsing, password managers, sensitive
financial domains, high-risk VLM classifications, or detected secrets/PII.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache
from urllib.parse import urlparse

from ghosttrace.config import PrivacyConfig, load_config
from ghosttrace.schemas import PrivacyDecision


@lru_cache(maxsize=1)
def _default_privacy_config() -> PrivacyConfig:
    return load_config().privacy


def shannon_entropy(text: str) -> float:
    """Compute the Shannon entropy (in bits per character) of ``text``."""
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _extract_hostname(source_uri: str | None) -> str:
    """Extract a normalized lowercase hostname from a URI or bare domain string."""
    if not source_uri:
        return ""
    candidate = source_uri.strip()
    if not candidate:
        return ""
    parsed = urlparse(candidate if "://" in candidate else f"https://{candidate}")
    host = (parsed.hostname or "").lower().rstrip(".")
    return host


def _domain_matches(host: str, blocked_domain: str) -> bool:
    """Return True if ``host`` equals or is a subdomain of ``blocked_domain``."""
    domain = blocked_domain.lower().strip().lstrip(".")
    if not host or not domain:
        return False
    return host == domain or host.endswith(f".{domain}")


_SECRET_PREFIXES = (
    "sk-",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "akia",
    "asia",
    "xoxb-",
    "xoxp-",
    "aiza",
    "eyj",
    "-----begin",
)

_SECRET_CONTEXT_RE = re.compile(
    r"(?:^|[\s;,&?\"'])(?:api[_-]?key|apikey|token|secret|password|passwd|pwd|auth(?:orization)?|bearer|private[_-]?key|access[_-]?key|client[_-]?secret|credentials|[a-z0-9_]*_token|[a-z0-9_]*_secret|[a-z0-9_]*_key)\s*(?:=|:|\s)\s*$",
    re.IGNORECASE,
)


def _has_secret_context(text: str, start_idx: int, token: str) -> bool:
    """Return True if ``token`` has a known secret prefix or secret assignment/header context."""
    lower_tok = token.lower()
    if lower_tok.startswith(_SECRET_PREFIXES):
        return True
    prefix_window = text[max(0, start_idx - 48) : start_idx]
    return bool(_SECRET_CONTEXT_RE.search(prefix_window))


def _is_high_entropy_secret(
    token: str,
    threshold: float,
    min_length: int,
) -> bool:
    """Heuristically identify unlabelled high-entropy secret tokens."""
    if len(token) < min_length:
        return False
    if token.startswith(("http://", "https://", "file://")):
        return False

    has_lower = any(c.islower() for c in token)
    has_upper = any(c.isupper() for c in token)
    has_digit = any(c.isdigit() for c in token)
    class_count = sum((has_lower, has_upper, has_digit))
    if class_count < 2:
        return False

    return shannon_entropy(token) >= threshold


def evaluate_privacy(
    app_name: str | None,
    window_title: str | None,
    source_uri: str | None,
    extracted_text: str | None,
    vlm_privacy_risk: str = "none",
    *,
    config: PrivacyConfig | None = None,
) -> PrivacyDecision:
    """Evaluate whether a captured frame is safe to persist.

    Returns a ``PrivacyDecision`` with ``allowed=False`` and a descriptive
    ``reason`` if any privacy rule triggers.
    """
    cfg = config if config is not None else _default_privacy_config()

    risk = (vlm_privacy_risk or "none").strip().lower()
    if risk == "high":
        return PrivacyDecision(
            allowed=False,
            reason="Dropped frame: VLM flagged privacy risk as high.",
            matched_rule="vlm_privacy_risk:high",
        )

    app_lower = (app_name or "").lower()
    title_lower = (window_title or "").lower()
    for keyword in cfg.blocked_window_keywords:
        kw = keyword.lower().strip()
        if not kw:
            continue
        if kw in app_lower:
            return PrivacyDecision(
                allowed=False,
                reason=f"Dropped frame: blocked app keyword '{keyword}' matched.",
                matched_rule=f"blocked_window_keyword:{keyword}",
            )
        if kw in title_lower:
            return PrivacyDecision(
                allowed=False,
                reason=f"Dropped frame: blocked window title keyword '{keyword}' matched.",
                matched_rule=f"blocked_window_keyword:{keyword}",
            )

    host = _extract_hostname(source_uri)
    if host:
        for domain in cfg.blocked_domains:
            if _domain_matches(host, domain):
                return PrivacyDecision(
                    allowed=False,
                    reason=f"Dropped frame: source domain '{host}' matches blocked domain '{domain}'.",
                    matched_rule=f"blocked_domain:{domain}",
                )

    text = extracted_text or ""
    if text:
        for pattern in cfg.secret_patterns:
            if re.search(pattern, text):
                return PrivacyDecision(
                    allowed=False,
                    reason="Dropped frame: extracted text matched a secret or PII pattern.",
                    matched_rule=f"secret_pattern:{pattern}",
                )

        for match in re.finditer(r"[A-Za-z0-9+/=_-]+", text):
            raw_token = match.group(0)
            if "=" in raw_token and not raw_token.endswith("="):
                key_part, candidate = raw_token.split("=", 1)
                context_prefix = f"{text[max(0, match.start() - 32) : match.start()]}{key_part}="
                has_ctx = candidate.lower().startswith(_SECRET_PREFIXES) or bool(
                    _SECRET_CONTEXT_RE.search(context_prefix)
                )
                token = candidate
            else:
                token = raw_token
                has_ctx = _has_secret_context(text, match.start(), token)

            if has_ctx and _is_high_entropy_secret(
                token,
                threshold=cfg.entropy_threshold,
                min_length=cfg.min_entropy_token_length,
            ):
                return PrivacyDecision(
                    allowed=False,
                    reason="Dropped frame: extracted text contains a high-entropy secret token.",
                    matched_rule="high_entropy_secret",
                )

    return PrivacyDecision(
        allowed=True,
        reason="Allowed: no privacy rules triggered.",
        matched_rule=None,
    )
