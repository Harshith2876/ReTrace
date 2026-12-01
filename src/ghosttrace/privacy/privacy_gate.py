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
from typing import Sequence
from urllib.parse import parse_qsl, urlparse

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
    return (parsed.hostname or "").lower().rstrip(".")


def _domain_matches(host: str, blocked_domain: str) -> bool:
    """Return True if ``host`` equals or is a subdomain of ``blocked_domain``."""
    domain = blocked_domain.lower().strip().lstrip(".")
    if not host or not domain:
        return False
    return host == domain or host.endswith(f".{domain}")


_URL_RE = re.compile(r"(?:https?://|file:///)[^\s<>\"'\]\)]+", re.IGNORECASE)

_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "token",
        "access_token",
        "api_key",
        "apikey",
        "secret",
        "password",
        "passwd",
        "jwt",
        "session_id",
    }
)


def _strip_safe_urls(
    text: str,
    blocked_domains: Sequence[str] = (),
) -> tuple[str, str | None]:
    """Strip safe URL schemes, domains, path slugs, and benign query params from ``text``.

    Returns ``(sanitized_text, matched_blocked_domain)``. Any query/fragment
    parameters whose key is in ``_SENSITIVE_QUERY_KEYS`` are preserved as
    ``key=value`` tokens so downstream secret detectors still catch leaked
    credentials in URLs.
    """
    if not text:
        return "", None

    matched_domain: str | None = None

    def _replace(match: re.Match[str]) -> str:
        nonlocal matched_domain
        raw_url = match.group(0).rstrip(".,;:!?")
        parsed = urlparse(raw_url)
        scheme = parsed.scheme.lower()

        if scheme in {"http", "https"}:
            host = (parsed.hostname or "").lower().rstrip(".")
            if host and matched_domain is None:
                for domain in blocked_domains:
                    if _domain_matches(host, domain):
                        matched_domain = domain
                        break

        kept_params: list[str] = []
        for raw_qs in (parsed.query, parsed.fragment):
            if not raw_qs:
                continue
            for key, val in parse_qsl(raw_qs, keep_blank_values=True):
                if key.lower() in _SENSITIVE_QUERY_KEYS and val.strip():
                    kept_params.append(f"{key}={val}")

        if kept_params:
            return " " + " ".join(kept_params) + " "
        return " "

    sanitized = _URL_RE.sub(_replace, text)
    return sanitized, matched_domain


_ALWAYS_BLOCKED_WINDOW_KEYWORDS = (
    "incognito",
    "inprivate",
    "private browsing",
    "1password",
    "bitwarden",
    "keepass",
    "lastpass",
    "dashlane",
    "windows security",
)

_SENSITIVE_SCREEN_RE = re.compile(
    r"\b(?:netbanking|upi\s+pin|enter\s+otp|cvv|seed\s+phrase|recovery\s+phrase)\b",
    re.IGNORECASE,
)

_STRICT_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "api_key_prefix",
        re.compile(r"(?i)\b(?:sk-(?:proj-|ant-api\d+-)?|sk_live_|sk_test_)[A-Za-z0-9_-]{20,}\b"),
    ),
    (
        "github_token",
        re.compile(r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    ),
    ("gitlab_token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    (
        "aws_secret_key",
        re.compile(
            r"(?i)(?:aws_secret_access_key|secret_access_key)\s*[:=]\s*['\"]?[A-Za-z0-9/+=]{40}['\"]?"
        ),
    ),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,}\b")),
    ("pem_private_key", re.compile(r"-----BEGIN (?:[A-Z ]*)?PRIVATE KEY-----")),
    ("ssn", re.compile(r"\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
)

_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")

_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(?:api[_-]?key|apikey|secret[_-]?key|access[_-]?token|auth[_-]?token|"
    r"client[_-]?secret|password|passwd|private[_-]?key|"
    r"[a-z0-9_]*_token|[a-z0-9_]*_secret|[a-z0-9_]*_key)"
    r"\s*(?:=|:)\s*[\"']?([^\s\"'`,;]+)[\"']?"
)

_PLACEHOLDER_VALUES = frozenset(
    {
        "",
        "none",
        "null",
        "undefined",
        "true",
        "false",
        "your_api_key",
        "your-api-key",
        "your_token",
        "your-token",
        "your_secret",
        "changeme",
        "replace_me",
        "placeholder",
        "example",
        "dummy",
        "test_key",
        "secret_here",
        "token_here",
    }
)


@lru_cache(maxsize=32)
def _compile_patterns(patterns: tuple[str, ...]) -> tuple[tuple[str, re.Pattern[str]], ...]:
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for pat in patterns:
        try:
            compiled.append((pat, re.compile(pat)))
        except re.error:
            continue
    return tuple(compiled)


def _passes_luhn(digits: str) -> bool:
    """Return True if a 13-19 digit string passes the Luhn checksum."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    if len(set(digits)) <= 1:
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _contains_luhn_card(text: str) -> bool:
    """Return True if ``text`` contains a Luhn-valid 13-19 digit payment card number."""
    for match in _CARD_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"[ -]", "", match.group(0))
        if _passes_luhn(digits):
            return True
    return False


def _is_placeholder(value: str) -> bool:
    """Return True if ``value`` is a common placeholder or masked secret."""
    stripped = value.strip()
    lower = stripped.lower()
    if lower in _PLACEHOLDER_VALUES:
        return True
    if (
        (stripped.startswith("<") and stripped.endswith(">"))
        or (stripped.startswith("${") and stripped.endswith("}"))
        or (stripped.startswith("{{") and stripped.endswith("}}"))
    ):
        return True
    if "***" in stripped or "..." in stripped or len(set(stripped)) <= 2:
        return True
    if lower.startswith(("your_", "your-")):
        return True
    return False


def _is_high_entropy_secret(
    token: str,
    threshold: float,
    min_length: int,
) -> bool:
    """Heuristically identify high-entropy secret values."""
    if len(token) < min_length:
        return False
    if token.startswith(("http://", "https://", "file://")):
        return False
    if _is_placeholder(token):
        return False

    has_lower = any(c.islower() for c in token)
    has_upper = any(c.isupper() for c in token)
    has_digit = any(c.isdigit() for c in token)
    if sum((has_lower, has_upper, has_digit)) < 2:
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

    # Check configured + always-blocked window/app/title keywords
    seen_kw: set[str] = set()
    for keyword in (
        *cfg.blocked_window_keywords,
        *cfg.blocked_title_keywords,
        *_ALWAYS_BLOCKED_WINDOW_KEYWORDS,
    ):
        kw = keyword.lower().strip()
        if not kw or kw in seen_kw:
            continue
        seen_kw.add(kw)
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

    raw_title = window_title or ""
    raw_text = extracted_text or ""
    raw_uri = source_uri or ""

    if cfg.ignore_url_slugs:
        sanitized_title, title_blocked_domain = _strip_safe_urls(raw_title, cfg.blocked_domains)
        sanitized_text, text_blocked_domain = _strip_safe_urls(raw_text, cfg.blocked_domains)
        sanitized_uri, uri_blocked_domain = _strip_safe_urls(raw_uri, cfg.blocked_domains)
        matched_embedded_domain = title_blocked_domain or text_blocked_domain or uri_blocked_domain
        if matched_embedded_domain:
            return PrivacyDecision(
                allowed=False,
                reason=f"Dropped frame: URL matches blocked domain '{matched_embedded_domain}'.",
                matched_rule=f"blocked_domain:{matched_embedded_domain}",
            )
    else:
        sanitized_title = raw_title
        sanitized_text = raw_text
        sanitized_uri = raw_uri

    scan_surface = "\n".join(part for part in (sanitized_title, sanitized_uri, sanitized_text) if part).strip()
    if not scan_surface:
        return PrivacyDecision(
            allowed=True,
            reason="Allowed: no privacy rules triggered.",
            matched_rule=None,
        )

    screen_match = _SENSITIVE_SCREEN_RE.search(scan_surface)
    if screen_match:
        matched_kw = screen_match.group(0).lower()
        return PrivacyDecision(
            allowed=False,
            reason=f"Dropped frame: sensitive screen context '{matched_kw}' detected.",
            matched_rule=f"sensitive_context:{matched_kw}",
        )

    for rule_name, regex in _STRICT_SECRET_PATTERNS:
        if regex.search(scan_surface):
            return PrivacyDecision(
                allowed=False,
                reason="Dropped frame: extracted text matched a secret or PII pattern.",
                matched_rule=f"secret_pattern:{rule_name}",
            )

    for pattern_str, regex in _compile_patterns(tuple(cfg.secret_patterns)):
        if regex.search(scan_surface):
            return PrivacyDecision(
                allowed=False,
                reason="Dropped frame: extracted text matched a secret or PII pattern.",
                matched_rule=f"secret_pattern:{pattern_str}",
            )

    if _contains_luhn_card(scan_surface):
        return PrivacyDecision(
            allowed=False,
            reason="Dropped frame: extracted text contains a Luhn-valid payment card number.",
            matched_rule="secret_pattern:luhn_card",
        )

    for match in _SECRET_ASSIGNMENT_RE.finditer(scan_surface):
        value = match.group(1)
        if _is_high_entropy_secret(
            value,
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
