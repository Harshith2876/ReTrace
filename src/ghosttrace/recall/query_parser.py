"""Fast (<1 ms), deterministic, composable natural-language QueryPlan compiler."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from pydantic import BaseModel, Field

from ghosttrace.recall.temporal_search import ParsedTemporalQuery, parse_temporal_query

FilterKey = Literal["time", "app", "domain"]


class FilterPill(BaseModel):
    """Dismissible filter chip derived from an extracted natural-language constraint."""

    key: FilterKey
    label: str


class QueryPlan(BaseModel):
    """Structured execution plan compiled from a natural-language recall query."""

    raw_query: str
    min_captured_at_ms: int | None = None
    max_captured_at_ms: int | None = None
    time_label: str | None = None
    app_filter: str | None = None
    domain_filter: str | None = None
    source_label: str | None = None
    browser_hint: bool = False
    temporal_relation: ParsedTemporalQuery | None = None
    fts_query: str = ""
    vector_query: str = ""
    active_pills: list[FilterPill] = Field(default_factory=list)


_FTS_STOPWORDS = frozenset(
    {
        "all",
        "the",
        "a",
        "an",
        "i",
        "my",
        "me",
        "show",
        "find",
        "list",
        "what",
        "did",
        "was",
        "were",
        "browsed",
        "browse",
        "browsing",
        "viewed",
        "view",
        "viewing",
        "opened",
        "open",
        "opening",
        "saw",
        "see",
        "looked",
        "look",
        "looking",
        "at",
        "in",
        "on",
        "from",
        "during",
        "for",
        "of",
        "to",
        "that",
        "this",
        "with",
        "via",
        "using",
        "had",
        "have",
        "ago",
        "month",
        "months",
        "week",
        "weeks",
        "day",
        "days",
    }
)

_BROWSER_VERB_RE = re.compile(r"\b(?:i\s+)?brows(?:ed|e|ing)\b", re.IGNORECASE)

_LEADING_FILLER_RE = re.compile(
    r"^(?:"
    r"what\s+(?:did|was|were)\s+(?:i\s+)?(?:browse|browsed|browsing|view|viewed|open|opened|see|saw|look\s+at|looked\s+at|do|doing)\b|"
    r"what\s+(?:was|were)\s+(?:that|the)\b|"
    r"(?:show|find|get|list)\s+(?:me\s+)?(?:all\s+)?(?:the\s+)?|"
    r"all\s+(?:of\s+)?(?:the\s+)?|"
    r"(?:the|my|that|this)\s+"
    r")",
    re.IGNORECASE,
)

_TRAILING_FILLER_RE = re.compile(
    r"\s+(?:that\s+)?(?:i\s+)?(?:browsed|browse|viewed|opened|saw|looked\s+at|in|on|from|during|at)$",
    re.IGNORECASE,
)

_RELATIVE_DURATION_RE = re.compile(
    r"\b(?:(?:in|over|from|during|for)\s+(?:the\s+)?)?(?:last|past)\s+(\d+)\s*"
    r"(seconds?|secs?|minutes?|mins?|min|hours?|hrs?|hr|days?|m|h|d|s)\b",
    re.IGNORECASE,
)
_AGO_DURATION_RE = re.compile(
    r"\b(\d+)\s*(seconds?|secs?|minutes?|mins?|min|hours?|hrs?|hr|days?|weeks?)\s+ago\b",
    re.IGNORECASE,
)
_LAST_WEEK_RE = re.compile(r"\b(?:in\s+|from\s+|during\s+)?last\s+week\b", re.IGNORECASE)
_THIS_WEEK_RE = re.compile(r"\b(?:in\s+|from\s+|during\s+)?this\s+week\b", re.IGNORECASE)
_LAST_MONTH_RE = re.compile(r"\b(?:in\s+|from\s+|during\s+)?last\s+month\b", re.IGNORECASE)
_THIS_MONTH_RE = re.compile(r"\b(?:in\s+|from\s+|during\s+)?this\s+month\b", re.IGNORECASE)
_LAST_NIGHT_RE = re.compile(r"\b(?:from\s+|during\s+|on\s+)?last\s+night\b", re.IGNORECASE)
_THIS_MORNING_RE = re.compile(r"\b(?:in\s+|during\s+|from\s+)?this\s+morning\b", re.IGNORECASE)
_THIS_AFTERNOON_RE = re.compile(r"\b(?:in\s+|during\s+|from\s+)?this\s+afternoon\b", re.IGNORECASE)
_THIS_EVENING_RE = re.compile(
    r"\b(?:(?:in|during|from)\s+)?(?:this\s+evening|tonight)\b", re.IGNORECASE
)
_YESTERDAY_RE = re.compile(r"\b(?:from\s+|on\s+|during\s+)?yesterday\b", re.IGNORECASE)
_TODAY_RE = re.compile(r"\b(?:from\s+|for\s+|on\s+|during\s+)?today\b", re.IGNORECASE)

_MONTH_NAMES_PATTERN = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
_EXPLICIT_DAY_MONTH_RE = re.compile(
    rf"\b(?:(?:on|from|during)\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_NAMES_PATTERN})\b",
    re.IGNORECASE,
)
_EXPLICIT_MONTH_DAY_RE = re.compile(
    rf"\b(?:(?:on|from|during)\s+)?({_MONTH_NAMES_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)

_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}
_MONTH_ABBR = (
    "",
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


@dataclass(frozen=True)
class _SourceHintSpec:
    kind: Literal["domain", "app"]
    pattern: str
    value: str
    label: str
    preposition_or_solo: bool = False


_SOURCE_SPECS: tuple[_SourceHintSpec, ...] = (
    # Domains
    _SourceHintSpec("domain", r"myntra(?:\.com)?", "myntra.com", "Myntra"),
    _SourceHintSpec("domain", r"github(?:\.com)?", "github.com", "GitHub"),
    _SourceHintSpec("domain", r"youtube(?:\.com)?", "youtube.com", "YouTube"),
    _SourceHintSpec("domain", r"amazon(?:\.(?:in|com))?", "amazon.", "Amazon"),
    _SourceHintSpec("domain", r"flipkart(?:\.com)?", "flipkart.com", "Flipkart"),
    _SourceHintSpec("domain", r"ajio(?:\.com)?", "ajio.com", "AJIO"),
    _SourceHintSpec("domain", r"stack\s*overflow(?:\.com)?", "stackoverflow.com", "Stack Overflow"),
    _SourceHintSpec("domain", r"chatgpt(?:\.com)?", "chatgpt.com", "ChatGPT"),
    _SourceHintSpec("domain", r"claude(?:\.ai)?", "claude.ai", "Claude"),
    # Apps
    _SourceHintSpec("app", r"vs\s*code|vscode|visual\s+studio\s+code", "code.exe", "VS Code"),
    _SourceHintSpec("app", r"(?:google\s+)?chrome", "chrome.exe", "Chrome"),
    _SourceHintSpec("app", r"(?:microsoft\s+)?edge", "msedge.exe", "Edge"),
    _SourceHintSpec("app", r"brave(?:\s+browser)?", "brave.exe", "Brave"),
    _SourceHintSpec("app", r"firefox", "firefox.exe", "Firefox"),
    _SourceHintSpec("app", r"spotify", "spotify.exe", "Spotify"),
    _SourceHintSpec("app", r"whatsapp", "whatsapp.exe", "WhatsApp"),
    _SourceHintSpec("app", r"windows\s+terminal|terminal", "windowsterminal.exe", "Terminal", True),
    _SourceHintSpec("app", r"powershell", "powershell.exe", "PowerShell", True),
    _SourceHintSpec("app", r"discord", "discord.exe", "Discord"),
    _SourceHintSpec("app", r"slack", "slack.exe", "Slack"),
)


def _strip_span(text: str, start: int, end: int) -> str:
    left = text[:start].rstrip()
    right = text[end:].lstrip()
    if left and right:
        return f"{left} {right}"
    return left or right


def _extract_time_range(
    text: str,
    effective_now: int,
) -> tuple[str, int | None, int | None, str | None]:
    now_dt = datetime.fromtimestamp(effective_now / 1000.0)
    today_start = now_dt.replace(hour=0, minute=0, second=0, microsecond=0)

    m_ago = _AGO_DURATION_RE.search(text)
    if m_ago:
        amount = max(1, int(m_ago.group(1)))
        unit = m_ago.group(2).lower()
        if unit.startswith("d"):
            target_day = today_start - timedelta(days=amount)
            day_end = target_day + timedelta(days=1)
            label = f"{amount} day ago" if amount == 1 else f"{amount} days ago"
            return (
                _strip_span(text, m_ago.start(), m_ago.end()),
                int(target_day.timestamp() * 1000),
                int(day_end.timestamp() * 1000) - 1,
                label,
            )
        if unit.startswith("w"):
            this_monday = today_start - timedelta(days=today_start.weekday())
            target_monday = this_monday - timedelta(weeks=amount)
            target_end = target_monday + timedelta(days=7)
            label = f"{amount} week ago" if amount == 1 else f"{amount} weeks ago"
            return (
                _strip_span(text, m_ago.start(), m_ago.end()),
                int(target_monday.timestamp() * 1000),
                int(target_end.timestamp() * 1000) - 1,
                label,
            )
        if unit.startswith("h"):
            center = effective_now - amount * 3_600_000
            tolerance = 30 * 60_000
            label = f"{amount} hour ago" if amount == 1 else f"{amount} hours ago"
            return (
                _strip_span(text, m_ago.start(), m_ago.end()),
                center - tolerance,
                center + tolerance,
                label,
            )
        if unit.startswith("m"):
            center = effective_now - amount * 60_000
            tolerance = 15 * 60_000
            label = f"{amount} min ago" if amount == 1 else f"{amount} mins ago"
            return (
                _strip_span(text, m_ago.start(), m_ago.end()),
                center - tolerance,
                center + tolerance,
                label,
            )
        center = effective_now - amount * 1000
        tolerance = 60_000
        label = f"{amount} sec ago" if amount == 1 else f"{amount} secs ago"
        return (
            _strip_span(text, m_ago.start(), m_ago.end()),
            center - tolerance,
            center + tolerance,
            label,
        )

    m_rel = _RELATIVE_DURATION_RE.search(text)
    if m_rel:
        amount = max(1, int(m_rel.group(1)))
        unit = m_rel.group(2).lower()
        if unit.startswith("s"):
            delta_ms = amount * 1000
            label = f"Last {amount}s"
        elif unit.startswith("m"):
            delta_ms = amount * 60_000
            label = f"Last {amount} min"
        elif unit.startswith("h"):
            delta_ms = amount * 3_600_000
            label = f"Last {amount} hr" if amount == 1 else f"Last {amount} hrs"
        else:
            delta_ms = amount * 86_400_000
            label = f"Last {amount} day" if amount == 1 else f"Last {amount} days"
        return (
            _strip_span(text, m_rel.start(), m_rel.end()),
            effective_now - delta_ms,
            effective_now,
            label,
        )

    m_last_month = _LAST_MONTH_RE.search(text)
    if m_last_month:
        if today_start.month == 1:
            prev_year, prev_month = today_start.year - 1, 12
        else:
            prev_year, prev_month = today_start.year, today_start.month - 1
        prev_start = datetime(prev_year, prev_month, 1, 0, 0, 0, 0)
        cur_start = datetime(today_start.year, today_start.month, 1, 0, 0, 0, 0)
        return (
            _strip_span(text, m_last_month.start(), m_last_month.end()),
            int(prev_start.timestamp() * 1000),
            int(cur_start.timestamp() * 1000) - 1,
            "Last month",
        )

    m_this_month = _THIS_MONTH_RE.search(text)
    if m_this_month:
        cur_start = datetime(today_start.year, today_start.month, 1, 0, 0, 0, 0)
        return (
            _strip_span(text, m_this_month.start(), m_this_month.end()),
            int(cur_start.timestamp() * 1000),
            effective_now,
            "This month",
        )

    m_last_week = _LAST_WEEK_RE.search(text)
    if m_last_week:
        this_monday = today_start - timedelta(days=today_start.weekday())
        last_monday = this_monday - timedelta(days=7)
        return (
            _strip_span(text, m_last_week.start(), m_last_week.end()),
            int(last_monday.timestamp() * 1000),
            int(this_monday.timestamp() * 1000) - 1,
            "Last week",
        )

    m_this_week = _THIS_WEEK_RE.search(text)
    if m_this_week:
        this_monday = today_start - timedelta(days=today_start.weekday())
        return (
            _strip_span(text, m_this_week.start(), m_this_week.end()),
            int(this_monday.timestamp() * 1000),
            effective_now,
            "This week",
        )

    m_night = _LAST_NIGHT_RE.search(text)
    if m_night:
        yest_18 = (today_start - timedelta(days=1)).replace(hour=18)
        today_05 = today_start.replace(hour=5)
        return (
            _strip_span(text, m_night.start(), m_night.end()),
            int(yest_18.timestamp() * 1000),
            int(today_05.timestamp() * 1000),
            "Last night",
        )

    m_morning = _THIS_MORNING_RE.search(text)
    if m_morning:
        min_dt = today_start.replace(hour=5)
        max_dt = today_start.replace(hour=12)
        return (
            _strip_span(text, m_morning.start(), m_morning.end()),
            int(min_dt.timestamp() * 1000),
            int(max_dt.timestamp() * 1000) - 1,
            "This morning",
        )

    m_afternoon = _THIS_AFTERNOON_RE.search(text)
    if m_afternoon:
        min_dt = today_start.replace(hour=12)
        max_dt = today_start.replace(hour=17)
        return (
            _strip_span(text, m_afternoon.start(), m_afternoon.end()),
            int(min_dt.timestamp() * 1000),
            int(max_dt.timestamp() * 1000) - 1,
            "This afternoon",
        )

    m_evening = _THIS_EVENING_RE.search(text)
    if m_evening:
        min_dt = today_start.replace(hour=17)
        max_dt = today_start + timedelta(days=1)
        label = "Tonight" if "tonight" in m_evening.group(0).lower() else "This evening"
        return (
            _strip_span(text, m_evening.start(), m_evening.end()),
            int(min_dt.timestamp() * 1000),
            int(max_dt.timestamp() * 1000) - 1,
            label,
        )

    m_yest = _YESTERDAY_RE.search(text)
    if m_yest:
        yest_start = today_start - timedelta(days=1)
        return (
            _strip_span(text, m_yest.start(), m_yest.end()),
            int(yest_start.timestamp() * 1000),
            int(today_start.timestamp() * 1000) - 1,
            "Yesterday",
        )

    m_today = _TODAY_RE.search(text)
    if m_today:
        today_end = today_start + timedelta(days=1)
        return (
            _strip_span(text, m_today.start(), m_today.end()),
            int(today_start.timestamp() * 1000),
            int(today_end.timestamp() * 1000) - 1,
            "Today",
        )

    for regex, day_first in ((_EXPLICIT_DAY_MONTH_RE, True), (_EXPLICIT_MONTH_DAY_RE, False)):
        m_date = regex.search(text)
        if not m_date:
            continue
        day = int(m_date.group(1 if day_first else 2))
        month_tok = m_date.group(2 if day_first else 1).lower()
        month = _MONTH_MAP.get(month_tok)
        if month is None:
            continue
        year = now_dt.year
        try:
            target_start = datetime(year, month, day, 0, 0, 0, 0)
        except ValueError:
            continue
        if (target_start - today_start).days > 1:
            try:
                target_start = datetime(year - 1, month, day, 0, 0, 0, 0)
            except ValueError:
                continue
        target_end = target_start + timedelta(days=1)
        return (
            _strip_span(text, m_date.start(), m_date.end()),
            int(target_start.timestamp() * 1000),
            int(target_end.timestamp() * 1000) - 1,
            f"{_MONTH_ABBR[month]} {day}",
        )

    return text, None, None, None


def _extract_source_hint(
    text: str,
    *,
    dismissed: set[str],
) -> tuple[str, str | None, str | None, str | None]:
    """Extract at most one domain or app filter cue from ``text``."""
    # Pass 1: explicit preposition-prefixed cues ("on myntra", "in vscode", "from github")
    for spec in _SOURCE_SPECS:
        if spec.kind in dismissed:
            continue
        pat = re.compile(
            rf"\b(?:on|in|from|via|using|with)\s+(?:the\s+)?(?:{spec.pattern})\b",
            re.IGNORECASE,
        )
        m = pat.search(text)
        if m:
            updated = _strip_span(text, m.start(), m.end())
            if spec.kind == "domain":
                return updated, None, spec.value, spec.label
            return updated, spec.value, None, spec.label

    # Pass 2: standalone domain/app cues
    for spec in _SOURCE_SPECS:
        if spec.kind in dismissed:
            continue
        pat = re.compile(rf"\b(?:{spec.pattern})\b", re.IGNORECASE)
        m = pat.search(text)
        if not m:
            continue
        updated = _strip_span(text, m.start(), m.end())
        if spec.preposition_or_solo and _strip_fts_stopwords(updated):
            # Keep ambiguous words like "terminal" as topic tokens when paired with other keywords.
            continue
        if spec.kind == "domain":
            return updated, None, spec.value, spec.label
        return updated, spec.value, None, spec.label

    return text, None, None, None


def _strip_fts_stopwords(text: str) -> str:
    kept: list[str] = []
    for tok in text.split():
        norm = tok.strip(".,?!:;\"'()").lower()
        if norm and norm not in _FTS_STOPWORDS:
            kept.append(tok.strip(".,?!:;"))
    return " ".join(kept).strip()


def _clean_vector_query(text: str) -> str:
    cleaned = " ".join(text.split()).strip(" ?.,!")
    changed = True
    while changed and cleaned:
        changed = False
        updated = _LEADING_FILLER_RE.sub("", cleaned).strip(" ?.,!")
        if updated != cleaned:
            cleaned = updated
            changed = True
        updated = _TRAILING_FILLER_RE.sub("", cleaned).strip(" ?.,!")
        if updated != cleaned:
            cleaned = updated
            changed = True
    if not _strip_fts_stopwords(cleaned):
        return ""
    return cleaned


def parse_query_plan(
    raw_query: str,
    *,
    now_ms: int | None = None,
    dismissed_filters: set[str] | None = None,
) -> QueryPlan:
    """Compile a natural-language recall query into a deterministic ``QueryPlan``."""
    raw = " ".join((raw_query or "").split()).strip()
    if not raw:
        return QueryPlan(raw_query=raw_query or "")

    dismissed = {k.strip().lower() for k in (dismissed_filters or set()) if k and k.strip()}
    effective_now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    remaining = raw

    min_ms: int | None = None
    max_ms: int | None = None
    time_label: str | None = None
    if "time" not in dismissed:
        remaining, min_ms, max_ms, time_label = _extract_time_range(remaining, effective_now)

    # Preserve relational temporal queries ("terminal output after playing barbaad song")
    temporal_rel = parse_temporal_query(remaining) if remaining else None
    if temporal_rel is not None:
        active_pills: list[FilterPill] = []
        if time_label is not None and (min_ms is not None or max_ms is not None):
            active_pills.append(FilterPill(key="time", label=time_label))
        return QueryPlan(
            raw_query=raw_query,
            min_captured_at_ms=min_ms,
            max_captured_at_ms=max_ms,
            time_label=time_label,
            temporal_relation=temporal_rel,
            fts_query=temporal_rel.target_query,
            vector_query=temporal_rel.target_query,
            active_pills=active_pills,
        )

    remaining, app_filter, domain_filter, source_label = _extract_source_hint(
        remaining,
        dismissed=dismissed,
    )

    browser_hint = False
    if app_filter is None and _BROWSER_VERB_RE.search(remaining):
        browser_hint = True

    fts_query = _strip_fts_stopwords(remaining)
    vector_query = _clean_vector_query(remaining)

    active_pills = []
    if time_label is not None and (min_ms is not None or max_ms is not None):
        active_pills.append(FilterPill(key="time", label=time_label))
    if domain_filter is not None and source_label is not None:
        active_pills.append(FilterPill(key="domain", label=source_label))
    elif app_filter is not None and source_label is not None:
        active_pills.append(FilterPill(key="app", label=source_label))

    return QueryPlan(
        raw_query=raw_query,
        min_captured_at_ms=min_ms,
        max_captured_at_ms=max_ms,
        time_label=time_label,
        app_filter=app_filter,
        domain_filter=domain_filter,
        source_label=source_label,
        browser_hint=browser_hint,
        temporal_relation=None,
        fts_query=fts_query,
        vector_query=vector_query,
        active_pills=active_pills,
    )
