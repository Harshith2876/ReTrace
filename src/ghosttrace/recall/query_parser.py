"""Fast (<1 ms), deterministic, composable natural-language QueryPlan compiler."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal, Sequence

from pydantic import BaseModel, Field

from ghosttrace.config import VLMConfig, load_config
from ghosttrace.recall.source_jump import app_display_name
from ghosttrace.recall.temporal_search import ParsedTemporalQuery, parse_temporal_query

FilterKey = Literal["time", "app", "domain", "sort"]
SortBy = Literal["relevance", "recency"]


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
    sort_by: SortBy = "relevance"
    temporal_relation: ParsedTemporalQuery | None = None
    fts_query: str = ""
    vector_query: str = ""
    active_pills: list[FilterPill] = Field(default_factory=list)


CONVERSATIONAL_STOPWORDS = frozenset(
    {
        # Articles, determiners, conjunctions, prepositions
        "a",
        "an",
        "the",
        "all",
        "some",
        "any",
        "every",
        "each",
        "both",
        "few",
        "more",
        "most",
        "other",
        "another",
        "such",
        "no",
        "nor",
        "not",
        "only",
        "own",
        "same",
        "so",
        "than",
        "too",
        "very",
        "and",
        "but",
        "or",
        "if",
        "because",
        "as",
        "until",
        "while",
        "of",
        "at",
        "by",
        "for",
        "with",
        "about",
        "against",
        "between",
        "into",
        "through",
        "during",
        "above",
        "below",
        "to",
        "from",
        "up",
        "down",
        "in",
        "out",
        "on",
        "off",
        "over",
        "under",
        "again",
        "further",
        "then",
        "once",
        "here",
        "there",
        "via",
        "using",
        "till",
        "far",
        # Pronouns
        "i",
        "me",
        "my",
        "myself",
        "we",
        "our",
        "ours",
        "ourselves",
        "you",
        "your",
        "yours",
        "yourself",
        "he",
        "him",
        "his",
        "himself",
        "she",
        "her",
        "hers",
        "herself",
        "it",
        "its",
        "itself",
        "they",
        "them",
        "their",
        "theirs",
        "themselves",
        "this",
        "that",
        "these",
        "those",
        # Question words
        "what",
        "whatever",
        "which",
        "who",
        "whom",
        "whose",
        "where",
        "when",
        "why",
        "how",
        # Auxiliaries & modals
        "am",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "having",
        "do",
        "does",
        "did",
        "doing",
        "done",
        "will",
        "would",
        "shall",
        "should",
        "can",
        "could",
        "may",
        "might",
        "must",
        # Vague nouns & filler
        "thing",
        "things",
        "stuff",
        "something",
        "anything",
        "everything",
        "nothing",
        "page",
        "pages",
        "site",
        "sites",
        "website",
        "websites",
        "tab",
        "tabs",
        "screen",
        "screens",
        "window",
        "windows",
        "app",
        "apps",
        "memory",
        "memories",
        "item",
        "items",
        "one",
        "ones",
        # Common action & recall verbs
        "browse",
        "browsed",
        "browsing",
        "view",
        "viewed",
        "viewing",
        "open",
        "opened",
        "opening",
        "see",
        "saw",
        "seen",
        "seeing",
        "look",
        "looked",
        "looking",
        "check",
        "checked",
        "checking",
        "visit",
        "visited",
        "visiting",
        "work",
        "worked",
        "working",
        "read",
        "reading",
        "watch",
        "watched",
        "watching",
        "play",
        "played",
        "playing",
        "search",
        "searched",
        "searching",
        "find",
        "found",
        "show",
        "showed",
        "shown",
        "tell",
        "told",
        "give",
        "gave",
        "get",
        "got",
        "remember",
        "recall",
        "use",
        "used",
        "went",
        "go",
        "going",
        "please",
        # Temporal filler remnants
        "just",
        "now",
        "right",
        "ago",
        "back",
        "recently",
        "earlier",
        "moment",
        "moments",
        "bit",
        "month",
        "months",
        "week",
        "weeks",
        "day",
        "days",
        "hour",
        "hours",
        "hr",
        "hrs",
        "minute",
        "minutes",
        "min",
        "mins",
        "second",
        "seconds",
        "sec",
        "secs",
    }
)

_CONTRACTION_PAIRS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bwhat's\b", re.IGNORECASE), "what is"),
    (re.compile(r"\bwhere's\b", re.IGNORECASE), "where is"),
    (re.compile(r"\bwhen's\b", re.IGNORECASE), "when is"),
    (re.compile(r"\bwho's\b", re.IGNORECASE), "who is"),
    (re.compile(r"\bhow's\b", re.IGNORECASE), "how is"),
    (re.compile(r"\bthat's\b", re.IGNORECASE), "that is"),
    (re.compile(r"\bit's\b", re.IGNORECASE), "it is"),
    (re.compile(r"\bthere's\b", re.IGNORECASE), "there is"),
    (re.compile(r"\bhere's\b", re.IGNORECASE), "here is"),
    (re.compile(r"\bdidn't\b", re.IGNORECASE), "did not"),
    (re.compile(r"\bdon't\b", re.IGNORECASE), "do not"),
    (re.compile(r"\bdoesn't\b", re.IGNORECASE), "does not"),
    (re.compile(r"\bwasn't\b", re.IGNORECASE), "was not"),
    (re.compile(r"\bweren't\b", re.IGNORECASE), "were not"),
    (re.compile(r"\bisn't\b", re.IGNORECASE), "is not"),
    (re.compile(r"\baren't\b", re.IGNORECASE), "are not"),
    (re.compile(r"\bhaven't\b", re.IGNORECASE), "have not"),
    (re.compile(r"\bhasn't\b", re.IGNORECASE), "has not"),
    (re.compile(r"\bhadn't\b", re.IGNORECASE), "had not"),
    (re.compile(r"\bcan't\b", re.IGNORECASE), "can not"),
    (re.compile(r"\bcouldn't\b", re.IGNORECASE), "could not"),
    (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bwouldn't\b", re.IGNORECASE), "would not"),
    (re.compile(r"\bshouldn't\b", re.IGNORECASE), "should not"),
    (re.compile(r"\bi'm\b", re.IGNORECASE), "i am"),
    (re.compile(r"\bi've\b", re.IGNORECASE), "i have"),
    (re.compile(r"\bi'd\b", re.IGNORECASE), "i had"),
    (re.compile(r"\bi'll\b", re.IGNORECASE), "i will"),
    (re.compile(r"\byou're\b", re.IGNORECASE), "you are"),
    (re.compile(r"\byou've\b", re.IGNORECASE), "you have"),
    (re.compile(r"\bwe're\b", re.IGNORECASE), "we are"),
    (re.compile(r"\bthey're\b", re.IGNORECASE), "they are"),
    (re.compile(r"\b([A-Za-z0-9]+)'s\b", re.IGNORECASE), r"\1"),
)

_TIME_UNIT_LOOKAHEAD = (
    r"(?=(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?)\b)"
)
_NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
}
_TENS_WORDS = ("twenty", "thirty", "forty", "fifty")
_ONES_WORDS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_COMPOUND_NUM_RE = re.compile(
    rf"\b({'|'.join(_TENS_WORDS)})[-\s]+({'|'.join(_ONES_WORDS)})\s+{_TIME_UNIT_LOOKAHEAD}",
    re.IGNORECASE,
)
_SINGLE_NUM_RE = re.compile(
    rf"\b({'|'.join(_NUMBER_WORDS.keys())})\s+{_TIME_UNIT_LOOKAHEAD}",
    re.IGNORECASE,
)

_BROWSER_VERB_RE = re.compile(r"\b(?:i\s+)?brows(?:ed|e|ing)\b", re.IGNORECASE)
_RECENCY_MODIFIER_RE = re.compile(r"\b(?:most\s+recent|latest|newest|last)\b", re.IGNORECASE)

_LEADING_FILLER_RE = re.compile(
    r"^(?:"
    r"what\s+(?:did|do|was|were|is|have)\s+(?:i\s+)?(?:browse|browsed|browsing|view|viewed|open|opened|see|saw|seen|look\s+at|looked\s+at|check|checked|visit|visited|work\s+on|worked\s+on|do|doing|done)\b|"
    r"what\s+(?:was|were|is)\s+(?:that|the)\b|"
    r"(?:show|find|get|list|tell|give)\s+(?:me\s+)?(?:all\s+)?(?:of\s+)?(?:the\s+)?|"
    r"all\s+(?:of\s+)?(?:the\s+)?|"
    r"(?:the|my|that|this|those|these)\s+"
    r")",
    re.IGNORECASE,
)

_TRAILING_FILLER_RE = re.compile(
    r"\s+(?:that\s+)?(?:i\s+)?(?:browsed|browse|viewed|opened|saw|looked\s+at|checked|visited|worked\s+on|did|in|on|from|during|at|for|to)$",
    re.IGNORECASE,
)

# Time grammar patterns
_IMMEDIATE_JUST_NOW_RE = re.compile(
    r"\b(?:just\s+a\s+(?:sec(?:ond)?|moment)\s+(?:ago|back)|a\s+(?:sec(?:ond)?|moment)\s+(?:ago|back)|"
    r"moments?\s+(?:ago|back)|just\s+now|right\s+now)\b",
    re.IGNORECASE,
)
_IMMEDIATE_RECENTLY_RE = re.compile(
    r"\b(?:a\s+(?:little\s+)?(?:bit|while)\s+(?:ago|back)|some\s+time\s+(?:ago|back)|(?<!\ba\s)few\s+mins?\s+(?:ago|back)|recently)\b",
    re.IGNORECASE,
)
_EARLIER_TODAY_RE = re.compile(
    r"\b(?:earlier\s+today|so\s+far\s+today|till\s+now|until\s+now|earlier)\b",
    re.IGNORECASE,
)
_AGO_OR_BACK_RE = re.compile(
    r"\b(\d+)\s*(seconds?|secs?|s|minutes?|mins?|min|m|hours?|hrs?|hr|h|days?|d|weeks?|w|months?)\s+(?:ago|back)\b",
    re.IGNORECASE,
)
_RELATIVE_DURATION_RE = re.compile(
    r"\b(?:(?:in|over|from|during|for)\s+(?:the\s+)?)?(?:last|past)\s+(\d+)\s*"
    r"(seconds?|secs?|s|minutes?|mins?|min|m|hours?|hrs?|hr|h|days?|d|weeks?|w|months?)\b",
    re.IGNORECASE,
)
_DAY_BEFORE_YESTERDAY_RE = re.compile(
    r"\b(?:from\s+|on\s+|the\s+)?day\s+before\s+yesterday\b",
    re.IGNORECASE,
)
_LAST_WEEKEND_RE = re.compile(r"\b(?:in\s+|on\s+|from\s+|during\s+)?last\s+weekend\b", re.IGNORECASE)
_THIS_WEEKEND_RE = re.compile(r"\b(?:in\s+|on\s+|from\s+|during\s+)?this\s+weekend\b", re.IGNORECASE)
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

_WEEKDAY_RE = re.compile(
    r"\b(?:(last|this|on|from|during)\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.IGNORECASE,
)
_WEEKDAY_MAP: dict[str, int] = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

_CLOCK_NAMED_RE = re.compile(
    r"\b(since|after|before|around|at)\s+(noon|midnight)\b",
    re.IGNORECASE,
)
_CLOCK_AMPM_RE = re.compile(
    r"\b(since|after|before|around|at)\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b",
    re.IGNORECASE,
)
_CLOCK_24H_RE = re.compile(
    r"\b(since|after|before|around|at)\s+(\d{1,2}):(\d{2})\b",
    re.IGNORECASE,
)

_MONTH_NAMES_PATTERN = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
_FULL_MONTH_NAMES_PATTERN = (
    r"january|february|march|april|may|june|july|august|september|october|november|december"
)
_ISO_DATE_RE = re.compile(
    r"\b(?:(?:on|from|during)\s+)?(\d{4})-(\d{1,2})-(\d{1,2})\b",
    re.IGNORECASE,
)
_SLASH_DATE_RE = re.compile(
    r"\b(?:(?:on|from|during)\s+)?(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b",
    re.IGNORECASE,
)
_EXPLICIT_DAY_MONTH_RE = re.compile(
    rf"\b(?:(?:on|from|during)\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_NAMES_PATTERN})\b",
    re.IGNORECASE,
)
_EXPLICIT_MONTH_DAY_RE = re.compile(
    rf"\b(?:(?:on|from|during)\s+)?({_MONTH_NAMES_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)
_STANDALONE_MONTH_RE = re.compile(
    rf"\b(?:(?:in|from|during)\s+({_MONTH_NAMES_PATTERN})|({_FULL_MONTH_NAMES_PATTERN}))\b",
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
_MONTH_FULL = (
    "",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


@dataclass(frozen=True)
class _SourceHintSpec:
    kind: Literal["domain", "app"]
    token: str
    value: str
    label: str
    preposition_or_solo: bool = False


_STATIC_SOURCE_SPECS: tuple[_SourceHintSpec, ...] = (
    # Domains
    _SourceHintSpec("domain", "myntra.com", "myntra.com", "Myntra"),
    _SourceHintSpec("domain", "myntra", "myntra.com", "Myntra"),
    _SourceHintSpec("domain", "github.com", "github.com", "GitHub"),
    _SourceHintSpec("domain", "github", "github.com", "GitHub"),
    _SourceHintSpec("domain", "youtube.com", "youtube.com", "YouTube"),
    _SourceHintSpec("domain", "youtube", "youtube.com", "YouTube"),
    _SourceHintSpec("domain", "amazon.in", "amazon.in", "Amazon"),
    _SourceHintSpec("domain", "amazon.com", "amazon.com", "Amazon"),
    _SourceHintSpec("domain", "amazon", "amazon.", "Amazon"),
    _SourceHintSpec("domain", "flipkart.com", "flipkart.com", "Flipkart"),
    _SourceHintSpec("domain", "flipkart", "flipkart.com", "Flipkart"),
    _SourceHintSpec("domain", "ajio.com", "ajio.com", "AJIO"),
    _SourceHintSpec("domain", "ajio", "ajio.com", "AJIO"),
    _SourceHintSpec("domain", "stackoverflow.com", "stackoverflow.com", "Stack Overflow"),
    _SourceHintSpec("domain", "stack overflow", "stackoverflow.com", "Stack Overflow"),
    _SourceHintSpec("domain", "stackoverflow", "stackoverflow.com", "Stack Overflow"),
    _SourceHintSpec("domain", "chatgpt.com", "chatgpt.com", "ChatGPT"),
    _SourceHintSpec("domain", "chatgpt", "chatgpt.com", "ChatGPT"),
    _SourceHintSpec("domain", "claude.ai", "claude.ai", "Claude"),
    _SourceHintSpec("domain", "claude", "claude.ai", "Claude"),
    # Apps
    _SourceHintSpec("app", "visual studio code", "code.exe", "VS Code"),
    _SourceHintSpec("app", "vs code", "code.exe", "VS Code"),
    _SourceHintSpec("app", "vscode", "code.exe", "VS Code"),
    _SourceHintSpec("app", "google chrome", "chrome.exe", "Chrome"),
    _SourceHintSpec("app", "chrome", "chrome.exe", "Chrome"),
    _SourceHintSpec("app", "microsoft edge", "msedge.exe", "Edge"),
    _SourceHintSpec("app", "edge", "msedge.exe", "Edge"),
    _SourceHintSpec("app", "brave browser", "brave.exe", "Brave"),
    _SourceHintSpec("app", "brave", "brave.exe", "Brave"),
    _SourceHintSpec("app", "firefox", "firefox.exe", "Firefox"),
    _SourceHintSpec("app", "spotify", "spotify.exe", "Spotify"),
    _SourceHintSpec("app", "whatsapp", "whatsapp.root.exe", "WhatsApp"),
    _SourceHintSpec("app", "windows terminal", "windowsterminal.exe", "Terminal", True),
    _SourceHintSpec("app", "terminal", "windowsterminal.exe", "Terminal", True),
    _SourceHintSpec("app", "powershell", "powershell.exe", "PowerShell", True),
    _SourceHintSpec("app", "discord", "discord.exe", "Discord"),
    _SourceHintSpec("app", "slack", "slack.exe", "Slack"),
)
_AMBIGUOUS_STANDALONE_SOURCES = frozenset({"terminal", "powershell", "explorer", "mail", "notes"})


def _normalize_contractions(text: str) -> str:
    cleaned = (
        (text or "")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    for pattern, repl in _CONTRACTION_PAIRS:
        cleaned = pattern.sub(repl, cleaned)
    return " ".join(cleaned.split()).strip()


def _normalize_number_words_for_time(text: str) -> str:
    out = re.sub(
        r"\bhalf\s+(?:an?\s+)?(?:hr|hour)\b",
        "30 minutes",
        text,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        rf"\b(?:a\s+)?couple(?:\s+of)?\s+{_TIME_UNIT_LOOKAHEAD}",
        "2 ",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        rf"\b(?:a\s+)?few\s+{_TIME_UNIT_LOOKAHEAD}",
        "3 ",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        rf"\bseveral\s+{_TIME_UNIT_LOOKAHEAD}",
        "5 ",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        rf"\b(?:an?)\s+{_TIME_UNIT_LOOKAHEAD}",
        "1 ",
        out,
        flags=re.IGNORECASE,
    )
    out = _COMPOUND_NUM_RE.sub(
        lambda m: f"{_NUMBER_WORDS[m.group(1).lower()] + _NUMBER_WORDS[m.group(2).lower()]} ",
        out,
    )
    out = _SINGLE_NUM_RE.sub(
        lambda m: f"{_NUMBER_WORDS[m.group(1).lower()]} ",
        out,
    )
    return " ".join(out.split()).strip()


def _strip_span(text: str, start: int, end: int) -> str:
    left = text[:start].rstrip()
    right = text[end:].lstrip()
    if left and right:
        return f"{left} {right}"
    return left or right


def _month_bounds(year: int, month: int) -> tuple[int, int]:
    start_dt = datetime(year, month, 1, 0, 0, 0, 0)
    if month == 12:
        end_dt = datetime(year + 1, 1, 1, 0, 0, 0, 0)
    else:
        end_dt = datetime(year, month + 1, 1, 0, 0, 0, 0)
    return int(start_dt.timestamp() * 1000), int(end_dt.timestamp() * 1000) - 1


def _format_clock_label(hour_24: int, minute: int) -> str:
    if hour_24 == 12 and minute == 0:
        return "noon"
    if hour_24 == 0 and minute == 0:
        return "midnight"
    suffix = "PM" if hour_24 >= 12 else "AM"
    h12 = hour_24 % 12 or 12
    if minute == 0:
        return f"{h12} {suffix}"
    return f"{h12}:{minute:02d} {suffix}"


def _extract_time_range(
    text: str,
    effective_now: int,
) -> tuple[str, int | None, int | None, str | None]:
    now_dt = datetime.fromtimestamp(effective_now / 1000.0)
    today_start = now_dt.replace(hour=0, minute=0, second=0, microsecond=0)

    # 1. Immediate & recency phrases (checked before number-word normalization)
    m_imm = _IMMEDIATE_JUST_NOW_RE.search(text)
    if m_imm:
        return (
            _strip_span(text, m_imm.start(), m_imm.end()),
            effective_now - 30 * 60_000,
            effective_now,
            "Just now",
        )

    m_rec = _IMMEDIATE_RECENTLY_RE.search(text)
    if m_rec:
        return (
            _strip_span(text, m_rec.start(), m_rec.end()),
            effective_now - 2 * 3_600_000,
            effective_now,
            "Recently",
        )

    m_earlier = _EARLIER_TODAY_RE.search(text)
    if m_earlier:
        return (
            _strip_span(text, m_earlier.start(), m_earlier.end()),
            int(today_start.timestamp() * 1000),
            effective_now,
            "Earlier today",
        )

    norm_text = _normalize_number_words_for_time(text)

    # 2. Universal "<N> <unit> ago|back"
    m_ago = _AGO_OR_BACK_RE.search(norm_text)
    if m_ago:
        amount = max(1, int(m_ago.group(1)))
        unit = m_ago.group(2).lower()
        if unit.startswith("mo"):
            total_months = (today_start.year * 12 + (today_start.month - 1)) - amount
            t_year, t_month0 = divmod(total_months, 12)
            min_ms, max_ms = _month_bounds(t_year, t_month0 + 1)
            label = f"{amount} month ago" if amount == 1 else f"{amount} months ago"
            return _strip_span(norm_text, m_ago.start(), m_ago.end()), min_ms, max_ms, label
        if unit.startswith("d"):
            target_day = today_start - timedelta(days=amount)
            day_end = target_day + timedelta(days=1)
            label = f"{amount} day ago" if amount == 1 else f"{amount} days ago"
            return (
                _strip_span(norm_text, m_ago.start(), m_ago.end()),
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
                _strip_span(norm_text, m_ago.start(), m_ago.end()),
                int(target_monday.timestamp() * 1000),
                int(target_end.timestamp() * 1000) - 1,
                label,
            )
        if unit.startswith("h"):
            center = effective_now - amount * 3_600_000
            tolerance = 30 * 60_000
            label = f"{amount} hour ago" if amount == 1 else f"{amount} hours ago"
            return (
                _strip_span(norm_text, m_ago.start(), m_ago.end()),
                center - tolerance,
                center + tolerance,
                label,
            )
        if unit.startswith("m"):
            center = effective_now - amount * 60_000
            tolerance = 15 * 60_000
            label = f"{amount} min ago" if amount == 1 else f"{amount} mins ago"
            return (
                _strip_span(norm_text, m_ago.start(), m_ago.end()),
                center - tolerance,
                min(effective_now, center + tolerance),
                label,
            )
        center = effective_now - amount * 1000
        tolerance = 60_000
        label = f"{amount} sec ago" if amount == 1 else f"{amount} secs ago"
        return (
            _strip_span(norm_text, m_ago.start(), m_ago.end()),
            center - tolerance,
            min(effective_now, center + tolerance),
            label,
        )

    # 3. Relative "last/past N <unit>"
    m_rel = _RELATIVE_DURATION_RE.search(norm_text)
    if m_rel:
        amount = max(1, int(m_rel.group(1)))
        unit = m_rel.group(2).lower()
        if unit.startswith("mo"):
            delta_ms = amount * 30 * 86_400_000
            label = f"Last {amount} month" if amount == 1 else f"Last {amount} months"
        elif unit.startswith("w"):
            delta_ms = amount * 7 * 86_400_000
            label = f"Last {amount} week" if amount == 1 else f"Last {amount} weeks"
        elif unit.startswith("s"):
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
            _strip_span(norm_text, m_rel.start(), m_rel.end()),
            effective_now - delta_ms,
            effective_now,
            label,
        )

    # 4. Day before yesterday & named calendar periods
    m_dby = _DAY_BEFORE_YESTERDAY_RE.search(norm_text)
    if m_dby:
        dby_start = today_start - timedelta(days=2)
        dby_end = dby_start + timedelta(days=1)
        return (
            _strip_span(norm_text, m_dby.start(), m_dby.end()),
            int(dby_start.timestamp() * 1000),
            int(dby_end.timestamp() * 1000) - 1,
            "Day before yesterday",
        )

    m_lwe = _LAST_WEEKEND_RE.search(norm_text)
    if m_lwe:
        this_monday = today_start - timedelta(days=today_start.weekday())
        last_sat = this_monday - timedelta(days=2)
        return (
            _strip_span(norm_text, m_lwe.start(), m_lwe.end()),
            int(last_sat.timestamp() * 1000),
            int(this_monday.timestamp() * 1000) - 1,
            "Last weekend",
        )

    m_twe = _THIS_WEEKEND_RE.search(norm_text)
    if m_twe:
        this_monday = today_start - timedelta(days=today_start.weekday())
        this_sat = this_monday + timedelta(days=5)
        next_mon = this_monday + timedelta(days=7)
        return (
            _strip_span(norm_text, m_twe.start(), m_twe.end()),
            int(this_sat.timestamp() * 1000),
            int(next_mon.timestamp() * 1000) - 1,
            "This weekend",
        )

    m_last_month = _LAST_MONTH_RE.search(norm_text)
    if m_last_month:
        if today_start.month == 1:
            prev_year, prev_month = today_start.year - 1, 12
        else:
            prev_year, prev_month = today_start.year, today_start.month - 1
        min_ms, max_ms = _month_bounds(prev_year, prev_month)
        return _strip_span(norm_text, m_last_month.start(), m_last_month.end()), min_ms, max_ms, "Last month"

    m_this_month = _THIS_MONTH_RE.search(norm_text)
    if m_this_month:
        cur_start = datetime(today_start.year, today_start.month, 1, 0, 0, 0, 0)
        return (
            _strip_span(norm_text, m_this_month.start(), m_this_month.end()),
            int(cur_start.timestamp() * 1000),
            effective_now,
            "This month",
        )

    m_last_week = _LAST_WEEK_RE.search(norm_text)
    if m_last_week:
        this_monday = today_start - timedelta(days=today_start.weekday())
        last_monday = this_monday - timedelta(days=7)
        return (
            _strip_span(norm_text, m_last_week.start(), m_last_week.end()),
            int(last_monday.timestamp() * 1000),
            int(this_monday.timestamp() * 1000) - 1,
            "Last week",
        )

    m_this_week = _THIS_WEEK_RE.search(norm_text)
    if m_this_week:
        this_monday = today_start - timedelta(days=today_start.weekday())
        return (
            _strip_span(norm_text, m_this_week.start(), m_this_week.end()),
            int(this_monday.timestamp() * 1000),
            effective_now,
            "This week",
        )

    m_night = _LAST_NIGHT_RE.search(norm_text)
    if m_night:
        yest_18 = (today_start - timedelta(days=1)).replace(hour=18)
        today_05 = today_start.replace(hour=5)
        return (
            _strip_span(norm_text, m_night.start(), m_night.end()),
            int(yest_18.timestamp() * 1000),
            int(today_05.timestamp() * 1000),
            "Last night",
        )

    m_morning = _THIS_MORNING_RE.search(norm_text)
    if m_morning:
        return (
            _strip_span(norm_text, m_morning.start(), m_morning.end()),
            int(today_start.replace(hour=5).timestamp() * 1000),
            int(today_start.replace(hour=12).timestamp() * 1000) - 1,
            "This morning",
        )

    m_afternoon = _THIS_AFTERNOON_RE.search(norm_text)
    if m_afternoon:
        return (
            _strip_span(norm_text, m_afternoon.start(), m_afternoon.end()),
            int(today_start.replace(hour=12).timestamp() * 1000),
            int(today_start.replace(hour=17).timestamp() * 1000) - 1,
            "This afternoon",
        )

    m_evening = _THIS_EVENING_RE.search(norm_text)
    if m_evening:
        label = "Tonight" if "tonight" in m_evening.group(0).lower() else "This evening"
        return (
            _strip_span(norm_text, m_evening.start(), m_evening.end()),
            int(today_start.replace(hour=17).timestamp() * 1000),
            int((today_start + timedelta(days=1)).timestamp() * 1000) - 1,
            label,
        )

    m_yest = _YESTERDAY_RE.search(norm_text)
    if m_yest:
        yest_start = today_start - timedelta(days=1)
        return (
            _strip_span(norm_text, m_yest.start(), m_yest.end()),
            int(yest_start.timestamp() * 1000),
            int(today_start.timestamp() * 1000) - 1,
            "Yesterday",
        )

    m_today = _TODAY_RE.search(norm_text)
    if m_today:
        today_end = today_start + timedelta(days=1)
        return (
            _strip_span(norm_text, m_today.start(), m_today.end()),
            int(today_start.timestamp() * 1000),
            int(today_end.timestamp() * 1000) - 1,
            "Today",
        )

    # 5. Weekdays ("on monday", "last friday", "this tuesday", "monday")
    m_wd = _WEEKDAY_RE.search(norm_text)
    if m_wd:
        mod = (m_wd.group(1) or "").lower()
        wd_name = m_wd.group(2).lower()
        target_wd = _WEEKDAY_MAP[wd_name]
        today_wd = today_start.weekday()
        days_back = (today_wd - target_wd) % 7
        if mod == "last" and days_back == 0:
            days_back = 7
        target_day = today_start - timedelta(days=days_back)
        day_end = target_day + timedelta(days=1)
        return (
            _strip_span(norm_text, m_wd.start(), m_wd.end()),
            int(target_day.timestamp() * 1000),
            int(day_end.timestamp() * 1000) - 1,
            wd_name.capitalize(),
        )

    # 6. Clock times ("at 11 am", "around 7:30 pm", "since 10 am", "after 2 pm", "before noon")
    for regex, mode in (
        (_CLOCK_NAMED_RE, "named"),
        (_CLOCK_AMPM_RE, "ampm"),
        (_CLOCK_24H_RE, "24h"),
    ):
        m_clk = regex.search(norm_text)
        if not m_clk:
            continue
        prep = m_clk.group(1).lower()
        if mode == "named":
            hour_24 = 12 if m_clk.group(2).lower() == "noon" else 0
            minute = 0
        elif mode == "ampm":
            raw_h = int(m_clk.group(2))
            minute = int(m_clk.group(3) or 0)
            ampm = m_clk.group(4).lower()
            if not (1 <= raw_h <= 12 and 0 <= minute <= 59):
                continue
            hour_24 = (raw_h % 12) + (12 if ampm == "pm" else 0)
        else:
            hour_24 = int(m_clk.group(2))
            minute = int(m_clk.group(3))
            if not (0 <= hour_24 <= 23 and 0 <= minute <= 59):
                continue

        target_dt = today_start.replace(hour=hour_24, minute=minute, second=0, microsecond=0)
        if target_dt > now_dt:
            target_dt -= timedelta(days=1)
        target_ms = int(target_dt.timestamp() * 1000)
        clock_lbl = _format_clock_label(hour_24, minute)

        if prep in {"since", "after"}:
            return (
                _strip_span(norm_text, m_clk.start(), m_clk.end()),
                target_ms,
                effective_now,
                f"Since {clock_lbl}",
            )
        if prep == "before":
            day_floor = int(target_dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)
            return (
                _strip_span(norm_text, m_clk.start(), m_clk.end()),
                day_floor,
                target_ms,
                f"Before {clock_lbl}",
            )
        tol = 45 * 60_000
        return (
            _strip_span(norm_text, m_clk.start(), m_clk.end()),
            target_ms - tol,
            target_ms + tol,
            f"Around {clock_lbl}",
        )

    # 7. Explicit ISO dates ("2026-11-30"), slash dates ("30/11"), and day/month dates ("30 nov", "nov 30th")
    m_iso = _ISO_DATE_RE.search(norm_text)
    if m_iso:
        year, month, day = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        try:
            target_start = datetime(year, month, day, 0, 0, 0, 0)
            target_end = target_start + timedelta(days=1)
            return (
                _strip_span(norm_text, m_iso.start(), m_iso.end()),
                int(target_start.timestamp() * 1000),
                int(target_end.timestamp() * 1000) - 1,
                f"{_MONTH_ABBR[month]} {day}",
            )
        except ValueError:
            pass

    m_slash = _SLASH_DATE_RE.search(norm_text)
    if m_slash:
        p1, p2 = int(m_slash.group(1)), int(m_slash.group(2))
        raw_yr = m_slash.group(3)
        year = (2000 + int(raw_yr)) if (raw_yr and len(raw_yr) == 2) else (int(raw_yr) if raw_yr else now_dt.year)
        day, month = (p2, p1) if (p2 > 12 and 1 <= p1 <= 12) else (p1, p2)
        try:
            target_start = datetime(year, month, day, 0, 0, 0, 0)
            if raw_yr is None and (target_start - today_start).days > 1:
                target_start = datetime(year - 1, month, day, 0, 0, 0, 0)
            target_end = target_start + timedelta(days=1)
            return (
                _strip_span(norm_text, m_slash.start(), m_slash.end()),
                int(target_start.timestamp() * 1000),
                int(target_end.timestamp() * 1000) - 1,
                f"{_MONTH_ABBR[month]} {day}",
            )
        except ValueError:
            pass

    for regex, day_first in ((_EXPLICIT_DAY_MONTH_RE, True), (_EXPLICIT_MONTH_DAY_RE, False)):
        m_date = regex.search(norm_text)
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
            _strip_span(norm_text, m_date.start(), m_date.end()),
            int(target_start.timestamp() * 1000),
            int(target_end.timestamp() * 1000) - 1,
            f"{_MONTH_ABBR[month]} {day}",
        )

    # 8. Standalone month name ("in november", "november")
    m_mon = _STANDALONE_MONTH_RE.search(norm_text)
    if m_mon:
        mon_tok = (m_mon.group(1) or m_mon.group(2) or "").lower()
        month = _MONTH_MAP.get(mon_tok)
        if month is not None:
            year = now_dt.year if month <= now_dt.month else now_dt.year - 1
            min_ms, max_ms = _month_bounds(year, month)
            return (
                _strip_span(norm_text, m_mon.start(), m_mon.end()),
                min_ms,
                max_ms,
                _MONTH_FULL[month],
            )

    return text, None, None, None


def _domain_display_label(domain_val: str) -> str:
    clean = (domain_val or "").strip().lower().lstrip("www.").rstrip(".")
    if not clean:
        return "Web"
    known_labels = {
        "myntra.com": "Myntra",
        "github.com": "GitHub",
        "youtube.com": "YouTube",
        "flipkart.com": "Flipkart",
        "ajio.com": "AJIO",
        "stackoverflow.com": "Stack Overflow",
        "chatgpt.com": "ChatGPT",
        "claude.ai": "Claude",
        "gemini.google.com": "Gemini",
    }
    if clean in known_labels:
        return known_labels[clean]
    head = clean.split(".")[0]
    return head.capitalize() if head else clean


def _build_merged_source_specs(
    known_apps: dict[str, str] | None,
    known_domains: dict[str, str] | None,
) -> list[_SourceHintSpec]:
    merged: dict[tuple[str, str], _SourceHintSpec] = {}
    for spec in _STATIC_SOURCE_SPECS:
        merged[(spec.kind, spec.token)] = spec

    if known_domains:
        for raw_tok, domain_val in known_domains.items():
            tok = raw_tok.strip().lower()
            val = domain_val.strip().lower()
            if not tok or not val:
                continue
            merged[("domain", tok)] = _SourceHintSpec(
                kind="domain",
                token=tok,
                value=val,
                label=_domain_display_label(val),
                preposition_or_solo=False,
            )

    if known_apps:
        for raw_tok, exe_val in known_apps.items():
            tok = raw_tok.strip().lower()
            val = exe_val.strip().lower()
            if not tok or not val:
                continue
            merged[("app", tok)] = _SourceHintSpec(
                kind="app",
                token=tok,
                value=val,
                label=app_display_name(val),
                preposition_or_solo=(tok in _AMBIGUOUS_STANDALONE_SOURCES),
            )

    specs = list(merged.values())
    specs.sort(key=lambda s: (len(s.token), s.kind == "domain"), reverse=True)
    return specs


def _extract_source_hint(
    text: str,
    *,
    dismissed: set[str],
    known_apps: dict[str, str] | None = None,
    known_domains: dict[str, str] | None = None,
) -> tuple[str, str | None, str | None, str | None]:
    """Extract at most one domain or app filter cue from ``text``."""
    specs = _build_merged_source_specs(known_apps, known_domains)

    # Pass 1: explicit preposition-prefixed cues ("on amazon", "in antigravity", "from github")
    for spec in specs:
        if spec.kind in dismissed:
            continue
        pat = re.compile(
            rf"\b(?:on|in|from|at|via|using|with)\s+(?:the\s+)?({re.escape(spec.token)})\b",
            re.IGNORECASE,
        )
        m = pat.search(text)
        if m:
            updated = _strip_span(text, m.start(), m.end())
            if spec.kind == "domain":
                return updated, None, spec.value, spec.label
            return updated, spec.value, None, spec.label

    # Pass 2: standalone domain/app cues
    for spec in specs:
        if spec.kind in dismissed:
            continue
        pat = re.compile(rf"\b({re.escape(spec.token)})\b", re.IGNORECASE)
        m = pat.search(text)
        if not m:
            continue
        updated = _strip_span(text, m.start(), m.end())
        if spec.preposition_or_solo and _strip_fts_stopwords(updated):
            continue
        if spec.kind == "domain":
            return updated, None, spec.value, spec.label
        return updated, spec.value, None, spec.label

    return text, None, None, None


def _strip_fts_stopwords(text: str) -> str:
    kept: list[str] = []
    for tok in text.split():
        norm = tok.strip(".,?!:;\"'()").lower()
        if norm and norm not in CONVERSATIONAL_STOPWORDS:
            kept.append(tok.strip(".,?!:;\"'()"))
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
    known_apps: dict[str, str] | None = None,
    known_domains: dict[str, str] | None = None,
) -> QueryPlan:
    """Compile a natural-language recall query into a deterministic ``QueryPlan`` (<1 ms)."""
    raw = " ".join((raw_query or "").split()).strip()
    if not raw:
        return QueryPlan(raw_query=raw_query or "")

    dismissed = {k.strip().lower() for k in (dismissed_filters or set()) if k and k.strip()}
    effective_now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    remaining = _normalize_contractions(raw)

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

    # Recency-ordered topic intent ("latest shirt", "last whatsapp message", "most recent amazon tab")
    sort_by: SortBy = "relevance"
    if "sort" not in dismissed:
        m_sort = _RECENCY_MODIFIER_RE.search(remaining)
        if m_sort:
            sort_by = "recency"
            remaining = _strip_span(remaining, m_sort.start(), m_sort.end())

    remaining, app_filter, domain_filter, source_label = _extract_source_hint(
        remaining,
        dismissed=dismissed,
        known_apps=known_apps,
        known_domains=known_domains,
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
    if sort_by == "recency":
        active_pills.append(FilterPill(key="sort", label="Newest first"))

    return QueryPlan(
        raw_query=raw_query,
        min_captured_at_ms=min_ms,
        max_captured_at_ms=max_ms,
        time_label=time_label,
        app_filter=app_filter,
        domain_filter=domain_filter,
        source_label=source_label,
        browser_hint=browser_hint,
        sort_by=sort_by,
        temporal_relation=None,
        fts_query=fts_query,
        vector_query=vector_query,
        active_pills=active_pills,
    )


_AI_QUERY_REFINE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "topic": {"type": ["string", "null"]},
        "time_hint": {"type": ["string", "null"]},
        "source_hint": {"type": ["string", "null"]},
    },
    "required": ["topic", "time_hint", "source_hint"],
    "additionalProperties": False,
}


def build_refined_query_string(refined: dict[str, str | None] | None) -> str:
    """Format a structured AI refinement dict into a clean query string for ``parse_query_plan``."""
    if not refined:
        return ""
    parts: list[str] = []
    topic = (refined.get("topic") or "").strip()
    source_hint = (refined.get("source_hint") or "").strip()
    time_hint = (refined.get("time_hint") or "").strip()
    if topic:
        parts.append(topic)
    if source_hint:
        parts.append(f"on {source_hint}")
    if time_hint:
        parts.append(time_hint)
    return " ".join(parts).strip()


def refine_query_with_local_ai(
    raw_query: str,
    known_apps: dict[str, str] | Sequence[str] | None = None,
    known_domains: dict[str, str] | Sequence[str] | None = None,
    *,
    config: VLMConfig | None = None,
    ollama_module: Any = None,
) -> dict[str, str | None] | None:
    """Optional zero-hit query refiner via local Ollama ``summary_model`` (never run on keystrokes)."""
    cleaned = " ".join((raw_query or "").split()).strip()
    if not cleaned:
        return None

    cfg = config if config is not None else load_config().vlm
    model = cfg.resolved_summary_model
    if not model:
        return None

    try:
        ollama = ollama_module if ollama_module is not None else __import__("ollama")
    except Exception:
        return None

    from ghosttrace.extractors.vlm_runner import _call_ollama_chat, _extract_message_content

    apps_list = sorted(set(known_apps.values() if isinstance(known_apps, dict) else (known_apps or [])))[:16]
    doms_list = sorted(set(known_domains.values() if isinstance(known_domains, dict) else (known_domains or [])))[:16]

    prompt = (
        "Extract the core search intent from this user recall query into JSON.\n"
        f"Known apps: {', '.join(apps_list) if apps_list else 'none'}\n"
        f"Known websites: {', '.join(doms_list) if doms_list else 'none'}\n"
        "Return JSON with keys: topic (concise search keywords or null), "
        "time_hint (standard time phrase like 'today', 'yesterday', 'last 30 min', '2 days ago', or null), "
        "source_hint (matching app/website name or null).\n"
        f"Query: {cleaned}"
    )

    try:
        response = _call_ollama_chat(
            ollama,
            model=model,
            messages=[{"role": "user", "content": prompt}],
            format=_AI_QUERY_REFINE_SCHEMA,
            options={"temperature": 0.0, "num_predict": 96},
            timeout_sec=min(10.0, float(cfg.vlm_timeout_sec)),
        )
        content = _extract_message_content(response).strip()
        if not content:
            return None
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            return None
        return {
            "topic": str(parsed["topic"]).strip() if parsed.get("topic") else None,
            "time_hint": str(parsed["time_hint"]).strip() if parsed.get("time_hint") else None,
            "source_hint": str(parsed["source_hint"]).strip() if parsed.get("source_hint") else None,
        }
    except Exception:
        return None
