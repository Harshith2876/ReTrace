"""Global cross-app timeline queries and relational temporal query parsing."""

from __future__ import annotations

import re
import sqlite3
import time
from datetime import datetime, timedelta
from typing import Literal, Sequence

from pydantic import BaseModel

from ghosttrace.schemas import CaptureRecord
from ghosttrace.storage.db import CursorPage, list_timeline_cursor

TemporalRelation = Literal["after", "before", "around"]
TEMPORAL_WINDOW_TIERS: tuple[int, ...] = (30, 120, 1440)

_FRIENDLY_APP_NAMES: dict[str, str] = {
    "chrome.exe": "Chrome",
    "msedge.exe": "Edge",
    "brave.exe": "Brave",
    "firefox.exe": "Firefox",
    "opera.exe": "Opera",
    "code.exe": "VS Code",
    "devenv.exe": "Visual Studio",
    "pycharm64.exe": "PyCharm",
    "windowsterminal.exe": "Terminal",
    "powershell.exe": "PowerShell",
    "pwsh.exe": "PowerShell",
    "cmd.exe": "Command Prompt",
    "explorer.exe": "Explorer",
    "acrobat.exe": "Acrobat",
    "acrord32.exe": "Acrobat Reader",
    "powerpnt.exe": "PowerPoint",
    "winword.exe": "Word",
    "excel.exe": "Excel",
    "notepad.exe": "Notepad",
    "notepad++.exe": "Notepad++",
    "slack.exe": "Slack",
    "discord.exe": "Discord",
    "teams.exe": "Teams",
    "ms-teams.exe": "Teams",
    "spotify.exe": "Spotify",
    "vlc.exe": "VLC",
    "figma.exe": "Figma",
    "obsidian.exe": "Obsidian",
    "notion.exe": "Notion",
}

_BROWSER_TITLE_SUFFIX_RE = re.compile(
    r"\s*[-–—]\s*(?:Google Chrome|Microsoft Edge|Brave|Mozilla Firefox|Opera)\s*$",
    re.IGNORECASE,
)

_NON_SHELL_SQL = (
    "AND LOWER(TRIM(window_title)) NOT IN ('program manager', 'task switching') "
    "AND NOT (LOWER(TRIM(app_name)) = 'explorer.exe' AND TRIM(window_title) = '')"
)

_TEMPORAL_SPLIT_RE = re.compile(
    r"^(?P<target>.+?)\s+(?P<kw>right\s+after|just\s+after|after|following|right\s+before|just\s+before|before|prior\s+to|around|near|during|while)\s+(?P<reference>.+?)$",
    re.IGNORECASE,
)
_TEMPORAL_REFERENCE_ONLY_RE = re.compile(
    r"^(?P<kw>right\s+after|just\s+after|after|following|right\s+before|just\s+before|before|prior\s+to|around|near|during|while)\s+(?P<reference>.+?)$",
    re.IGNORECASE,
)

_FILLER_PREFIXES_RE = re.compile(
    r"^(?:what\s+(?:was|were)\s+(?:that|the)|what\s+did\s+i\s+(?:see|do|open|view|run)|"
    r"show\s+me|find\s+me|find|get\s+me|get|search\s+for|search|open|the)\s+",
    re.IGNORECASE,
)
_FILLER_VERBS_RE = re.compile(
    r"^(?:playing|watching|opening|viewing|looking\s+at|listening\s+to|reading|using|editing|running|browsing)\s+",
    re.IGNORECASE,
)

_NON_TEMPORAL_PHRASES = frozenset({"after effects", "before and after"})

_CONVERSATIONAL_STOPWORDS = frozenset(
    {
        "all",
        "the",
        "i",
        "browsed",
        "viewed",
        "opened",
        "saw",
        "show",
        "me",
        "find",
        "in",
        "from",
        "during",
        "my",
    }
)

_RELATIVE_TIME_WINDOW_RE = re.compile(
    r"\b(?:(?:in|over|from|during)\s+the\s+)?(?:last|past)\s+(\d+)\s+"
    r"(seconds?|secs?|minutes?|mins?|min|hours?|hrs?|hr|days?)\b",
    re.IGNORECASE,
)
_THIS_MORNING_RE = re.compile(r"\b(?:from\s+|in\s+|during\s+)?this\s+morning\b", re.IGNORECASE)
_YESTERDAY_RE = re.compile(r"\b(?:from\s+|on\s+)?yesterday\b", re.IGNORECASE)
_TODAY_RE = re.compile(r"\b(?:from\s+|for\s+)?today\b", re.IGNORECASE)


class TimelineItem(BaseModel):
    """Single capture entry in a global cross-app chronological strip."""

    capture_id: str
    app_name: str
    friendly_app: str
    window_title: str
    captured_at_ms: int
    source_uri: str | None = None
    snippet: str = ""
    relative_delta: str = "0s"

    def chip_label(self, max_app_chars: int = 10) -> str:
        app_short = self.friendly_app[:max_app_chars]
        return f"{self.relative_delta} {app_short}"


class TimelineWindow(BaseModel):
    """Chronological global timeline window centered on ``current``."""

    before: list[TimelineItem]
    current: TimelineItem
    after: list[TimelineItem]


class TemporalOccurrence(BaseModel):
    """Distinct clustered episode of a reference event across the timeline."""

    occurrence_id: str
    capture_id: str
    start_ms: int
    end_ms: int
    anchor_ms: int
    time_label: str
    date_label: str = ""
    clock_label: str = ""
    app_name: str = ""
    friendly_app: str = ""
    window_title: str = ""


class TemporalReferenceInfo(BaseModel):
    """Reference capture metadata attached to relational temporal search hits."""

    reference_capture_id: str
    reference_label: str
    short_label: str = ""
    reference_title: str
    reference_app: str
    reference_friendly_app: str
    reference_captured_at_ms: int
    reference_time_label: str
    relation: TemporalRelation
    relative_delta: str
    unsigned_delta: str = ""
    window_minutes: int | None = None
    is_targeted: bool = False
    occurrence_id: str | None = None
    occurrence_label: str | None = None

    @property
    def anchor_capture_id(self) -> str:
        return self.reference_capture_id

    @property
    def anchor_title(self) -> str:
        return self.reference_title

    @property
    def anchor_app(self) -> str:
        return self.reference_app

    @property
    def anchor_friendly_app(self) -> str:
        return self.reference_friendly_app

    @property
    def anchor_captured_at_ms(self) -> int:
        return self.reference_captured_at_ms

    @property
    def anchor_time_label(self) -> str:
        return self.reference_time_label

    def offset_pill_label(self) -> str:
        delta_val = self.unsigned_delta or self.relative_delta.lstrip("+-") or "0s"
        if self.relation == "around":
            if self.relative_delta.startswith("-"):
                dir_word = "before"
            elif self.relative_delta.startswith("+"):
                dir_word = "after"
            else:
                dir_word = "around"
        else:
            dir_word = self.relation
        return f"{delta_val} {dir_word} {self.reference_label}"

    def summary_label(self) -> str:
        return self.offset_pill_label()

    def banner_text(self, *, occurrence_count: int = 1, active_occurrence_id: str | None = None) -> str:
        if occurrence_count > 1 and active_occurrence_id is None:
            base = f'Showing results {self.relation} "{self.reference_label}" • {occurrence_count} episodes'
        else:
            time_part = self.occurrence_label or self.reference_time_label
            base = f'Showing results {self.relation} "{self.reference_label}" • {time_part}'
        if self.window_minutes is not None and (self.is_targeted or (occurrence_count > 1 and active_occurrence_id is None)):
            base += f" • within {format_window_label(self.window_minutes)}"
        return base

    def section_header_text(self) -> str:
        """Compact uppercase divider text for multi-occurrence Spotlight feed."""
        if self.occurrence_label and "•" in self.occurrence_label:
            date_part, clock_part = [p.strip() for p in self.occurrence_label.split("•", 1)]
            return f'{date_part.upper()} • {self.relation.upper()} "{self.reference_label.upper()}" ({clock_part})'
        return f'{self.relation.upper()} "{self.reference_label.upper()}" ({self.reference_time_label})'

    def cli_section_header_text(self) -> str:
        """Human-readable CLI episode header."""
        lbl = self.occurrence_label or self.reference_time_label
        return f'=== {lbl} — {self.relation.capitalize()} "{self.reference_label}" ==='

    def jump_button_text(self) -> str:
        target = self.short_label or self.reference_label
        return f"Jump to {target}"
        return f"Jump to {target}"


TemporalAnchorInfo = TemporalReferenceInfo


class ParsedTemporalQuery(BaseModel):
    """Structured representation of a relational temporal query."""

    relation: TemporalRelation
    target_query: str
    reference_query: str
    reference_label: str = ""
    raw_query: str

    @property
    def anchor_query(self) -> str:
        return self.reference_query


class AroundCursorPage(BaseModel):
    """Bidirectional outward cursor page for pure ``around <event>`` queries."""

    items: list[CaptureRecord]
    next_before_ms: int | None = None
    next_before_id: str | None = None
    next_after_ms: int | None = None
    next_after_id: str | None = None
    before_exhausted: bool = False
    after_exhausted: bool = False
    has_more: bool = False


def friendly_app_label(app_name: str) -> str:
    """Convert an executable name like ``'code.exe'`` into a clean label like ``'VS Code'``."""
    cleaned = (app_name or "").strip()
    if not cleaned:
        return "Unknown"
    lower = cleaned.lower()
    if lower in _FRIENDLY_APP_NAMES:
        return _FRIENDLY_APP_NAMES[lower]
    stem = cleaned[:-4] if lower.endswith(".exe") else cleaned
    return stem.replace("_", " ").replace("-", " ").title() if stem else "Unknown"


def clean_timeline_title(window_title: str, app_name: str = "") -> str:
    """Strip noisy browser suffixes for concise timeline display."""
    cleaned = _BROWSER_TITLE_SUFFIX_RE.sub("", (window_title or "").strip()).strip()
    return cleaned or friendly_app_label(app_name)


def format_relative_delta(delta_ms: int) -> str:
    """Format signed millisecond delta into compact human labels (``-45s``, ``+2m``, ``+1h 5m``)."""
    if delta_ms == 0:
        return "0s"
    sign = "+" if delta_ms > 0 else "-"
    return f"{sign}{format_unsigned_delta(delta_ms)}"


def format_unsigned_delta(delta_ms: int) -> str:
    """Format unsigned millisecond delta into human labels (``30s``, ``45m``, ``1h 12m``)."""
    total_seconds = abs(delta_ms) // 1000
    if total_seconds == 0:
        return "0s"
    if total_seconds < 60:
        return f"{total_seconds}s"
    total_minutes = total_seconds // 60
    if total_minutes < 60:
        return f"{total_minutes}m"
    hours = total_minutes // 60
    rem_minutes = total_minutes % 60
    if rem_minutes == 0:
        return f"{hours}h"
    return f"{hours}h {rem_minutes}m"


def next_temporal_window_minutes(window_minutes: int) -> int | None:
    """Return the next explicit window tier (30 -> 120 -> 1440 -> None)."""
    if window_minutes < 120:
        return 120
    if window_minutes < 1440:
        return 1440
    return None


def format_window_label(window_minutes: int) -> str:
    """Format temporal window minutes cleanly (``30m``, ``2h``, ``24h``)."""
    if window_minutes >= 60 and window_minutes % 60 == 0:
        return f"{window_minutes // 60}h"
    return f"{window_minutes}m"


def truncate_label(text: str, max_chars: int = 30) -> str:
    """Collapse whitespace and truncate cleanly at word boundaries."""
    collapsed = " ".join((text or "").split()).strip()
    if len(collapsed) <= max_chars:
        return collapsed
    cutoff = collapsed.rfind(" ", 0, max_chars - 3)
    if cutoff <= 0:
        cutoff = max_chars - 3
    return collapsed[:cutoff].rstrip(" ,;:-|") + "..."


def _smart_title_case(text: str) -> str:
    words = [w for w in text.split() if w]
    formatted: list[str] = []
    for word in words:
        if any(ch.isupper() for ch in word):
            formatted.append(word)
        else:
            formatted.append(word.capitalize())
    return " ".join(formatted)


def format_reference_label(
    phrase: str,
    fallback_title: str = "",
    fallback_app: str = "",
    *,
    max_chars: int = 30,
) -> str:
    """Build a clean, title-cased reference label from the user's searched phrase."""
    cleaned = _clean_temporal_clause(phrase)
    cleaned = re.sub(r"\s+(?:song|track)$", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned:
        fallback = clean_timeline_title(fallback_title, fallback_app)
        return truncate_label(fallback, max_chars=max_chars)
    return truncate_label(_smart_title_case(cleaned), max_chars=max_chars)


def format_short_reference_label(reference_label: str, max_chars: int = 24) -> str:
    """Return a concise label for the banner jump button."""
    return truncate_label(reference_label, max_chars=max_chars)


_SHORT_MONTH_ABBR = (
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


def format_short_clock(ts_ms: int) -> str:
    """Format epoch milliseconds into a compact local clock string like ``'7:31 PM'``."""
    dt = datetime.fromtimestamp(ts_ms / 1000.0)
    hour_12 = dt.strftime("%I").lstrip("0") or "12"
    return f"{hour_12}:{dt.strftime('%M %p')}"


def format_occurrence_time_label(ts_ms: int) -> tuple[str, str, str]:
    """Return ``(time_label, date_label, clock_label)`` like ``('Nov 30 • 7:30 PM', 'Nov 30', '7:30 PM')``."""
    dt = datetime.fromtimestamp(ts_ms / 1000.0)
    date_label = f"{_SHORT_MONTH_ABBR[dt.month]} {dt.day}"
    clock_label = format_short_clock(ts_ms)
    return f"{date_label} • {clock_label}", date_label, clock_label


def cluster_reference_occurrences(
    ref_hits: Sequence[tuple[CaptureRecord, float]],
    *,
    relation: TemporalRelation,
    episode_gap_minutes: int = 20,
    max_occurrences: int = 5,
) -> list[TemporalOccurrence]:
    """Cluster nearby matching reference captures into distinct episodes ordered newest-first."""
    if not ref_hits:
        return []

    gap_ms = max(1, int(episode_gap_minutes)) * 60_000
    chronological = sorted(ref_hits, key=lambda item: (item[0].captured_at_ms, item[0].capture_id))

    clusters: list[list[tuple[CaptureRecord, float]]] = []
    for cap, score in chronological:
        if not clusters or (cap.captured_at_ms - clusters[-1][-1][0].captured_at_ms) > gap_ms:
            clusters.append([(cap, score)])
        else:
            clusters[-1].append((cap, score))

    occurrences: list[TemporalOccurrence] = []
    for cluster in clusters:
        start_ms = cluster[0][0].captured_at_ms
        end_ms = cluster[-1][0].captured_at_ms
        best_cap, _best_score = max(cluster, key=lambda item: (item[1], item[0].captured_at_ms))

        if relation == "before":
            boundary_cap = cluster[0][0]
            boundary_ms = start_ms
        elif relation == "after":
            boundary_cap = cluster[-1][0]
            boundary_ms = end_ms
        else:
            boundary_cap = best_cap
            boundary_ms = best_cap.captured_at_ms

        time_label, date_label, clock_label = format_occurrence_time_label(boundary_ms)
        occurrences.append(
            TemporalOccurrence(
                occurrence_id=boundary_cap.capture_id,
                capture_id=boundary_cap.capture_id,
                start_ms=start_ms,
                end_ms=end_ms,
                anchor_ms=boundary_ms,
                time_label=time_label,
                date_label=date_label,
                clock_label=clock_label,
                app_name=boundary_cap.app_name,
                friendly_app=friendly_app_label(boundary_cap.app_name),
                window_title=clean_timeline_title(boundary_cap.window_title, boundary_cap.app_name),
            )
        )

    occurrences.sort(key=lambda occ: (occ.anchor_ms, occ.capture_id), reverse=True)
    return occurrences[: max(1, int(max_occurrences))]


def _clean_temporal_clause(clause: str) -> str:
    cleaned = " ".join((clause or "").split()).strip(" ?.,!")
    changed = True
    while changed and cleaned:
        changed = False
        for pattern in (_FILLER_PREFIXES_RE, _FILLER_VERBS_RE):
            updated = pattern.sub("", cleaned).strip()
            if updated != cleaned:
                cleaned = updated
                changed = True
    return cleaned


def _keyword_to_relation(keyword: str) -> TemporalRelation:
    kw = " ".join(keyword.lower().split())
    if kw in {"right after", "just after", "after", "following"}:
        return "after"
    if kw in {"right before", "just before", "before", "prior to"}:
        return "before"
    return "around"


def parse_temporal_query(query: str) -> ParsedTemporalQuery | None:
    """Parse relational temporal queries like ``'terminal output after playing barbaad song'``."""
    raw = " ".join((query or "").split()).strip()
    if not raw:
        return None
    if raw.lower() in _NON_TEMPORAL_PHRASES:
        return None

    m_split = _TEMPORAL_SPLIT_RE.match(raw)
    if m_split:
        relation = _keyword_to_relation(m_split.group("kw"))
        target_clean = _clean_temporal_clause(m_split.group("target"))
        ref_clean = _clean_temporal_clause(m_split.group("reference"))
        if ref_clean:
            return ParsedTemporalQuery(
                relation=relation,
                target_query=target_clean,
                reference_query=ref_clean,
                reference_label=format_reference_label(ref_clean),
                raw_query=raw,
            )

    m_ref = _TEMPORAL_REFERENCE_ONLY_RE.match(raw)
    if m_ref:
        relation = _keyword_to_relation(m_ref.group("kw"))
        ref_clean = _clean_temporal_clause(m_ref.group("reference"))
        if ref_clean:
            return ParsedTemporalQuery(
                relation=relation,
                target_query="",
                reference_query=ref_clean,
                reference_label=format_reference_label(ref_clean),
                raw_query=raw,
            )

    return None


def extract_time_filter(
    query: str,
    now_ms: int | None = None,
) -> tuple[str, int | None, int | None]:
    """Parse natural-language time windows and strip conversational stopwords.

    Returns ``(cleaned_query, min_captured_at_ms, max_captured_at_ms)``.
    """
    from ghosttrace.recall.query_parser import parse_query_plan

    plan = parse_query_plan(query, now_ms=now_ms)
    return plan.fts_query, plan.min_captured_at_ms, plan.max_captured_at_ms


def list_around_cursor_page(
    conn: sqlite3.Connection,
    *,
    ref_ms: int,
    ref_id: str,
    app_name: str | None = None,
    before_cursor_ms: int | None = None,
    before_cursor_id: str | None = None,
    after_cursor_ms: int | None = None,
    after_cursor_id: str | None = None,
    before_exhausted: bool = False,
    after_exhausted: bool = False,
    limit: int = 10,
    collapse_consecutive: bool = True,
) -> AroundCursorPage:
    """Step outward from ``(ref_ms, ref_id)`` by ``abs(captured_at_ms - ref_ms)`` in bounded batches."""
    if limit <= 0:
        return AroundCursorPage(
            items=[],
            next_before_ms=before_cursor_ms,
            next_before_id=before_cursor_id,
            next_after_ms=after_cursor_ms,
            next_after_id=after_cursor_id,
            before_exhausted=before_exhausted,
            after_exhausted=after_exhausted,
            has_more=False,
        )

    b_ms = ref_ms if before_cursor_ms is None else before_cursor_ms
    b_id = ref_id if before_cursor_id is None else before_cursor_id
    a_ms = ref_ms if after_cursor_ms is None else after_cursor_ms
    a_id = ref_id if after_cursor_id is None else after_cursor_id

    before_page = (
        CursorPage(items=[], has_more=False)
        if before_exhausted
        else list_timeline_cursor(
            conn,
            app_name=app_name,
            cursor_ms=b_ms,
            cursor_id=b_id,
            direction="before",
            limit=limit,
            collapse_consecutive=collapse_consecutive,
        )
    )
    after_page = (
        CursorPage(items=[], has_more=False)
        if after_exhausted
        else list_timeline_cursor(
            conn,
            app_name=app_name,
            cursor_ms=a_ms,
            cursor_id=a_id,
            direction="after",
            limit=limit,
            collapse_consecutive=collapse_consecutive,
        )
    )

    b_items = before_page.items
    a_items = after_page.items
    bi = 0
    ai = 0
    selected: list[CaptureRecord] = []
    next_b_ms, next_b_id = b_ms, b_id
    next_a_ms, next_a_id = a_ms, a_id

    while len(selected) < limit and (bi < len(b_items) or ai < len(a_items)):
        pick_before: bool
        if bi < len(b_items) and ai < len(a_items):
            db = abs(b_items[bi].captured_at_ms - ref_ms)
            da = abs(a_items[ai].captured_at_ms - ref_ms)
            pick_before = db <= da
        elif bi < len(b_items):
            pick_before = True
        else:
            pick_before = False

        if pick_before:
            item = b_items[bi]
            bi += 1
            selected.append(item)
            next_b_ms, next_b_id = item.captured_at_ms, item.capture_id
        else:
            item = a_items[ai]
            ai += 1
            selected.append(item)
            next_a_ms, next_a_id = item.captured_at_ms, item.capture_id

    new_before_exhausted = before_exhausted or (bi >= len(b_items) and not before_page.has_more)
    new_after_exhausted = after_exhausted or (ai >= len(a_items) and not after_page.has_more)
    has_more = (not new_before_exhausted) or (not new_after_exhausted)

    return AroundCursorPage(
        items=selected,
        next_before_ms=next_b_ms,
        next_before_id=next_b_id,
        next_after_ms=next_a_ms,
        next_after_id=next_a_id,
        before_exhausted=new_before_exhausted,
        after_exhausted=new_after_exhausted,
        has_more=has_more,
    )


def compute_app_cue_boost(query: str, app_name: str, window_title: str = "") -> float:
    """Return a lightweight relevance boost when query terms match app-type cues."""
    q_lower = (query or "").lower()
    app_lower = (app_name or "").strip().lower()
    title_lower = (window_title or "").lower()
    boost = 0.0

    if any(tok in q_lower for tok in ("terminal", "console", "powershell", "cmd", "shell", "cli")):
        if app_lower in {"code.exe", "windowsterminal.exe", "powershell.exe", "pwsh.exe", "cmd.exe"}:
            boost += 0.012
        elif "terminal" in title_lower or "powershell" in title_lower:
            boost += 0.008

    if any(tok in q_lower for tok in ("song", "music", "track", "audio", "spotify", "playing")):
        if app_lower in {"spotify.exe", "vlc.exe", "applemusic.exe"}:
            boost += 0.012

    if any(tok in q_lower for tok in ("code", "editor", "vscode", "repo", "github")):
        if app_lower in {"code.exe", "cursor.exe", "vscodium.exe"} or "github" in title_lower:
            boost += 0.008

    if any(tok in q_lower for tok in ("browser", "tab", "webpage", "website", "site", "url")):
        if app_lower in {"chrome.exe", "msedge.exe", "brave.exe", "firefox.exe", "opera.exe"}:
            boost += 0.006

    return boost


def _fetch_snippets_for_captures(
    conn: sqlite3.Connection,
    capture_ids: list[str],
) -> dict[str, str]:
    if not capture_ids:
        return {}
    placeholders = ",".join("?" for _ in capture_ids)
    rows = conn.execute(
        f"""
        SELECT capture_id, content_text
        FROM chunks
        WHERE capture_id IN ({placeholders})
        AND chunk_type NOT IN ('topic', 'open_tabs')
        ORDER BY chunk_index ASC
        """,
        capture_ids,
    ).fetchall()
    snippets: dict[str, str] = {}
    for row in rows:
        cid = row["capture_id"]
        if cid not in snippets and row["content_text"]:
            collapsed = " ".join(str(row["content_text"]).split()).strip()
            if len(collapsed) > 120:
                collapsed = collapsed[:117].rstrip() + "..."
            snippets[cid] = collapsed
    return snippets


def _row_dedup_signature(row: sqlite3.Row) -> tuple[str, str, str]:
    app = str(row["app_name"] or "").strip().lower()
    title = clean_timeline_title(str(row["window_title"] or ""), app).lower()
    uri = str(row["source_uri"] or "").strip().lower()
    return (app, title, uri)


def get_global_timeline_window(
    conn: sqlite3.Connection,
    capture_id: str,
    before: int = 3,
    after: int = 3,
) -> TimelineWindow | None:
    """Return global cross-app ``TimelineWindow`` centered on ``capture_id``."""
    cur_row = conn.execute(
        f"""
        SELECT rowid, *
        FROM captures
        WHERE capture_id = ? AND is_deleted = 0
        {_NON_SHELL_SQL}
        """,
        (capture_id,),
    ).fetchone()
    if cur_row is None:
        return None

    cur_ts = int(cur_row["captured_at_ms"])
    cur_rowid = int(cur_row["rowid"])
    cur_sig = _row_dedup_signature(cur_row)

    before_limit = max(30, before * 10)
    before_rows = conn.execute(
        f"""
        SELECT rowid, *
        FROM captures
        WHERE is_deleted = 0
        AND (captured_at_ms < ? OR (captured_at_ms = ? AND rowid < ?))
        {_NON_SHELL_SQL}
        ORDER BY captured_at_ms DESC, rowid DESC
        LIMIT ?
        """,
        (cur_ts, cur_ts, cur_rowid, before_limit),
    ).fetchall()

    selected_before: list[sqlite3.Row] = []
    last_sig = cur_sig
    for row in before_rows:
        sig = _row_dedup_signature(row)
        if sig == last_sig:
            continue
        selected_before.append(row)
        last_sig = sig
        if len(selected_before) >= before:
            break
    selected_before.reverse()

    after_limit = max(30, after * 10)
    after_rows = conn.execute(
        f"""
        SELECT rowid, *
        FROM captures
        WHERE is_deleted = 0
        AND (captured_at_ms > ? OR (captured_at_ms = ? AND rowid > ?))
        {_NON_SHELL_SQL}
        ORDER BY captured_at_ms ASC, rowid ASC
        LIMIT ?
        """,
        (cur_ts, cur_ts, cur_rowid, after_limit),
    ).fetchall()

    selected_after: list[sqlite3.Row] = []
    last_sig = cur_sig
    for row in after_rows:
        sig = _row_dedup_signature(row)
        if sig == last_sig:
            continue
        selected_after.append(row)
        last_sig = sig
        if len(selected_after) >= after:
            break

    all_ids = [
        str(r["capture_id"])
        for r in (*selected_before, cur_row, *selected_after)
    ]
    snippets = _fetch_snippets_for_captures(conn, all_ids)

    def _to_item(r: sqlite3.Row) -> TimelineItem:
        cid = str(r["capture_id"])
        app = str(r["app_name"])
        ts = int(r["captured_at_ms"])
        title = clean_timeline_title(str(r["window_title"]), app)
        return TimelineItem(
            capture_id=cid,
            app_name=app,
            friendly_app=friendly_app_label(app),
            window_title=title,
            captured_at_ms=ts,
            source_uri=r["source_uri"],
            snippet=snippets.get(cid, title),
            relative_delta=format_relative_delta(ts - cur_ts),
        )

    return TimelineWindow(
        before=[_to_item(r) for r in selected_before],
        current=_to_item(cur_row),
        after=[_to_item(r) for r in selected_after],
    )
