"""Global cross-app timeline queries and relational temporal query parsing."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from typing import Literal

from pydantic import BaseModel

TemporalRelation = Literal["after", "before", "around"]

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
    r"^(?P<target>.+?)\s+(?P<kw>right\s+after|just\s+after|after|following|right\s+before|just\s+before|before|prior\s+to|around|near|during|while)\s+(?P<anchor>.+?)$",
    re.IGNORECASE,
)
_TEMPORAL_ANCHOR_ONLY_RE = re.compile(
    r"^(?P<kw>right\s+after|just\s+after|after|following|right\s+before|just\s+before|before|prior\s+to|around|near|during|while)\s+(?P<anchor>.+?)$",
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


class TemporalAnchorInfo(BaseModel):
    """Anchor metadata attached to relational temporal search hits."""

    anchor_capture_id: str
    anchor_title: str
    anchor_app: str
    anchor_friendly_app: str
    anchor_captured_at_ms: int
    anchor_time_label: str
    relation: TemporalRelation
    relative_delta: str

    def summary_label(self) -> str:
        return f"{self.relative_delta} {self.relation} {self.anchor_friendly_app}"


class ParsedTemporalQuery(BaseModel):
    """Structured representation of a relational temporal query."""

    relation: TemporalRelation
    target_query: str
    anchor_query: str
    raw_query: str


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
    total_seconds = abs(delta_ms) // 1000
    if total_seconds < 60:
        return f"{sign}{total_seconds}s"
    total_minutes = total_seconds // 60
    if total_minutes < 60:
        return f"{sign}{total_minutes}m"
    hours = total_minutes // 60
    rem_minutes = total_minutes % 60
    if rem_minutes == 0:
        return f"{sign}{hours}h"
    return f"{sign}{hours}h {rem_minutes}m"


def format_short_clock(ts_ms: int) -> str:
    """Format epoch milliseconds into a compact local clock string like ``'7:31 PM'``."""
    dt = datetime.fromtimestamp(ts_ms / 1000.0)
    hour_12 = dt.strftime("%I").lstrip("0") or "12"
    return f"{hour_12}:{dt.strftime('%M %p')}"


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
        anchor_clean = _clean_temporal_clause(m_split.group("anchor"))
        if anchor_clean:
            return ParsedTemporalQuery(
                relation=relation,
                target_query=target_clean,
                anchor_query=anchor_clean,
                raw_query=raw,
            )

    m_anchor = _TEMPORAL_ANCHOR_ONLY_RE.match(raw)
    if m_anchor:
        relation = _keyword_to_relation(m_anchor.group("kw"))
        anchor_clean = _clean_temporal_clause(m_anchor.group("anchor"))
        if anchor_clean:
            return ParsedTemporalQuery(
                relation=relation,
                target_query="",
                anchor_query=anchor_clean,
                raw_query=raw,
            )

    return None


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
