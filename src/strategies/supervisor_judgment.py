"""はやちゃん judgment feed (supervisor-criteria monitor).

The judgment itself is produced by the 「ドル円 監督基準モニター」 dashboard
(supervisor's 8-item criteria + technical timing analysis by はやちゃん).
This module only *consumes* that judgment so the realtime engine can act on
it within seconds instead of on an hourly check.

Sources (first configured wins):
  - JUDGMENT_FILE : JSON file refreshed by the hourly Muse check from the
                    dashboard's gethayachananalysis action.
  - JUDGMENT_URL  : HTTP(S) URL returning the same JSON shape.

JSON shape:
  {"judgment": "buy"|"sell"|"skip", "confidence": "高"|"中"|"低",
   "headline": str, "reasons": [str], "cautions": [str],
   "invalidation": [str], "updatedAt": ISO8601, "source": str}
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class Judgment:
    judgment: str = "skip"          # buy / sell / skip
    confidence: str = ""
    headline: str = ""
    reasons: list = field(default_factory=list)
    cautions: list = field(default_factory=list)
    invalidation: list = field(default_factory=list)
    updated_at: datetime | None = None
    source: str = ""
    raw: dict = field(default_factory=dict)

    @property
    def is_actionable(self) -> bool:
        return self.judgment in ("buy", "sell")

    def age_minutes(self, now: datetime | None = None) -> float | None:
        if self.updated_at is None:
            return None
        now = now or datetime.now(timezone.utc)
        return (now - self.updated_at).total_seconds() / 60.0

    def is_fresh(self, max_age_minutes: float,
                 now: datetime | None = None) -> bool:
        age = self.age_minutes(now)
        return age is not None and age <= max_age_minutes


def parse_judgment(payload: dict) -> Judgment:
    # Accept both the flat shape and {"analysis": {...}} from the dashboard.
    data = payload.get("analysis", payload) if isinstance(payload, dict) \
        else {}
    judgment = str(data.get("judgment", "skip")).lower()
    if judgment not in ("buy", "sell", "skip"):
        judgment = "skip"
    updated_raw = data.get("updatedAt") or data.get("updated_at")
    updated_at = None
    if updated_raw:
        try:
            updated_at = datetime.fromisoformat(
                str(updated_raw).replace("Z", "+00:00"))
            if updated_at.tzinfo is None:
                updated_at = updated_at.replace(tzinfo=timezone.utc)
        except ValueError:
            updated_at = None
    return Judgment(
        judgment=judgment,
        confidence=str(data.get("confidence", "")),
        headline=str(data.get("headline", "")),
        reasons=list(data.get("reasons", []) or []),
        cautions=list(data.get("cautions", []) or []),
        invalidation=list(data.get("invalidation", []) or []),
        updated_at=updated_at,
        source=str(data.get("source", "supervisor-monitor")),
        raw=data,
    )


class TeamJudgmentFeed:
    """AI-team judgment JSON file (third, paper-only strategy).

    Same shape as the はやちゃん judgment, but confidence may be a
    number (0-100) and the timestamp key is ``updated_at``. Written by
    scripts/team_analysis_request.py --parse from the AI team's board
    task result. A missing/unreadable file yields None (=> skip) with
    ``last_error`` set; staleness is judged by the engine.
    """

    def __init__(self, file_path: str = "") -> None:
        self.file_path = file_path or os.getenv("TEAM_JUDGMENT_FILE", "")
        self._feed = JudgmentFeed(file_path=self.file_path) \
            if self.file_path else None
        self.last_error: str = "" if self._feed else \
            "TEAM_JUDGMENT_FILE not set"

    def poll(self, force: bool = False) -> Judgment | None:
        if self._feed is None:
            return None
        judgment = self._feed.poll(force=force)
        self.last_error = self._feed.last_error
        return judgment


class JudgmentFeed:
    """Polls the judgment JSON from a file or URL, caching the last good one."""

    def __init__(self, file_path: str = "", url: str = "") -> None:
        self.file_path = file_path or os.getenv("JUDGMENT_FILE", "")
        self.url = url or os.getenv("JUDGMENT_URL", "")
        self._last: Judgment | None = None
        self._last_mtime: float = 0.0
        self.last_error: str = ""

    def poll(self, force: bool = False) -> Judgment | None:
        try:
            if self.file_path:
                path = Path(self.file_path).expanduser()
                mtime = path.stat().st_mtime
                if not force and self._last is not None \
                        and mtime == self._last_mtime:
                    return self._last
                payload = json.loads(path.read_text())
                self._last_mtime = mtime
            elif self.url:
                req = urllib.request.Request(self.url)
                with urllib.request.urlopen(req, timeout=15) as resp:
                    payload = json.loads(resp.read().decode())
            else:
                self.last_error = "JUDGMENT_FILE / JUDGMENT_URL not set"
                return self._last
            self._last = parse_judgment(payload)
            self.last_error = ""
        except Exception as exc:  # keep last good judgment, surface the error
            self.last_error = f"{type(exc).__name__}: {exc}"
        return self._last
