"""Realtime auto-trading engine: supervisor-monitor judgment -> Saxo.

Runs continuously (systemd service / `python main.py --realtime`):
  - polls the Saxo USD/JPY quote every few seconds,
  - polls はやちゃん's judgment (supervisor-criteria monitor) every 30s,
  - enters only on a fresh buy/sell judgment, always with a related
    stop-loss order and never a preset take-profit (owner instruction
    2026-12-20),
  - trails the stop in realtime (+30pips -> breakeven, +60 -> lock +30,
    then 30pips behind the best price; ratchet only),
  - closes on a judgment flip, and
  - serves a local realtime dashboard (price / judgment / position / stop /
    event log / kill switch).

Guards (same trial rules the owner approved for Saxo SIM):
  max 1 position, 1,000 units, stop 30pips, no-entry hours
  00:00-07:00 JST on live only (SIM may enter around the clock,
  owner instruction 2026-12-21; NO_ENTRY_START_HOUR /
  NO_ENTRY_END_HOUR override either way),
  no entry on a stale judgment (>90 min), daily loss limit 60pips,
  kill-switch file blocks new entries, duplicate-entry prevention via
  Saxo position/order read-back before every order.

Standard library only.
"""

from __future__ import annotations

import json
import math
import os
import re
import signal
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.ai_strategy import LegacyAIStrategy
from src.brokers.saxo_client import SaxoClient, SaxoError
from src.paper_portfolio import PaperPortfolio
from src.strategies.supervisor_judgment import (Judgment, JudgmentFeed,
                                              TeamJudgmentFeed)

JST = timezone(timedelta(hours=9))
PIP = 0.01  # USD/JPY 1 pip = 0.01 yen
CHART_POLL_SEC = 60  # H1 candle fetch throttle for the dashboard chart
CHART_CANDLES_FETCH = 200
CHART_CANDLES_SHOWN = 100
SUPERVISOR_POLL_SEC = 900  # D1 fetch throttle (supervisor technicals)
SUPERVISOR_CANDLES_FETCH = 260
D1_CHART_CANDLES_SHOWN = 100  # daily candles shown on the dashboard
AUTH_ERROR_BACKOFF_SEC = 60  # retry Saxo calls at most this often on 401
# Event guard (F11): "次は米雇用統計…まで13日" -> days-until = 13.
EVENT_DAYS_RE = re.compile(r"まで\s*(\d+)\s*日")


def _is_auth_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "401" in text or "403" in text or "unauthorized" in text \
        or "forbidden" in text


# -- chart technicals (pure python; no pandas in the engine path) ----------
def _sma(values: list[float], window: int) -> float | None:
    if len(values) < window:
        return None
    return sum(values[-window:]) / window


def _rsi14(closes: list[float]) -> float | None:
    """Wilder RSI(14); None until 15 closes. Flat series -> 50."""
    if len(closes) < 15:
        return None
    gains, losses = [], []
    for prev, cur in zip(closes, closes[1:]):
        delta = cur - prev
        gains.append(max(delta, 0.0))
        losses.append(max(-delta, 0.0))
    avg_gain = sum(gains[:14]) / 14
    avg_loss = sum(losses[:14]) / 14
    for gain, loss in zip(gains[14:], losses[14:]):
        avg_gain = (avg_gain * 13 + gain) / 14
        avg_loss = (avg_loss * 13 + loss) / 14
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    return 100 - 100 / (1 + avg_gain / avg_loss)


def _bollinger(closes: list[float], window: int = 20,
               k: float = 2.0) -> tuple[float | None, float | None]:
    """Bollinger bands with sample std (matches the pandas chart side)."""
    if len(closes) < window:
        return None, None
    sample = closes[-window:]
    mean = sum(sample) / window
    variance = sum((v - mean) ** 2 for v in sample) / (window - 1)
    std = math.sqrt(variance)
    return mean + k * std, mean - k * std


def _round3(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None


def _clean_candles(candles: list[dict]) -> list[dict]:
    clean = []
    for row in candles or []:
        try:
            o, h, low, c = (float(row["open"]), float(row["high"]),
                            float(row["low"]), float(row["close"]))
        except (KeyError, TypeError, ValueError):
            continue
        clean.append({"t": row.get("time"), "o": round(o, 3),
                      "h": round(h, 3), "l": round(low, 3),
                      "c": round(c, 3)})
    return clean


def compute_chart(candles: list[dict], now: datetime) -> dict:
    """Dashboard chart payload from Saxo H1 candles (oldest first)."""
    clean = _clean_candles(candles)
    closes = [row["c"] for row in clean]
    bb_upper, bb_lower = _bollinger(closes)
    last24 = clean[-24:]
    rsi = _rsi14(closes)
    return {
        "timeframe": "H1",
        "updated_at": now.isoformat(),
        "candles": clean[-CHART_CANDLES_SHOWN:],
        "indicators": {
            "sma20": _round3(_sma(closes, 20)),
            "sma50": _round3(_sma(closes, 50)),
            "sma200": _round3(_sma(closes, 200)),
            "rsi14": round(rsi, 1) if rsi is not None else None,
            "bb_upper": _round3(bb_upper),
            "bb_lower": _round3(bb_lower),
            "high_24h": max((r["h"] for r in last24), default=None),
            "low_24h": min((r["l"] for r in last24), default=None),
        },
    }


def compute_chart_d1(candles: list[dict], now: datetime) -> dict:
    """Dashboard D1 chart payload (はやちゃん supervisor timing chart).

    Same shape as compute_chart (H1) so the dashboard can render both
    with one component; candles are the Saxo daily bars already fetched
    for the supervisor technicals, oldest first.
    """
    clean = _clean_candles(candles)
    closes = [row["c"] for row in clean]
    bb_upper, bb_lower = _bollinger(closes)
    return {
        "timeframe": "D1",
        "source": "Saxo SIM daily candles (supervisor technicals fetch)",
        "updated_at": now.isoformat(),
        "candles": clean[-D1_CHART_CANDLES_SHOWN:],
        "indicators": {
            "sma20": _round3(_sma(closes, 20)),
            "sma50": _round3(_sma(closes, 50)),
            "sma200": _round3(_sma(closes, 200)),
            "bb_upper": _round3(bb_upper),
            "bb_lower": _round3(bb_lower),
        },
    }


def _empty_chart_d1() -> dict:
    return {"timeframe": "D1",
            "source": "Saxo SIM daily candles (supervisor technicals fetch)",
            "updated_at": None, "candles": [],
            "indicators": {"sma20": None, "sma50": None, "sma200": None,
                           "bb_upper": None, "bb_lower": None}}


def _empty_chart() -> dict:
    return {"timeframe": "H1", "updated_at": None, "candles": [],
            "indicators": {"sma20": None, "sma50": None, "sma200": None,
                           "rsi14": None, "bb_upper": None,
                           "bb_lower": None, "high_24h": None,
                           "low_24h": None}}


# -- supervisor (ユーちぇる監督) technicals, D1 ----------------------------
# Confirmed from his videos 2026-12-14: horizontal support/resistance and
# reversal candle form, no counter-trend against a weekly range breakout
# or Bollinger expansion, moving-average position.
def _bb_width_pct(closes: list[float]) -> float | None:
    upper, lower = _bollinger(closes)
    mean = _sma(closes, 20)
    if upper is None or not mean:
        return None
    return (upper - lower) / mean * 100


def _reversal_sign(clean: list[dict]) -> str | None:
    if not clean:
        return None
    last = clean[-1]
    if len(clean) >= 2:
        prev = clean[-2]
        if prev["c"] < prev["o"] and last["c"] > last["o"] \
                and last["o"] <= prev["c"] and last["c"] >= prev["o"]:
            return "bullish_engulfing"
        if prev["c"] > prev["o"] and last["c"] < last["o"] \
                and last["o"] >= prev["c"] and last["c"] <= prev["o"]:
            return "bearish_engulfing"
    candle_range = last["h"] - last["l"]
    if candle_range <= 0:
        return None
    body = abs(last["c"] - last["o"])
    upper_wick = last["h"] - max(last["o"], last["c"])
    lower_wick = min(last["o"], last["c"]) - last["l"]
    if lower_wick >= 2 * body and lower_wick >= 0.6 * candle_range \
            and upper_wick <= 0.2 * candle_range:
        return "pin_bar_bottom"
    if upper_wick >= 2 * body and upper_wick >= 0.6 * candle_range \
            and lower_wick <= 0.2 * candle_range:
        return "pin_bar_top"
    return None


def _ma_position(last_close: float | None,
                 smas: dict[str, float | None]) -> dict:
    flags: dict[str, str | None] = {}
    parts = []
    for name, value in smas.items():
        if last_close is None or value is None:
            flags[name] = None
            continue
        flags[name] = ("above" if last_close > value
                       else "below" if last_close < value else "at")
        parts.append(f"{name.upper()}"
                     f"{'上' if flags[name] == 'above' else '下' if flags[name] == 'below' else '同値'}")
    return {**flags, "summary": "・".join(parts)}


def compute_hayachan_technicals(candles: list[dict],
                                now: datetime) -> dict:
    """Supervisor-style D1 technicals from Saxo daily candles."""
    clean = _clean_candles(candles)
    closes = [row["c"] for row in clean]
    last_close = closes[-1] if closes else None
    smas = {"sma20": _sma(closes, 20), "sma50": _sma(closes, 50),
            "sma200": _sma(closes, 200)}
    bb_upper, bb_lower = _bollinger(closes)
    width = _bb_width_pct(closes)
    width_5d_ago = _bb_width_pct(closes[:-5]) if len(closes) > 5 else None
    last20 = clean[-20:]
    support = min((r["l"] for r in last20), default=None)
    resistance = max((r["h"] for r in last20), default=None)
    last5 = clean[-5:]
    week_high = max((r["h"] for r in last5), default=None)
    week_low = min((r["l"] for r in last5), default=None)
    prior20 = clean[-25:-5] if len(clean) >= 25 else clean[:-5]
    breakout = None
    if last_close is not None and prior20:
        if last_close > max(r["h"] for r in prior20):
            breakout = "up"
        elif last_close < min(r["l"] for r in prior20):
            breakout = "down"
    position_pct = None
    if last_close is not None and week_high is not None \
            and week_low is not None and week_high > week_low:
        position_pct = round(
            (last_close - week_low) / (week_high - week_low) * 100, 1)
    return {
        "timeframe": "D1",
        "updated_at": now.isoformat(),
        "sma20": _round3(smas["sma20"]),
        "sma50": _round3(smas["sma50"]),
        "sma200": _round3(smas["sma200"]),
        "ma_position": _ma_position(last_close, smas),
        "bb_upper": _round3(bb_upper),
        "bb_lower": _round3(bb_lower),
        "bb_width_pct": round(width, 2) if width is not None else None,
        "bb_expanding": (width > width_5d_ago
                         if width is not None and width_5d_ago is not None
                         else None),
        "support": support,
        "resistance": resistance,
        "dist_support_pips": (round((last_close - support) / PIP, 1)
                              if last_close is not None
                              and support is not None else None),
        "dist_resistance_pips": (round((resistance - last_close) / PIP, 1)
                                 if last_close is not None
                                 and resistance is not None else None),
        "weekly_range": {"high": week_high, "low": week_low,
                         "position_pct": position_pct,
                         "breakout": breakout},
        "reversal_sign": _reversal_sign(clean),
        "last_close": last_close,
    }


def _empty_hayachan_technicals() -> dict:
    return {"timeframe": "D1", "updated_at": None, "sma20": None,
            "sma50": None, "sma200": None,
            "ma_position": {"sma20": None, "sma50": None,
                            "sma200": None, "summary": ""},
            "bb_upper": None, "bb_lower": None, "bb_width_pct": None,
            "bb_expanding": None, "support": None, "resistance": None,
            "dist_support_pips": None, "dist_resistance_pips": None,
            "weekly_range": {"high": None, "low": None,
                             "position_pct": None, "breakout": None},
            "reversal_sign": None, "last_close": None}


def compute_ai_technicals(chart: dict) -> dict:
    """Technicals the Gemini chart analysis sees (H1 SMA/BB/RSI)."""
    ind = chart.get("indicators", {})
    result = {"timeframe": "H1",
              "updated_at": chart.get("updated_at"),
              "source": "Gemini chart analysis (H1 SMA/BB/RSI)",
              "sma20": ind.get("sma20"), "sma50": ind.get("sma50"),
              "sma200": ind.get("sma200"), "rsi14": ind.get("rsi14"),
              "bb_upper": ind.get("bb_upper"),
              "bb_lower": ind.get("bb_lower"),
              "high_24h": ind.get("high_24h"),
              "low_24h": ind.get("low_24h")}
    if chart.get("error"):
        result["error"] = chart["error"]
    return result


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


class SimTrader:
    """One strategy's real Saxo SIM position management.

    Identical rules for every strategy: USD/JPY, fixed quantity, market
    entry with a related stop (never a preset take-profit), trailing
    ratchet, flip-close, Saxo read-back as source of truth, pending-entry
    duplicate prevention, missing-stop repair, night/kill/daily-loss
    guards. State dict shape: {position, pending_entry, daily{...}}.
    """

    def __init__(self, client, name: str, state: dict, save,
                 event, instrument: str = "USD_JPY", quantity: int = 1000,
                 stop_pips: float = 30, trail_pips: float = 30,
                 daily_loss_limit_pips: float = 60,
                 no_entry_hours=(0, 7), kill_path: Path | None = None,
                 signal_label: str = "signal") -> None:
        self.client = client
        self.name = name
        self.state = state
        self._save = save
        self._event_fn = event
        self.instrument = instrument
        self.quantity = quantity
        self.stop_pips = stop_pips
        self.trail_pips = trail_pips
        self.daily_loss_limit_pips = daily_loss_limit_pips
        self.no_entry_hours = no_entry_hours  # tuple or callable -> tuple
        self.kill_path = kill_path
        self.signal_label = signal_label
        self.account_id = getattr(client, "account_id", None)
        self.block_reason = ""
        # F11: machine event guard, set by RealtimeEngine each tick
        # from criteria-state.json eventFlags ("" = no block).
        self.event_block: str = ""
        # F14: re-adopt interval for a vanished (unlisted) stop.
        self.stop_repair_retry_sec = _env_float("STOP_REPAIR_RETRY_SEC", 600)
        # F15: more than one open position on this instrument is out of
        # management scope; warn once and block new entries.
        self.multiple_positions = False
        self._multi_pos_warned = False
        # Cumulative comparison stats, persisted in the state file.
        # Backfill for state files written before these fields existed.
        try:
            state["cumulative_realized_pips"] = float(
                state.get("cumulative_realized_pips") or 0.0)
        except (TypeError, ValueError):
            state["cumulative_realized_pips"] = 0.0
        try:
            state["closed_trades"] = int(state.get("closed_trades") or 0)
        except (TypeError, ValueError):
            state["closed_trades"] = 0
        # Account balance cache (in memory only, refreshed <=1/300s).
        self._balance_cache: dict | None = None
        self._balance_fetched_at: datetime | None = None
        self._balance_attempt_at: datetime | None = None
        self._balance_error = ""
        # Per-trader error isolation: a failing account (e.g. expired
        # token -> HTTP 401) must never halt the other strategy, the
        # paper portfolios or status writing.
        self.error = ""
        self.last_error_at: datetime | None = None
        self._backoff_until: datetime | None = None

    def _event(self, kind: str, **fields) -> None:
        self._event_fn(kind, strategy=self.name, **fields)

    def _hours(self) -> tuple[int, int]:
        hours = self.no_entry_hours
        return hours() if callable(hours) else hours

    def daily(self) -> dict:
        today = datetime.now(JST).date().isoformat()
        if self.state["daily"].get("date") != today:
            self.state["daily"] = {"date": today, "realized_pips": 0.0}
        return self.state["daily"]

    def entry_block_reason(self, signal: str | None, fresh: bool,
                           market_open: bool,
                           now: datetime | None = None) -> str:
        now = now or datetime.now(JST)
        if self.kill_path is not None and self.kill_path.exists():
            return "kill switch ON"
        if self.event_block:
            return self.event_block
        if self.multiple_positions:
            return "multiple positions on instrument"
        if not market_open:
            return "market closed"
        start, end = self._hours()
        if start <= now.hour < end:
            return f"no-entry hours ({start}:00-{end}:00 JST)"
        if signal is None:
            return f"no {self.signal_label} yet"
        if signal not in ("buy", "sell"):
            return f"{self.signal_label} is skip"
        if not fresh:
            return f"{self.signal_label} stale"
        if self.daily()["realized_pips"] <= -self.daily_loss_limit_pips:
            return "daily loss limit reached"
        return ""

    def trailing_stop_candidate(self, position: dict,
                                price: float) -> float | None:
        """New stop price if the ratchet should move, else None.

        +trail pips unrealized starts the ratchet (stop ~breakeven),
        then the stop follows trail pips behind the best price;
        favorable direction only.
        """
        entry, direction = position["entry_price"], position["direction"]
        best = position.get("best_price", entry)
        # Trigger on the BEST unrealized, not the current price: after
        # a stop repair reset the stop, price may already have fallen
        # back below +trail pips while best-30pips is still below
        # price and must be restored (2026-12-26). Candidate must stay
        # on the safe side of price so restoring never closes at market.
        if direction == "BUY":
            best = max(best, price)
            best_unreal_pips = (best - entry) / PIP
            candidate = best - self.trail_pips * PIP
            current = position["stop_price"]
            if best_unreal_pips >= self.trail_pips \
                    and candidate > current + PIP and candidate < price:
                position["best_price"] = best
                return round(candidate, 3)
        else:
            best = min(best, price)
            best_unreal_pips = (entry - best) / PIP
            candidate = best + self.trail_pips * PIP
            current = position["stop_price"]
            if best_unreal_pips >= self.trail_pips \
                    and candidate < current - PIP and candidate > price:
                position["best_price"] = best
                return round(candidate, 3)
        position["best_price"] = best
        return None

    @staticmethod
    def _daily_stop_check_due(known: dict, now: datetime) -> bool:
        """Once per JST day after 07:15, re-adopt to repair the stop
        Saxo SIM drops around then (observed 2026-12-22/23/25/26)."""
        if not known:
            return False
        if (now.hour, now.minute) < (7, 15):
            return False
        return known.get("stop_checked_date") != now.date().isoformat()

    def _stop_missing_repair_due(self, known: dict, now: datetime) -> bool:
        """Re-adopt at most once per stop_repair_retry_sec while no stop
        is listed (F14: the daily 07:15 check alone leaves a stop that
        vanishes mid-day unprotected for up to ~24h). Requires
        stop_missing_since, set by tick() for a stopless position."""
        if not known:
            return False
        since = known.get("stop_missing_since")
        if not since:
            return False
        try:
            elapsed = now - datetime.fromisoformat(str(since))
        except (TypeError, ValueError):
            return False
        return elapsed >= timedelta(seconds=self.stop_repair_retry_sec)

    @staticmethod
    def _same_position(old: dict, saxo_pos: dict) -> bool:
        """Same open position, allowing Saxo rollover entry drift.

        Saxo adjusts OpenPrice by the daily rollover (~2pips/day;
        161.591 -> 161.572 on 2026-12-26), so exact entry matching
        mistook the same position for a new one and repair discarded
        trailing progress. Prefer PositionId when both sides have it;
        otherwise same direction with entry within 20pips.
        """
        if not old or old.get("direction") != saxo_pos.get("direction"):
            return False
        old_id = str(old.get("position_id") or "")
        new_id = str(saxo_pos.get("position_id")
                     or saxo_pos.get("deal_id") or "")
        if old_id and new_id:
            return old_id == new_id
        try:
            return abs(float(old["entry_price"])
                       - float(saxo_pos["entry_price"])) <= 20 * PIP
        except (KeyError, TypeError, ValueError):
            return False

    def _saxo_position_and_stop(self) -> tuple[dict | None, dict | None]:
        uic = self.client.resolve_uic(self.instrument)
        positions = [p for p in self.client.get_positions()
                     if p["uic"] == uic]
        orders = [o for o in self.client.get_orders() if o["uic"] == uic]
        stops = [o for o in orders if o["order_type"] == "Stop"]
        # F15: only the first position is managed; prefer the known one
        # so a second same-uic position listed before it cannot steal
        # management (trailing / repair / daily loss math).
        self.multiple_positions = len(positions) >= 2
        if self.multiple_positions and not self._multi_pos_warned:
            self._multi_pos_warned = True
            self._event("multiple_positions_warning",
                        count=len(positions))
        elif not self.multiple_positions:
            self._multi_pos_warned = False
        known_pid = str((self.state.get("position") or {})
                        .get("position_id") or "")
        position = None
        if known_pid:
            position = next(
                (p for p in positions
                 if str(p.get("position_id") or p.get("deal_id") or "")
                 == known_pid), None)
        if position is None:
            position = positions[0] if positions else None
        if not stops:
            return position, None
        if position is None and not self.state.get("pending_entry"):
            # Orphan stops with no position would open a reverse
            # position when hit: cancel them all.
            for orphan in stops:
                self.client.cancel_order(orphan["order_id"])
                self._event("orphan_stop_cancelled",
                            order_id=orphan["order_id"],
                            stop_price=orphan.get("price"))
            return None, None
        # Exactly one stop may work per position. Duplicates built
        # up while stops were invisible to the engine (11 on the
        # hayachan SIM account, 2026-12-26): keep the known stop
        # order, else the most favorable price, cancel the rest.
        known_id = str((self.state.get("position") or {})
                       .get("stop_order_id") or "")
        keep = next((o for o in stops
                     if str(o["order_id"]) == known_id), None)
        if keep is None:
            direction = (position or {}).get("direction") or \
                (self.state.get("position") or {}).get("direction")
            keep = (max(stops, key=lambda o: o.get("price") or 0)
                    if direction == "BUY"
                    else min(stops, key=lambda o: o.get("price")
                             or float("inf")))
        for dupe in stops:
            if dupe is not keep:
                self.client.cancel_order(dupe["order_id"])
                self._event("duplicate_stop_cancelled",
                            order_id=dupe["order_id"],
                            stop_price=dupe.get("price"),
                            kept_order_id=keep["order_id"])
        return position, keep

    def _adopt_position(self, saxo_pos: dict, stop_order: dict | None,
                        price: float) -> None:
        entry = saxo_pos["entry_price"]
        direction = saxo_pos["direction"]
        if stop_order and stop_order.get("price"):
            stop_price = float(stop_order["price"])
            stop_order_id = stop_order["order_id"]
        else:
            # Position without a stop must not persist: place one now.
            # Saxo SIM drops stop orders around 07:15 JST daily
            # (observed 2026-12-22/23/25); restoring only entry-30pips
            # would throw away trailing progress, so keep the best
            # known stop for the same position.
            stop_price = round(entry - self.stop_pips * PIP, 3) \
                if direction == "BUY" else \
                round(entry + self.stop_pips * PIP, 3)
            old_pos = self.state.get("position") or {}
            if self._same_position(old_pos, saxo_pos):
                known = [stop_price]
                if old_pos.get("stop_price"):
                    known.append(float(old_pos["stop_price"]))
                # best-trail only once the ratchet had actually
                # triggered (best unrealized >= trail pips); otherwise
                # it would tighten a stop that never trailed.
                if old_pos.get("best_price"):
                    best = float(old_pos["best_price"])
                    old_entry = float(old_pos.get("entry_price") or entry)
                    best_unreal = ((best - old_entry) / PIP
                                   if direction == "BUY"
                                   else (old_entry - best) / PIP)
                    if best_unreal >= self.trail_pips:
                        known.append(round(
                            best - self.trail_pips * PIP, 3)
                            if direction == "BUY"
                            else round(best + self.trail_pips * PIP, 3))
                stop_price = max(known) if direction == "BUY" \
                    else min(known)
            self._event("stop_missing_repair", direction=direction,
                        entry_price=entry, stop_price=stop_price)
            try:
                result = self.client.place_stop_order(
                    self.instrument, direction, saxo_pos["size"],
                    stop_price)
                stop_order_id = result["order_id"]
            except SaxoError as exc:
                if "409" not in str(exc):
                    raise
                # A stop already exists at Saxo (it is just not
                # listed by orders/me): keep the known stop, do not
                # retry placing duplicates every tick.
                self._event("stop_repair_conflict_existing",
                            direction=direction, entry_price=entry,
                            stop_price=stop_price)
                if self._same_position(old_pos, saxo_pos) \
                        and old_pos.get("stop_order_id"):
                    stop_order_id = old_pos["stop_order_id"]
                    if old_pos.get("stop_price") != stop_price:
                        self.client.update_position(
                            stop_order_id, stop_level=stop_price)
                else:
                    stop_order_id = None
        old = self.state.get("position") or {}
        same = self._same_position(old, saxo_pos)
        pending = self.state.get("pending_entry") or {}
        old_best = (old.get("best_price") or entry) if same else entry
        self.state["position"] = {
            "direction": direction, "quantity": saxo_pos["size"],
            "entry_price": entry, "stop_price": stop_price,
            "stop_order_id": stop_order_id,
            "position_id": str(saxo_pos.get("position_id")
                               or saxo_pos.get("deal_id") or ""),
            "best_price": (max(entry, price, old_best)
                           if direction == "BUY" else
                           min(entry, price, old_best))
            if price else old_best,
            "opened_at": (old.get("opened_at") if same else None) or
                         datetime.now(JST).isoformat(),
            "judgment": old.get("judgment") if same else None,
            "signal_meta": (old.get("signal_meta") if same else None)
                           or pending.get("meta"),
            "stop_checked_date": (
                datetime.now(JST).date().isoformat()
                if (datetime.now(JST).hour,
                    datetime.now(JST).minute) >= (7, 15)
                else (old.get("stop_checked_date") if same else "")),
        }
        self.state["pending_entry"] = None
        self._save()

    def _record_exit(self, price: float, reason: str) -> None:
        position = self.state.get("position")
        if not position:
            return
        entry = position["entry_price"]
        pips = (price - entry) / PIP if position["direction"] == "BUY" \
            else (entry - price) / PIP
        self.daily()["realized_pips"] = round(
            self.daily()["realized_pips"] + pips, 1)
        self.state["cumulative_realized_pips"] = round(
            float(self.state.get("cumulative_realized_pips") or 0.0)
            + pips, 1)
        self.state["closed_trades"] = \
            int(self.state.get("closed_trades") or 0) + 1
        self._event("exit", direction=position["direction"],
                    entry_price=entry, exit_price=price,
                    realized_pips=round(pips, 1), reason=reason,
                    approx=True)
        self.state["position"] = None
        self._save()

    def enter(self, signal: str, quote: dict,
              meta: dict | None = None) -> None:
        direction = signal.upper()
        ref = quote["ask"] if direction == "BUY" else quote["bid"]
        stop_price = round(ref - self.stop_pips * PIP, 3) \
            if direction == "BUY" else round(ref + self.stop_pips * PIP, 3)
        # Record intent before ordering so a crash cannot double-enter.
        self.state["pending_entry"] = {
            "at": datetime.now(JST).isoformat(), "direction": direction,
            "reference_price": ref, "stop_price": stop_price,
            "meta": meta or {},
        }
        self._save()
        result = self.client.open_position(
            self.instrument, direction, self.quantity,
            stop_loss=stop_price)  # no take-profit, by design
        self._event("entry", direction=direction, quantity=self.quantity,
                    reference_price=ref, stop_price=stop_price,
                    order_id=result["order_id"], **(meta or {}))
        # Read back from Saxo (source of truth) on the next tick; keep
        # the pending marker until the position is adopted.

    def tick(self, signal: str | None, fresh: bool, quote: dict,
             market_open: bool, now: datetime,
             meta: dict | None = None) -> tuple[str, dict | None]:
        """Reconcile with Saxo and act on this strategy's signal."""
        price = quote.get("mid") or quote.get("bid")
        saxo_pos, stop_order = self._saxo_position_and_stop()
        # Position disappeared at Saxo (stop hit / closed): record exit.
        if self.state.get("position") and not saxo_pos:
            self._record_exit(
                price or self.state["position"]["entry_price"],
                "position closed at Saxo (stop/manual)")
        # Adopt whatever Saxo says is open (source of truth).
        if saxo_pos:
            known = self.state.get("position") or {}
            # Re-adopt for a genuinely new position, once per JST day
            # after 07:15 when no stop is listed (the daily ~07:15
            # stop-drop repair check), or at the stop_repair_retry_sec
            # interval while no stop is listed (F14: a stop that
            # vanishes mid-day must not wait until the next 07:15).
            # Stops ARE listed by orders/me as OpenOrderType=Stop
            # (2026-12-26); before that mapping fix they looked
            # missing and repair placed a duplicate stop every day.
            if not self._same_position(known, saxo_pos) \
                    or (not stop_order
                        and self._daily_stop_check_due(known, now)) \
                    or (not stop_order
                        and self._stop_missing_repair_due(known, now)):
                self._adopt_position(saxo_pos, stop_order, price)
                self._event("position_adopted",
                            direction=saxo_pos["direction"],
                            entry_price=saxo_pos["entry_price"],
                            stop_price=self.state["position"]["stop_price"])
            elif stop_order and stop_order.get("price"):
                self.state["position"]["stop_price"] = float(
                    stop_order["price"])
                self.state["position"]["stop_order_id"] = \
                    stop_order["order_id"]
                # Rollover entry drift: follow Saxo, keep trailing state.
                self.state["position"]["entry_price"] = \
                    saxo_pos["entry_price"]
                if saxo_pos.get("position_id"):
                    self.state["position"]["position_id"] = str(
                        saxo_pos["position_id"])
            # F14: track how long the position has been without a
            # LISTED stop (the local stop_order_id may be stale after a
            # vanish) so the interval repair re-adopts; the key resets
            # once a stop is listed again and _adopt_position rebuilds
            # the dict, so a repaired-but-still-stopless position gets
            # a fresh timer each adoption.
            live = self.state.get("position")
            if live:
                if stop_order:
                    live.pop("stop_missing_since", None)
                elif "stop_missing_since" not in live:
                    live["stop_missing_since"] = now.isoformat()

        position = self.state.get("position")
        block = ""
        if position and (market_open or stop_order):
            # Trailing ratchet also runs while closed (stop orders are
            # accepted then, as the 07:15 repair shows) so a repair
            # that reset the stop is restored before the next open
            # instead of gapping through the lost lock. Flip-close
            # still requires an open market.
            if market_open and signal in ("buy", "sell") and fresh \
                    and signal.upper() != position["direction"]:
                result = self.client.close_position(
                    instrument=self.instrument)
                if stop_order:
                    try:
                        self.client.cancel_order(stop_order["order_id"])
                    except SaxoError:
                        pass
                self._event("close_on_flip", order_id=result["order_id"],
                            judgment=signal)
                self._record_exit(price, "signal flip")
                position = None
            else:
                candidate = self.trailing_stop_candidate(position, price)
                if candidate is not None and position.get("stop_order_id"):
                    self.client.update_position(
                        position["stop_order_id"], stop_level=candidate)
                    self._event("stop_move", direction=position["direction"],
                                from_price=position["stop_price"],
                                to_price=candidate, price=price)
                    position["stop_price"] = candidate
                self._save()
        elif not position:
            block = self.entry_block_reason(signal, fresh, market_open, now)
            pending = self.state.get("pending_entry")
            if pending and not saxo_pos and not stop_order:
                # A previous entry attempt left nothing at Saxo; clear
                # it after 10 minutes so a fresh signal can enter again.
                started = datetime.fromisoformat(pending["at"])
                if now - started > timedelta(minutes=10):
                    self.state["pending_entry"] = None
                    self._save()
                    pending = None
            if not block and not pending and not saxo_pos \
                    and not stop_order:
                self.enter(signal, quote, meta)
                position = self.state.get("position")
            elif not block and (saxo_pos or stop_order or pending):
                block = "existing position/order (duplicate prevention)"
        self.block_reason = block
        return block, position

    def _record_error(self, exc: BaseException, now: datetime) -> None:
        self.error = f"{type(exc).__name__}: {exc}"[:300]
        self.last_error_at = now
        # Back off on ANY Saxo error, not just 401: a failing
        # stop-move PATCH retried every 5s tick produced hundreds of
        # error events per hour on 2026-12-23.
        self._backoff_until = now + timedelta(
            seconds=AUTH_ERROR_BACKOFF_SEC)
        self.block_reason = f"saxo error: {self.error}"[:200]
        self._event("saxo_error", error=self.error,
                    backoff_until=self._backoff_until.isoformat()
                    if self._backoff_until else None)

    def tick_guarded(self, signal: str | None, fresh: bool, quote: dict,
                     market_open: bool, now: datetime,
                     meta: dict | None = None) -> tuple[str, dict | None]:
        """tick() with per-trader error isolation + auth backoff.

        Any Saxo failure is recorded on this trader only; the caller
        continues with the other trader, paper portfolios and status.
        After an auth/401 error this trader makes no Saxo calls for
        AUTH_ERROR_BACKOFF_SEC.
        """
        if self._backoff_until is not None and now < self._backoff_until:
            self.block_reason = (
                f"saxo auth error backoff until "
                f"{self._backoff_until.isoformat()}")
            return self.block_reason, self.state.get("position")
        try:
            block, position = self.tick(signal, fresh, quote,
                                        market_open, now, meta)
        except Exception as exc:  # isolate: never halt the engine
            self._record_error(exc, now)
            return self.block_reason, self.state.get("position")
        self.error = ""
        self._backoff_until = None
        return block, position

    def _refresh_balance(self, now: datetime | None = None) -> None:
        """Fetch account balance at most once per 300s (attempt-based,
        so failures throttle too). Keeps the last good values."""
        now = now or datetime.now(JST)
        if self._backoff_until is not None and now < self._backoff_until:
            return  # auth backoff: no Saxo calls at all
        if self._balance_attempt_at is not None and \
                (now - self._balance_attempt_at).total_seconds() < 300:
            return
        self._balance_attempt_at = now
        try:
            info = self.client.get_account_info() or {}
        except Exception as exc:  # keep last cache, surface the error
            self._balance_error = f"{type(exc).__name__}: {exc}"
            if _is_auth_error(exc):
                self._record_error(exc, now)
            return
        self._balance_cache = {
            "balance": info.get("balance"),
            "nav": info.get("nav"),
            "currency": info.get("currency"),
        }
        if info.get("account_id"):
            self.account_id = info["account_id"]
        self._balance_fetched_at = now
        self._balance_error = ""

    def status(self, price: float | None,
               now: datetime | None = None) -> dict:
        self._refresh_balance(now)
        position = self.state.get("position")
        unreal = None
        if position and price:
            unreal = round(((price - position["entry_price"]) / PIP
                            if position["direction"] == "BUY"
                            else (position["entry_price"] - price) / PIP), 1)
        return {
            "enabled": True,
            "account_id": self.account_id,
            "position": ({**position, "unrealized_pips": unreal}
                         if position else None),
            "unrealized_pips": unreal,
            "daily_realized_pips": self.daily()["realized_pips"],
            "cumulative_realized_pips":
                float(self.state.get("cumulative_realized_pips") or 0.0),
            # Approximation flags (F20): the authoritative trade record
            # is the Saxo side; these engine-side pips are estimates.
            "cumulative_realized_pips_approx": True,
            "pips_source": "engine-approx",
            "closed_trades": int(self.state.get("closed_trades") or 0),
            "balance": (self._balance_cache or {}).get("balance"),
            "nav": (self._balance_cache or {}).get("nav"),
            "currency": (self._balance_cache or {}).get("currency"),
            "balance_fetched_at": self._balance_fetched_at.isoformat()
            if self._balance_fetched_at else None,
            "balance_error": self._balance_error,
            "error": self.error,
            "last_error_at": self.last_error_at.isoformat()
            if self.last_error_at else None,
            "next_retry_at": self._backoff_until.isoformat()
            if self._backoff_until else None,
            "entry_block_reason": self.block_reason,
        }


class RealtimeEngine:
    def __init__(self, client: SaxoClient | None = None,
                 feed: JudgmentFeed | None = None,
                 data_dir: str | Path = "data",
                 ai_client=None, team_feed=None) -> None:
        self.client = client or SaxoClient.from_env()
        # Second SIM account for the legacy AI strategy (real SIM
        # orders). Enabled only when SAXO_AI_CONNECTOR names its Muse
        # connector (e.g. custom.saxo-openapi-sim-ai); paper comparison
        # runs regardless.
        self.ai_connector = os.getenv("SAXO_AI_CONNECTOR", "")
        if ai_client is not None:
            self.ai_client = ai_client
        elif self.ai_connector:
            self.ai_client = SaxoClient(
                environment=os.getenv("SAXO_ENV", "sim"), auth="muse",
                connector_id=self.ai_connector)
        else:
            self.ai_client = None
        self.feed = feed or JudgmentFeed()
        self.data_dir = Path(data_dir).expanduser()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.data_dir / "realtime-state.json"
        self.status_path = self.data_dir / "realtime-status.json"
        self.events_path = self.data_dir / "realtime-events.jsonl"
        self.kill_path = self.data_dir / "KILL"
        # F10: append-only judgment history (1 line per judgment) so
        # reasons/cautions/invalidation survive status overwrites.
        self.judgment_history_path = self.data_dir / "judgment-history.jsonl"
        self._history_last_updated_at: str | None = None
        # F11: machine event guard. criteria-state.json resolution
        # order: CRITERIA_STATE_FILE env, criteria-state.json next to
        # JUDGMENT_FILE, else <data_dir>/criteria-state.json; missing
        # everywhere -> no flags, no block.
        self.criteria_state_path = self._resolve_criteria_state_path()
        self._event_flags_cache: list[str] | None = None
        self._event_flags_mtime: float | None = None
        self.event_flags: list[str] = []
        # USD/JPY only (owner decision 2026-12-20): refuse anything else.
        self.instrument = os.getenv("INSTRUMENT") or os.getenv(
            "TRADE_INSTRUMENT", "USD_JPY")
        if self.instrument != "USD_JPY":
            raise ValueError(
                f"USD/JPY-only app: INSTRUMENT={self.instrument!r} "
                "is not supported")
        # Trial rules (owner-approved); all overridable by env.
        self.quantity = int(_env_float("TRADE_QUANTITY", 1000))
        self.stop_pips = _env_float("TRADE_STOP_PIPS", 30)
        self.trail_pips = _env_float("TRADE_TRAIL_PIPS", 30)
        self.daily_loss_limit_pips = _env_float("TRADE_DAILY_LOSS_PIPS", 60)
        self.judgment_max_age_min = _env_float("JUDGMENT_MAX_AGE_MIN", 90)
        # No-entry hours: SIM may enter 00:00-07:00 JST too (owner
        # instruction 2026-12-21, verification around the clock);
        # live keeps the 00:00-07:00 guard. Env overrides either way;
        # start == end disables the guard.
        environment = str(getattr(self.client, "environment", None)
                          or os.getenv("SAXO_ENV", "sim")).lower()
        default_end_hour = 0 if environment == "sim" else 7
        self.no_entry_start_hour = int(_env_float("NO_ENTRY_START_HOUR", 0))
        self.no_entry_end_hour = int(
            _env_float("NO_ENTRY_END_HOUR", default_end_hour))
        self.price_poll_sec = _env_float("PRICE_POLL_SEC", 5)
        self.judgment_poll_sec = _env_float("JUDGMENT_POLL_SEC", 30)
        self.state: dict = self._load_state()
        # Fair comparison: both strategies paper-trade the same quote
        # under identical rules; はやちゃん additionally trades Saxo SIM
        # for real (existing behavior below, unchanged).
        self.paper_hayachan = PaperPortfolio(
            "hayachan", self.data_dir / "paper-hayachan.json",
            quantity=self.quantity, stop_pips=self.stop_pips,
            trail_pips=self.trail_pips,
            daily_loss_limit_pips=self.daily_loss_limit_pips)
        self.paper_ai = PaperPortfolio(
            "ai_legacy", self.data_dir / "paper-ai_legacy.json",
            quantity=self.quantity, stop_pips=self.stop_pips,
            trail_pips=self.trail_pips,
            daily_loss_limit_pips=self.daily_loss_limit_pips)
        # Third strategy: AI-team judgment, paper only (no SIM account).
        self.paper_team = PaperPortfolio(
            "team", self.data_dir / "paper-team.json",
            quantity=self.quantity, stop_pips=self.stop_pips,
            trail_pips=self.trail_pips,
            daily_loss_limit_pips=self.daily_loss_limit_pips)
        self.team_max_age_min = _env_float("TEAM_JUDGMENT_MAX_AGE_MIN", 360)
        self.team_feed = team_feed or TeamJudgmentFeed(
            file_path=os.getenv("TEAM_JUDGMENT_FILE", "")
            or str(self.data_dir / "team-judgment.json"))
        self._team_judgment: Judgment | None = None
        self.ai_strategy = LegacyAIStrategy(self.client)
        hours = lambda: (self.no_entry_start_hour,  # noqa: E731
                         self.no_entry_end_hour)
        common = dict(instrument=self.instrument, quantity=self.quantity,
                      stop_pips=self.stop_pips, trail_pips=self.trail_pips,
                      daily_loss_limit_pips=self.daily_loss_limit_pips,
                      no_entry_hours=hours, kill_path=self.kill_path)
        # はやちゃん keeps the legacy state file/format untouched.
        self.sim_hayachan = SimTrader(
            self.client, "hayachan", self.state, self._save_state,
            self._event, signal_label="judgment", **common)
        self.ai_state_path = self.data_dir / "sim-ai_legacy-state.json"
        self.sim_ai = SimTrader(
            self.ai_client, "ai_legacy",
            self._load_json_state(self.ai_state_path),
            lambda: self._save_json_state(self.ai_state_path,
                                          self.sim_ai.state),
            self._event, signal_label="ai signal", **common) \
            if self.ai_client is not None else None
        self.status: dict = {"running": False}
        # Dashboard chart cache (H1 candles + technicals, <=1 fetch/60s).
        self.chart_poll_sec = CHART_POLL_SEC
        self._chart_cache: dict | None = None
        self._chart_attempt_at: datetime | None = None
        self._chart_error = ""
        # Supervisor D1 technicals cache (<=1 fetch/900s).
        self.supervisor_poll_sec = SUPERVISOR_POLL_SEC
        self._supervisor_cache: dict | None = None
        self._chart_d1_cache: dict | None = None
        self._supervisor_attempt_at: datetime | None = None
        self._supervisor_error = ""
        self._stop = threading.Event()
        self._last_judgment_poll = 0.0
        self._judgment: Judgment | None = None
        # Last good quote, kept (flagged stale) when a fetch fails so
        # paper stats / dashboard status keep writing.
        self._last_quote: dict | None = None
        self._last_quote_at: datetime | None = None
        self._quote_error = ""
        self._quote_backoff_until: datetime | None = None

    # -- persistence -------------------------------------------------------
    def _load_state(self) -> dict:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text())
            except (OSError, ValueError):
                pass
        return {"position": None, "pending_entry": None,
                "daily": {"date": "", "realized_pips": 0.0},
                "last_judgment_key": ""}

    def _save_state(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1))
        tmp.replace(self.state_path)

    @staticmethod
    def _load_json_state(path: Path) -> dict:
        if path.exists():
            try:
                state = json.loads(path.read_text())
                state.setdefault("position", None)
                state.setdefault("pending_entry", None)
                state.setdefault("daily", {"date": "",
                                            "realized_pips": 0.0})
                return state
            except (OSError, ValueError):
                pass
        return {"position": None, "pending_entry": None,
                "daily": {"date": "", "realized_pips": 0.0}}

    @staticmethod
    def _save_json_state(path: Path, state: dict) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1))
        tmp.replace(path)


    def _event(self, kind: str, **fields) -> None:
        record = {"at": datetime.now(JST).isoformat(), "kind": kind, **fields}
        with self.events_path.open("a") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)

    def _write_status(self) -> None:
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.status, ensure_ascii=False, indent=1))
        tmp.replace(self.status_path)

    # -- judgment history (F10) + event guard (F11) ------------------------
    def _append_judgment_history(self, judgment: Judgment | None) -> None:
        """Append one line per judgment to judgment-history.jsonl.

        Deduplicated by updated_at (the same judgment re-read on later
        ticks must not append again). Any failure is swallowed (and
        printed for debugging): history must never break the tick."""
        if judgment is None or judgment.updated_at is None:
            return
        key = judgment.updated_at.isoformat()
        if key == self._history_last_updated_at:
            return
        self._history_last_updated_at = key
        record = {
            "at": datetime.now(JST).isoformat(),
            "judgment": judgment.judgment,
            "confidence": judgment.confidence,
            "headline": judgment.headline,
            "reasons": judgment.reasons,
            "cautions": judgment.cautions,
            "invalidation": judgment.invalidation,
            "updated_at": key,
            "source": judgment.source,
        }
        try:
            with self.judgment_history_path.open("a") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as exc:  # never break the tick on history I/O
            print(f"judgment-history write failed: "
                  f"{type(exc).__name__}: {exc}", flush=True)

    def _resolve_criteria_state_path(self) -> Path | None:
        """F11: criteria-state.json location (see __init__ for order)."""
        env = os.getenv("CRITERIA_STATE_FILE", "")
        if env:
            return Path(env).expanduser()
        judgment_file = os.getenv("JUDGMENT_FILE", "")
        if judgment_file:
            candidate = (Path(judgment_file).expanduser().parent
                         / "criteria-state.json")
            if candidate.exists():
                return candidate
        fallback = self.data_dir / "criteria-state.json"
        return fallback if fallback.exists() else None

    def _load_event_flags(self) -> list[str]:
        """eventFlags from criteria-state.json, re-read only when the
        mtime changes (same pattern as JudgmentFeed.poll). A missing
        or unreadable file yields no flags: never break the tick."""
        path = self.criteria_state_path
        if path is None:
            return []
        try:
            mtime = path.stat().st_mtime
            if self._event_flags_cache is not None \
                    and mtime == self._event_flags_mtime:
                return self._event_flags_cache
            payload = json.loads(path.read_text())
            flags = [str(f) for f in (payload.get("eventFlags") or [])]
        except Exception:  # swallow: guard must not break the tick
            return []
        self._event_flags_cache = flags
        self._event_flags_mtime = mtime
        return flags

    def _update_event_guard(self) -> None:
        """Set sim_hayachan.event_block from criteria-state.json.

        Blocks new entries only on the event day / the day before
        (days-until <= 1, or 当日/前日 in the flag text). Seasonal
        flags (year-end, quarter-end — no days pattern) surface via
        event_flags only and never block. Runs every tick, including
        the clear-to-empty case."""
        self.event_flags = self._load_event_flags()
        block = ""
        for flag in self.event_flags:
            match = EVENT_DAYS_RE.search(flag)
            if (match and int(match.group(1)) <= 1) \
                    or "当日" in flag or "前日" in flag:
                block = f"event guard: {flag}"
                break
        self.sim_hayachan.event_block = block

    # -- guards / trailing (delegated to SimTrader) ------------------------
    def _daily(self) -> dict:
        return self.sim_hayachan.daily()

    def entry_block_reason(self, judgment: Judgment | None,
                           market_open: bool,
                           now: datetime | None = None) -> str:
        if judgment is None:
            return self.sim_hayachan.entry_block_reason(
                None, False, market_open, now)
        return self.sim_hayachan.entry_block_reason(
            judgment.judgment,
            judgment.is_fresh(self.judgment_max_age_min),
            market_open, now)

    def trailing_stop_candidate(self, position: dict,
                                price: float) -> float | None:
        return self.sim_hayachan.trailing_stop_candidate(position, price)

    # Back-compat delegates (はやちゃん SIM trader).
    def _saxo_position_and_stop(self):
        return self.sim_hayachan._saxo_position_and_stop()

    def _adopt_position(self, saxo_pos, stop_order, price) -> None:
        self.sim_hayachan._adopt_position(saxo_pos, stop_order, price)

    def _record_exit(self, price: float, reason: str) -> None:
        self.sim_hayachan._record_exit(price, reason)

    def _enter(self, judgment: Judgment, quote: dict) -> None:
        self.sim_hayachan.enter(judgment.judgment, quote, meta={
            "judgment_confidence": judgment.confidence,
            "headline": judgment.headline,
            "judgment_updated_at": judgment.updated_at.isoformat()
            if judgment.updated_at else None,
            "judgment_reasons": judgment.reasons,
            "judgment_cautions": judgment.cautions,
            "judgment_invalidation": judgment.invalidation})

    def _chart_status(self, now: datetime) -> dict:
        """H1 chart + technicals, fetched at most once per chart_poll_sec
        (attempt-based, so failures throttle too). Keeps the last good
        payload; failures surface as chart["error"]."""
        if self._chart_attempt_at is None or (
                now - self._chart_attempt_at).total_seconds() \
                >= self.chart_poll_sec:
            self._chart_attempt_at = now
            try:
                candles = self.client.get_historical_prices(
                    self.instrument, "HOUR", CHART_CANDLES_FETCH)
                self._chart_cache = compute_chart(candles, now)
                self._chart_error = ""
            except Exception as exc:  # keep last cache, never break tick
                self._chart_error = f"{type(exc).__name__}: {exc}"[:300]
        chart = dict(self._chart_cache or _empty_chart())
        if self._chart_error:
            chart["error"] = self._chart_error
        return chart

    def _hayachan_technicals_status(self, now: datetime) -> dict:
        """Supervisor D1 technicals, fetched at most once per
        supervisor_poll_sec (attempt-based). Keeps the last good
        payload; failures surface as ["error"], never break the tick."""
        if self._supervisor_attempt_at is None or (
                now - self._supervisor_attempt_at).total_seconds() \
                >= self.supervisor_poll_sec:
            self._supervisor_attempt_at = now
            try:
                candles = self.client.get_historical_prices(
                    self.instrument, "DAY", SUPERVISOR_CANDLES_FETCH)
                self._supervisor_cache = compute_hayachan_technicals(
                    candles, now)
                self._chart_d1_cache = compute_chart_d1(candles, now)
                self._supervisor_error = ""
            except Exception as exc:  # keep last cache, never break tick
                self._supervisor_error = \
                    f"{type(exc).__name__}: {exc}"[:300]
        tech = dict(self._supervisor_cache
                    or _empty_hayachan_technicals())
        if self._supervisor_error:
            tech["error"] = self._supervisor_error
        return tech

    def _chart_d1_status(self) -> dict:
        """D1 candles for the はやちゃん timing chart. Filled by the
        same fetch as _hayachan_technicals_status (call that first);
        keeps the last good payload on fetch failure."""
        chart = dict(self._chart_d1_cache or _empty_chart_d1())
        if self._supervisor_error:
            chart["error"] = self._supervisor_error
        return chart

    def _fetch_quote(self, now: datetime) -> tuple[dict, bool]:
        """Quote with failure isolation: returns (quote, stale).

        On failure the last good quote is returned flagged stale (or an
        empty quote if none yet); auth errors back off for
        AUTH_ERROR_BACKOFF_SEC instead of retrying every tick.
        """
        if self._quote_backoff_until is not None \
                and now < self._quote_backoff_until:
            return dict(self._last_quote or {}), True
        try:
            quote = self.client.get_market_info(self.instrument) or {}
            if quote.get("mid") is None and quote.get("bid") is None:
                raise SaxoError("quote returned without a price")
        except Exception as exc:  # never halt paper/status on quote
            self._quote_error = f"{type(exc).__name__}: {exc}"[:300]
            if _is_auth_error(exc):
                self._quote_backoff_until = now + timedelta(
                    seconds=AUTH_ERROR_BACKOFF_SEC)
            return dict(self._last_quote or {}), True
        self._quote_error = ""
        self._quote_backoff_until = None
        self._last_quote = dict(quote)
        self._last_quote_at = now
        return quote, False

    # -- one loop iteration -------------------------------------------------
    def tick(self) -> dict:
        now = datetime.now(JST)
        if time.time() - self._last_judgment_poll >= self.judgment_poll_sec:
            self._judgment = self.feed.poll()
            self._last_judgment_poll = time.time()
        judgment = self._judgment
        self._append_judgment_history(judgment)
        self._update_event_guard()
        quote, quote_stale = self._fetch_quote(now)
        price = quote.get("mid") or quote.get("bid")
        # A stale quote must not drive entries/trailing/paper fills.
        market_open = bool(quote.get("market_open")) and not quote_stale
        if not quote_stale:
            self._update_paper_comparison(judgment, quote, market_open,
                                          now)
        # はやちゃん judgment -> SIM account 1 (existing behavior).
        block, position = self.sim_hayachan.tick_guarded(
            judgment.judgment if judgment else None,
            bool(judgment
                 and judgment.is_fresh(self.judgment_max_age_min)),
            quote, market_open, now,
            meta={"judgment_confidence":
                  judgment.confidence if judgment else "",
                  "headline": judgment.headline if judgment else "",
                  "judgment_updated_at":
                  judgment.updated_at.isoformat()
                  if judgment and judgment.updated_at else None,
                  "judgment_reasons":
                  judgment.reasons if judgment else [],
                  "judgment_cautions":
                  judgment.cautions if judgment else [],
                  "judgment_invalidation":
                  judgment.invalidation if judgment else []})
        # Legacy AI strategy -> SIM account 2 (when configured).
        ai_block = ""
        if self.sim_ai is not None:
            ai_signal = self.ai_strategy.current_direction(now)
            ai_fresh = self.ai_strategy._last_refresh_at is not None and \
                (now - self.ai_strategy._last_refresh_at).total_seconds() \
                <= self.ai_strategy.interval_sec * 1.5
            # current_direction already returns skip when stale; keep the
            # raw direction so the block reason can say "stale".
            raw = self.ai_strategy.last_signal.get("direction", "skip")
            ai_block, _ = self.sim_ai.tick_guarded(
                raw if raw in ("buy", "sell") else ai_signal,
                ai_fresh, quote, market_open, now,
                meta={"ai_confidence":
                      self.ai_strategy.last_signal.get("confidence"),
                      "ai_pattern":
                      self.ai_strategy.last_signal.get("pattern"),
                      "ai_reasoning":
                      self.ai_strategy.last_signal.get("reasoning", "")})
        unreal = self.sim_hayachan.status(price, now)["unrealized_pips"]
        chart = self._chart_status(now)
        self.status = {
            "running": True,
            "updated_at": now.isoformat(),
            "environment": self.client.environment,
            "instrument": self.instrument,
            "price": price, "bid": quote.get("bid"), "ask": quote.get("ask"),
            "market_open": market_open,
            "quote_stale": quote_stale,
            "quote_error": self._quote_error,
            "quote_fetched_at": self._last_quote_at.isoformat()
            if self._last_quote_at else None,
            "quote_updated_at": quote.get("last_updated"),
            "judgment": {
                "judgment": judgment.judgment if judgment else None,
                "confidence": judgment.confidence if judgment else "",
                "headline": judgment.headline if judgment else "",
                "reasons": judgment.reasons if judgment else [],
                "cautions": judgment.cautions if judgment else [],
                "invalidation": judgment.invalidation if judgment else [],
                "updated_at": judgment.updated_at.isoformat()
                if judgment and judgment.updated_at else None,
                "age_minutes": round(judgment.age_minutes(), 1)
                if judgment and judgment.age_minutes() is not None else None,
                "feed_error": self.feed.last_error,
            },
            "position": ({**position, "unrealized_pips": unreal}
                         if position else None),
            "entry_block_reason": block,
            "sim": {
                "hayachan": self.sim_hayachan.status(price, now),
                "ai_legacy": (self.sim_ai.status(price, now)
                              if self.sim_ai is not None else {
                                  "enabled": False,
                                  "disabled_reason":
                                      "SAXO_AI_CONNECTOR not set",
                                  "account_id": None, "position": None,
                                  "unrealized_pips": None,
                                  "daily_realized_pips": 0.0,
                                  "cumulative_realized_pips": 0.0,
                                  "closed_trades": 0,
                                  "balance": None, "nav": None,
                                  "currency": None,
                                  "balance_fetched_at": None,
                                  "balance_error": "",
                                  "error": "", "last_error_at": None,
                                  "next_retry_at": None,
                                  "entry_block_reason": ai_block}),
            },
            "comparison": self._comparison_status(price),
            "chart": chart,
            "hayachan_technicals": self._hayachan_technicals_status(now),
            "chart_d1": self._chart_d1_status(),
            "ai_technicals": compute_ai_technicals(chart),
            "kill_switch": self.kill_path.exists(),
            "event_flags": self.event_flags,
            "event_block": self.sim_hayachan.event_block,
            "multiple_positions": self.sim_hayachan.multiple_positions,
            "daily_realized_pips": self._daily()["realized_pips"],
            "rules": {"quantity": self.quantity,
                      "stop_pips": self.stop_pips,
                      "take_profit": None,
                      "trail_pips": self.trail_pips,
                      "daily_loss_limit_pips": self.daily_loss_limit_pips},
        }
        self._write_status()
        return self.status

    def _update_paper_comparison(self, judgment: Judgment | None,
                                 quote: dict, market_open: bool,
                                 now: datetime) -> None:
        """Run both paper portfolios on this tick's quote (fair rules)."""
        bid, ask = quote.get("bid"), quote.get("ask")
        if bid is None or ask is None:
            return
        guards_ok = market_open and not self.kill_path.exists() and not (
            self.no_entry_start_hour <= now.hour < self.no_entry_end_hour)
        hayachan_signal = judgment.judgment if judgment \
            and judgment.is_fresh(self.judgment_max_age_min) else "skip"
        self.ai_strategy.maybe_refresh(now)
        ai_signal = self.ai_strategy.current_direction(now)
        if market_open:
            self.paper_hayachan.on_quote(bid, ask, now)
            self.paper_ai.on_quote(bid, ask, now)
            self.paper_team.on_quote(bid, ask, now)
        self.paper_hayachan.on_signal(
            hayachan_signal, bid, ask, now,
            reason=judgment.headline if judgment else "",
            guards_ok=guards_ok)
        self.paper_ai.on_signal(
            ai_signal, bid, ask, now,
            reason=self.ai_strategy.last_signal.get("reasoning", ""),
            guards_ok=guards_ok)
        self._team_judgment = self.team_feed.poll()
        team = self._team_judgment
        team_signal = team.judgment if team and team.is_fresh(
            self.team_max_age_min, now) else "skip"
        self.paper_team.on_signal(
            team_signal, bid, ask, now,
            reason=team.headline if team else "", guards_ok=guards_ok)

    def _team_signal_status(self) -> dict:
        team = self._team_judgment
        if team is None:
            return {"direction": "skip", "raw_direction": None,
                    "confidence": None, "headline": "", "reasons": [],
                    "updated_at": None, "age_minutes": None,
                    "error": self.team_feed.last_error
                    or "no team judgment yet"}
        age = team.age_minutes()
        fresh = team.is_fresh(self.team_max_age_min)
        return {
            "direction": team.judgment if fresh else "skip",
            "raw_direction": team.judgment,
            "confidence": team.confidence,
            "headline": team.headline,
            "reasons": team.reasons,
            "updated_at": team.updated_at.isoformat()
            if team.updated_at else None,
            "age_minutes": round(age, 1) if age is not None else None,
            "error": "" if fresh else
                     f"team judgment stale (>{self.team_max_age_min:.0f}min)",
        }

    def _comparison_status(self, price: float | None) -> dict:
        return {
            "hayachan": {
                "signal": (self._judgment.judgment if self._judgment
                           and self._judgment.is_fresh(
                               self.judgment_max_age_min) else "skip"),
                "stats": self.paper_hayachan.stats(price),
            },
            "ai_legacy": {
                "signal": self.ai_strategy.last_signal,
                "stats": self.paper_ai.stats(price),
            },
            "team": {
                "signal": self._team_signal_status(),
                "stats": self.paper_team.stats(price),
            },
            "rules": {"quantity": self.quantity,
                      "stop_pips": self.stop_pips, "take_profit": None,
                      "trail_pips": self.trail_pips,
                      "daily_loss_limit_pips":
                          self.daily_loss_limit_pips,
                      "fills": "live bid/ask (spread included)"},
        }

    # -- run loop + dashboard ----------------------------------------------
    def _fetch_startup_account(self) -> tuple[dict, str]:
        """Account info for run() startup; never raises (F27: a 401 at
        startup must not kill the process — it used to crash before the
        loop even started, leaving recovery to systemd restarts)."""
        try:
            return dict(self.client.get_account_info() or {}), ""
        except Exception as exc:
            return {}, f"{type(exc).__name__}: {exc}"[:300]

    def run(self, dashboard_port: int = 8765) -> None:
        account, account_error = self._fetch_startup_account()
        self.sim_hayachan.account_id = account.get("account_id")
        ai_account_id = None
        if self.sim_ai is not None:
            try:
                ai_account = self.ai_client.get_account_info()
                ai_account_id = ai_account.get("account_id")
                self.sim_ai.account_id = ai_account_id
            except Exception as exc:
                self._event("ai_sim_account_error", error=str(exc)[:300])
        self._event("engine_start", environment=self.client.environment,
                    account_currency=account.get("currency"),
                    balance=account.get("balance"),
                    ai_sim_enabled=self.sim_ai is not None,
                    ai_account_id=ai_account_id,
                    account_error=account_error)
        server = self._start_dashboard(dashboard_port)
        backoff = self.price_poll_sec
        while not self._stop.is_set():
            try:
                self.tick()
                backoff = self.price_poll_sec
            except Exception as exc:
                self.status = {**self.status, "running": True,
                               "updated_at": datetime.now(JST).isoformat(),
                               "last_error": f"{type(exc).__name__}: {exc}"}
                self._write_status()
                self._event("tick_error", error=str(exc)[:300])
                backoff = min(backoff * 2, 120)
            self._stop.wait(backoff)
        if server:
            server.shutdown()
        self._event("engine_stop")

    def stop(self) -> None:
        self._stop.set()

    def _start_dashboard(self, port: int) -> ThreadingHTTPServer | None:
        if not port:
            return None
        engine = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # quiet
                pass

            def _json(self, payload: dict, code: int = 200) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                if self.path == "/api/status":
                    self._json(engine.status)
                elif self.path == "/api/events":
                    lines = []
                    if engine.events_path.exists():
                        lines = engine.events_path.read_text().splitlines()[-50:]
                    self._json({"events": [json.loads(x) for x in lines]})
                else:
                    body = DASHBOARD_HTML.encode()
                    self.send_response(200)
                    self.send_header("Content-Type",
                                     "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(body)

            def do_POST(self):  # noqa: N802
                if self.path == "/api/kill":
                    engine.kill_path.touch()
                    engine._event("kill_switch_on")
                    self._json({"kill_switch": True})
                elif self.path == "/api/resume":
                    engine.kill_path.unlink(missing_ok=True)
                    engine._event("kill_switch_off")
                    self._json({"kill_switch": False})
                else:
                    self._json({"error": "not found"}, 404)

        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self._event("dashboard_start", url=f"http://127.0.0.1:{port}/")
        return server


DASHBOARD_HTML = """<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>はやちゃん判断 自動売買（Saxo）</title>
<style>body{font-family:system-ui,sans-serif;margin:16px;background:#0f1420;
color:#e8ecf4}h1{font-size:18px}.card{background:#1a2233;border-radius:12px;
padding:14px;margin:10px 0}.big{font-size:34px;font-weight:700}
.buy{color:#4ade80}.sell{color:#f87171}.skip{color:#facc15}
small{color:#94a3b8}button{padding:8px 14px;border-radius:8px;border:0;
cursor:pointer}table{width:100%;border-collapse:collapse;font-size:14px}
th,td{padding:6px 4px;text-align:right;border-bottom:1px solid #2a3550}
th:first-child,td:first-child{text-align:left}</style></head><body>
<h1>⚡ はやちゃん判断 自動売買（Saxo <span id="env"></span>）</h1>
<div class="card"><div>ドル円 <span id="mkt"></span></div>
<div class="big" id="price">-</div><small id="quoteAt"></small></div>
<div class="card"><div>戦略比較（同一条件ペーパー：1,000通貨・損切り30pips・
トレーリング）</div><table><thead><tr><th>戦略</th><th>シグナル</th>
<th>建玉</th><th>含みpips</th><th>累計pips</th><th>累計円</th>
<th>勝率</th><th>PF</th><th>最大DD</th><th>取引数</th></tr></thead>
<tbody id="comparison"></tbody></table><small id="aiSignal"></small>
<br><small id="teamSignal"></small></div>
<div class="card"><div>Saxo SIM実注文（口座別）</div><table><thead><tr>
<th>戦略/口座</th><th>建玉</th><th>ストップ</th><th>含みpips</th>
<th>本日確定pips</th><th>新規不可理由</th></tr></thead>
<tbody id="sim"></tbody></table></div>
<div class="card"><div>はやちゃん判断（監督基準モニター）</div>
<div class="big" id="judgment">-</div><div id="headline"></div>
<small id="judgeAge"></small><ul id="reasons"></ul></div>
<div class="card"><div>建玉</div><div id="position">なし</div>
<div id="block"></div><div>本日確定: <span id="daily"></span> pips</div></div>
<div class="card"><button onclick="post('/api/kill')">⛔ 新規停止（キルスイッチ）</button>
<button onclick="post('/api/resume')">▶ 再開</button>
<span id="kill"></span></div>
<div class="card"><div>直近イベント</div><pre id="events"
style="white-space:pre-wrap;font-size:12px"></pre></div>
<script>
async function post(u){await fetch(u,{method:'POST'});refresh()}
async function refresh(){
 const s=await (await fetch('/api/status')).json();
 env.textContent=s.environment||'';
 price.textContent=s.price?s.price.toFixed(3):'-';
 mkt.textContent=s.market_open?'（市場オープン）':'（閉場中）';
 quoteAt.textContent='quote '+(s.quote_updated_at||'');
 const j=s.judgment||{};
 judgment.textContent={buy:'買い',sell:'売り',skip:'見送り'}[j.judgment]||'-';
 judgment.className='big '+(j.judgment||'skip');
 headline.textContent=j.headline||'';
 judgeAge.textContent='判断更新 '+(j.updated_at||'')+
  (j.age_minutes!=null?'（'+j.age_minutes+'分前）':'')+
  (j.feed_error?' ⚠ '+j.feed_error:'');
 reasons.innerHTML=(j.reasons||[]).map(r=>'<li>'+r+'</li>').join('');
 const p=s.position;
 position.textContent=p?`${p.direction} ${p.quantity}通貨 建値${p.entry_price}
  ストップ${p.stop_price} 含み${p.unrealized_pips}pips`:'なし';
 block.textContent=s.entry_block_reason?'新規エントリー不可: '+
  s.entry_block_reason:'';
 daily.textContent=s.daily_realized_pips;
 kill.textContent=s.kill_switch?'⛔ 停止中':'';
 const simRow=(name,e)=>{e=e||{};const p=e.position;
  return `<tr><td>${name}${e.account_id?' ('+e.account_id+')':''}</td>`+
  `<td>${e.enabled===false?'無効':(p?p.direction+' '+p.quantity+'通貨 建値'+p.entry_price:'なし')}</td>`+
  `<td>${p?p.stop_price:'-'}</td><td>${e.unrealized_pips??'-'}</td>`+
  `<td>${e.daily_realized_pips??'-'}</td>`+
  `<td>${e.enabled===false?(e.disabled_reason||''): (e.entry_block_reason||'')}</td></tr>`};
 sim.innerHTML=simRow('はやちゃん判断',(s.sim||{}).hayachan)+
  simRow('従来AI戦略',(s.sim||{}).ai_legacy);
 const cmp=s.comparison||{};
 const sigJa={buy:'買い',sell:'売り',skip:'見送り'};
 const row=(name,entry,sig)=>{const st=(entry||{}).stats||{};
  const p=st.position;
  return `<tr><td>${name}</td><td>${sigJa[sig]||sig||'-'}</td>`+
  `<td>${p?p.direction+' '+p.entry_price:'なし'}</td>`+
  `<td>${st.unrealized_pips??'-'}</td><td>${st.total_pips??'-'}</td>`+
  `<td>${st.total_jpy??'-'}</td>`+
  `<td>${st.win_rate!=null?st.win_rate+'%':'-'}</td>`+
  `<td>${st.profit_factor??'-'}</td>`+
  `<td>${st.max_drawdown_pips??'-'}</td><td>${st.trades??'-'}</td></tr>`};
 comparison.innerHTML=
  row('はやちゃん判断',cmp.hayachan,(cmp.hayachan||{}).signal)+
  row('従来AI戦略(Gemini)',cmp.ai_legacy,
      ((cmp.ai_legacy||{}).signal||{}).direction)+
  row('AIチーム判断',cmp.team,
      ((cmp.team||{}).signal||{}).direction);
 const tm=(cmp.team||{}).signal||{};
 teamSignal.textContent='AIチーム: '+(tm.headline||'-')+
  (tm.confidence?' 確度'+tm.confidence:'')+
  (tm.updated_at?' 更新'+tm.updated_at:'')+
  (tm.error?' ⚠ '+tm.error:'');
 const ai=(cmp.ai_legacy||{}).signal||{};
 aiSignal.textContent='AI戦略: '+(ai.pattern||'-')+
  (ai.confidence!=null?' 確度'+ai.confidence+'%':'')+
  (ai.updated_at?' 更新'+ai.updated_at:'')+
  (ai.error?' ⚠ '+ai.error:'')+
  (ai.reasoning?' / '+ai.reasoning:'');
 const e=await (await fetch('/api/events')).json();
 events.textContent=e.events.slice(-15).map(x=>x.at+' '+x.kind+' '+
  JSON.stringify({...x,at:undefined,kind:undefined})).join('\\n');
}
refresh();setInterval(refresh,3000);
</script></body></html>"""


def main() -> None:
    engine = RealtimeEngine(
        data_dir=os.getenv("REALTIME_DATA_DIR", "data"))
    signal.signal(signal.SIGTERM, lambda *_: engine.stop())
    signal.signal(signal.SIGINT, lambda *_: engine.stop())
    engine.run(dashboard_port=int(_env_float("DASHBOARD_PORT", 8765)))


if __name__ == "__main__":
    main()
