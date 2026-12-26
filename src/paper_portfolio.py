"""Paper (virtual) portfolio for fair strategy comparison.

Both strategies (はやちゃん judgment and the legacy Gemini AI strategy)
trade a PaperPortfolio on the same Saxo realtime quote with identical
rules, so their results are directly comparable:

  - USD/JPY, 1,000 units, max 1 position,
  - mandatory stop 30pips, no preset take-profit,
  - trailing stop (+30pips -> breakeven, +60 -> lock +30, then 30pips
    behind the best price; ratchet only, never moves against you),
  - signal flip closes the position (no same-tick re-entry),
  - daily realized loss of 60pips blocks new entries (JST day).

Fills use the live bid/ask (buy at ask, sell/close-long at bid, etc.),
so the spread cost is included for both sides equally.

Standard library only. State is persisted as JSON so a restart keeps
the position, trade history and realized P/L.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

JST = timezone(timedelta(hours=9))
PIP = 0.01  # USD/JPY 1 pip = 0.01 yen


class PaperPortfolio:
    def __init__(self, name: str, state_path: str | Path,
                 quantity: int = 1000, stop_pips: float = 30,
                 trail_pips: float = 30,
                 daily_loss_limit_pips: float = 60) -> None:
        self.name = name
        self.state_path = Path(state_path).expanduser()
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.quantity = quantity
        self.stop_pips = stop_pips
        self.trail_pips = trail_pips
        self.daily_loss_limit_pips = daily_loss_limit_pips
        self.state: dict = self._load()

    # -- persistence -------------------------------------------------------
    def _load(self) -> dict:
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text())
                if isinstance(data, dict):
                    data.setdefault("position", None)
                    data.setdefault("trades", [])
                    data.setdefault("daily", {"date": "",
                                               "realized_pips": 0.0})
                    return data
            except (OSError, ValueError):
                pass
        return {"position": None, "trades": [],
                "daily": {"date": "", "realized_pips": 0.0}}

    def _save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1))
        tmp.replace(self.state_path)

    @property
    def position(self) -> dict | None:
        return self.state.get("position")

    def _daily(self, now: datetime) -> dict:
        today = now.astimezone(JST).date().isoformat()
        if self.state["daily"].get("date") != today:
            self.state["daily"] = {"date": today, "realized_pips": 0.0}
        return self.state["daily"]

    # -- quote handling: stop check + trailing -----------------------------
    def on_quote(self, bid: float, ask: float, now: datetime) -> dict | None:
        """Apply stop-loss / trailing for an open position.

        Returns the closed trade dict if the stop was hit, else None.
        """
        pos = self.position
        if not pos or bid is None or ask is None:
            return None
        if pos["direction"] == "BUY":
            if bid <= pos["stop_price"]:
                return self._close(bid, now, "stop_loss")
            self._trail(pos, bid)
        else:
            if ask >= pos["stop_price"]:
                return self._close(ask, now, "stop_loss")
            self._trail(pos, ask)
        self._save()
        return None

    def _trail(self, pos: dict, price: float) -> None:
        """Same ratchet as the realtime engine's real-order trailing."""
        entry = pos["entry_price"]
        if pos["direction"] == "BUY":
            pos["best_price"] = max(pos.get("best_price", entry), price)
            unreal_pips = (price - entry) / PIP
            candidate = pos["best_price"] - self.trail_pips * PIP
            if unreal_pips >= self.trail_pips \
                    and candidate > pos["stop_price"] + PIP:
                pos["stop_price"] = round(candidate, 3)
        else:
            pos["best_price"] = min(pos.get("best_price", entry), price)
            unreal_pips = (entry - price) / PIP
            candidate = pos["best_price"] + self.trail_pips * PIP
            if unreal_pips >= self.trail_pips \
                    and candidate < pos["stop_price"] - PIP:
                pos["stop_price"] = round(candidate, 3)

    # -- signal handling: entry / flip close -------------------------------
    def on_signal(self, direction: str, bid: float, ask: float,
                  now: datetime, reason: str = "",
                  guards_ok: bool = True) -> dict | None:
        """Act on a buy/sell/skip signal.

        Flat + buy/sell + guards -> enter (ask for buy, bid for sell).
        Open + opposite signal -> close at bid/ask (signal_flip); the
        opposite side is NOT re-entered on the same tick.
        Returns the opened position or closed trade, else None.
        """
        direction = (direction or "skip").lower()
        if direction not in ("buy", "sell") or bid is None or ask is None:
            return None
        pos = self.position
        if pos:
            if pos["direction"].lower() != direction:
                exit_price = bid if pos["direction"] == "BUY" else ask
                return self._close(exit_price, now, "signal_flip")
            return None
        if not guards_ok:
            return None
        if self._daily(now)["realized_pips"] <= -self.daily_loss_limit_pips:
            return None
        if direction == "buy":
            entry = ask
            stop = round(entry - self.stop_pips * PIP, 3)
        else:
            entry = bid
            stop = round(entry + self.stop_pips * PIP, 3)
        self.state["position"] = {
            "direction": direction.upper(),
            "quantity": self.quantity,
            "entry_price": entry,
            "stop_price": stop,
            "best_price": entry,
            "opened_at": now.astimezone(JST).isoformat(),
            "signal_reason": reason,
        }
        self._save()
        return self.state["position"]

    def _close(self, exit_price: float, now: datetime,
               reason: str) -> dict:
        pos = self.position
        entry = pos["entry_price"]
        pips = (exit_price - entry) / PIP if pos["direction"] == "BUY" \
            else (entry - exit_price) / PIP
        pips = round(pips, 1)
        trade = {
            "strategy": self.name,
            "direction": pos["direction"],
            "quantity": pos["quantity"],
            "entry_price": entry,
            "exit_price": exit_price,
            "stop_price": pos["stop_price"],
            "opened_at": pos.get("opened_at"),
            "closed_at": now.astimezone(JST).isoformat(),
            "pips": pips,
            "jpy": round(pips * 10 * self.quantity / 1000),
            "reason": reason,
            "signal_reason": pos.get("signal_reason", ""),
        }
        self.state["trades"].append(trade)
        daily = self._daily(now)
        daily["realized_pips"] = round(daily["realized_pips"] + pips, 1)
        self.state["position"] = None
        self._save()
        return trade

    # -- reporting ---------------------------------------------------------
    def stats(self, mid: float | None = None) -> dict:
        trades = self.state["trades"]
        total_pips = round(sum(t["pips"] for t in trades), 1)
        wins = [t for t in trades if t["pips"] > 0]
        gross_win = sum(t["pips"] for t in wins)
        gross_loss = -sum(t["pips"] for t in trades if t["pips"] < 0)
        if gross_loss > 0:
            profit_factor = round(gross_win / gross_loss, 2)
        else:
            profit_factor = None  # no losing trade yet (undefined/inf)
        # Max drawdown of the cumulative realized curve (pips).
        cumulative = peak = max_dd = 0.0
        for trade in trades:
            cumulative += trade["pips"]
            peak = max(peak, cumulative)
            max_dd = max(max_dd, peak - cumulative)
        pos = self.position
        unreal = None
        if pos and mid:
            unreal = round(((mid - pos["entry_price"]) / PIP
                            if pos["direction"] == "BUY"
                            else (pos["entry_price"] - mid) / PIP), 1)
        return {
            "name": self.name,
            "trades": len(trades),
            "wins": len(wins),
            "win_rate": round(len(wins) / len(trades) * 100, 1)
            if trades else None,
            "total_pips": total_pips,
            "total_jpy": round(total_pips * 10 * self.quantity / 1000),
            "profit_factor": profit_factor,
            "max_drawdown_pips": round(max_dd, 1),
            "unrealized_pips": unreal,
            "daily_realized_pips": self.state["daily"]["realized_pips"],
            "position": ({**pos, "unrealized_pips": unreal}
                         if pos else None),
            "recent_trades": trades[-10:],
        }
