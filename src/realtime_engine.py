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
  max 1 position, 1,000 units, stop 30pips, no entry 00:00-07:00 JST,
  no entry on a stale judgment (>90 min), daily loss limit 60pips,
  kill-switch file blocks new entries, duplicate-entry prevention via
  Saxo position/order read-back before every order.

Standard library only.
"""

from __future__ import annotations

import json
import os
import signal
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.ai_strategy import LegacyAIStrategy
from src.brokers.saxo_client import SaxoClient, SaxoError
from src.paper_portfolio import PaperPortfolio
from src.strategies.supervisor_judgment import Judgment, JudgmentFeed

JST = timezone(timedelta(hours=9))
PIP = 0.01  # USD/JPY 1 pip = 0.01 yen


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


class RealtimeEngine:
    def __init__(self, client: SaxoClient | None = None,
                 feed: JudgmentFeed | None = None,
                 data_dir: str | Path = "data") -> None:
        self.client = client or SaxoClient.from_env()
        self.feed = feed or JudgmentFeed()
        self.data_dir = Path(data_dir).expanduser()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.data_dir / "realtime-state.json"
        self.status_path = self.data_dir / "realtime-status.json"
        self.events_path = self.data_dir / "realtime-events.jsonl"
        self.kill_path = self.data_dir / "KILL"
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
        self.no_entry_start_hour = int(_env_float("NO_ENTRY_START_HOUR", 0))
        self.no_entry_end_hour = int(_env_float("NO_ENTRY_END_HOUR", 7))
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
        self.ai_strategy = LegacyAIStrategy(self.client)
        self.status: dict = {"running": False}
        self._stop = threading.Event()
        self._last_judgment_poll = 0.0
        self._judgment: Judgment | None = None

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

    def _event(self, kind: str, **fields) -> None:
        record = {"at": datetime.now(JST).isoformat(), "kind": kind, **fields}
        with self.events_path.open("a") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)

    def _write_status(self) -> None:
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.status, ensure_ascii=False, indent=1))
        tmp.replace(self.status_path)

    # -- guards ------------------------------------------------------------
    def _daily(self) -> dict:
        today = datetime.now(JST).date().isoformat()
        if self.state["daily"].get("date") != today:
            self.state["daily"] = {"date": today, "realized_pips": 0.0}
        return self.state["daily"]

    def entry_block_reason(self, judgment: Judgment | None,
                           market_open: bool,
                           now: datetime | None = None) -> str:
        now = now or datetime.now(JST)
        if self.kill_path.exists():
            return "kill switch ON"
        if not market_open:
            return "market closed"
        if self.no_entry_start_hour <= now.hour < self.no_entry_end_hour:
            return f"no-entry hours ({self.no_entry_start_hour}:00-" \
                   f"{self.no_entry_end_hour}:00 JST)"
        if judgment is None:
            return "no judgment yet"
        if not judgment.is_actionable:
            return "judgment is skip"
        if not judgment.is_fresh(self.judgment_max_age_min):
            return "judgment stale"
        if self._daily()["realized_pips"] <= -self.daily_loss_limit_pips:
            return "daily loss limit reached"
        return ""

    # -- trailing ----------------------------------------------------------
    def trailing_stop_candidate(self, position: dict,
                                price: float) -> float | None:
        """New stop price if the ratchet should move, else None."""
        entry, direction = position["entry_price"], position["direction"]
        best = position.get("best_price", entry)
        if direction == "BUY":
            best = max(best, price)
            unreal_pips = (price - entry) / PIP
            candidate = best - self.trail_pips * PIP
            current = position["stop_price"]
            if unreal_pips >= self.trail_pips and candidate > current + PIP:
                return round(candidate, 3)
        else:
            best = min(best, price)
            unreal_pips = (entry - price) / PIP
            candidate = best + self.trail_pips * PIP
            current = position["stop_price"]
            if unreal_pips >= self.trail_pips and candidate < current - PIP:
                return round(candidate, 3)
        position["best_price"] = best
        return None

    # -- Saxo reconciliation ----------------------------------------------
    def _saxo_position_and_stop(self) -> tuple[dict | None, dict | None]:
        uic = self.client.resolve_uic(self.instrument)
        positions = [p for p in self.client.get_positions()
                     if p["uic"] == uic]
        orders = [o for o in self.client.get_orders() if o["uic"] == uic]
        stop_order = next((o for o in orders
                           if o["order_type"] == "Stop"), None)
        return (positions[0] if positions else None), stop_order

    def _adopt_position(self, saxo_pos: dict, stop_order: dict | None,
                        price: float) -> None:
        entry = saxo_pos["entry_price"]
        direction = saxo_pos["direction"]
        if stop_order and stop_order.get("price"):
            stop_price = float(stop_order["price"])
            stop_order_id = stop_order["order_id"]
        else:
            # Position without a stop must not persist: place one now.
            stop_price = round(entry - self.stop_pips * PIP, 3) \
                if direction == "BUY" else \
                round(entry + self.stop_pips * PIP, 3)
            self._event("stop_missing_repair", direction=direction,
                        entry_price=entry, stop_price=stop_price)
            result = self.client.place_stop_order(
                self.instrument, direction, saxo_pos["size"], stop_price)
            stop_order_id = result["order_id"]
        self.state["position"] = {
            "direction": direction, "quantity": saxo_pos["size"],
            "entry_price": entry, "stop_price": stop_price,
            "stop_order_id": stop_order_id,
            "best_price": max(entry, price) if direction == "BUY"
                          else min(entry, price),
            "opened_at": self.state.get("position", {}).get(
                "opened_at") if self.state.get("position") else
                datetime.now(JST).isoformat(),
            "judgment": (self.state.get("position") or {}).get("judgment"),
        }
        self.state["pending_entry"] = None
        self._save_state()

    def _record_exit(self, price: float, reason: str) -> None:
        position = self.state.get("position")
        if not position:
            return
        entry = position["entry_price"]
        pips = (price - entry) / PIP if position["direction"] == "BUY" \
            else (entry - price) / PIP
        self._daily()["realized_pips"] = round(
            self._daily()["realized_pips"] + pips, 1)
        self._event("exit", direction=position["direction"],
                    entry_price=entry, exit_price=price,
                    realized_pips=round(pips, 1), reason=reason,
                    approx=True)
        self.state["position"] = None
        self._save_state()

    # -- one loop iteration -------------------------------------------------
    def tick(self) -> dict:
        now = datetime.now(JST)
        if time.time() - self._last_judgment_poll >= self.judgment_poll_sec:
            self._judgment = self.feed.poll()
            self._last_judgment_poll = time.time()
        judgment = self._judgment
        quote = self.client.get_market_info(self.instrument)
        price = quote.get("mid") or quote.get("bid")
        market_open = bool(quote.get("market_open"))
        self._update_paper_comparison(judgment, quote, market_open, now)
        saxo_pos, stop_order = self._saxo_position_and_stop()

        # Position disappeared at Saxo (stop hit / closed): record exit.
        if self.state.get("position") and not saxo_pos:
            self._record_exit(price, "position closed at Saxo (stop/manual)")
        # Adopt whatever Saxo says is open (source of truth).
        if saxo_pos:
            known = self.state.get("position") or {}
            if known.get("entry_price") != saxo_pos["entry_price"] \
                    or known.get("direction") != saxo_pos["direction"]:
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

        position = self.state.get("position")
        block = ""
        if position and market_open:
            # Judgment flip -> close now, cancel leftover stop.
            if judgment and judgment.is_actionable \
                    and judgment.is_fresh(self.judgment_max_age_min) \
                    and judgment.judgment.upper() != position["direction"]:
                result = self.client.close_position(
                    instrument=self.instrument)
                if stop_order:
                    try:
                        self.client.cancel_order(stop_order["order_id"])
                    except SaxoError:
                        pass
                self._event("close_on_flip", order_id=result["order_id"],
                            judgment=judgment.judgment)
                self._record_exit(price, "judgment flip")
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
                self._save_state()
        elif not position:
            block = self.entry_block_reason(judgment, market_open, now)
            pending = self.state.get("pending_entry")
            if pending and not saxo_pos and not stop_order:
                # A previous entry attempt left nothing at Saxo; clear it
                # after 10 minutes so a fresh judgment can enter again.
                started = datetime.fromisoformat(pending["at"])
                if now - started > timedelta(minutes=10):
                    self.state["pending_entry"] = None
                    self._save_state()
                    pending = None
            if not block and not pending and not saxo_pos \
                    and not stop_order:
                self._enter(judgment, quote)
                position = self.state.get("position")
            elif not block and (saxo_pos or stop_order or pending):
                block = "existing position/order (duplicate prevention)"

        unreal = None
        if position and price:
            unreal = round(((price - position["entry_price"]) / PIP
                            if position["direction"] == "BUY"
                            else (position["entry_price"] - price) / PIP), 1)
        self.status = {
            "running": True,
            "updated_at": now.isoformat(),
            "environment": self.client.environment,
            "instrument": self.instrument,
            "price": price, "bid": quote.get("bid"), "ask": quote.get("ask"),
            "market_open": market_open,
            "quote_updated_at": quote.get("last_updated"),
            "judgment": {
                "judgment": judgment.judgment if judgment else None,
                "confidence": judgment.confidence if judgment else "",
                "headline": judgment.headline if judgment else "",
                "reasons": judgment.reasons if judgment else [],
                "cautions": judgment.cautions if judgment else [],
                "updated_at": judgment.updated_at.isoformat()
                if judgment and judgment.updated_at else None,
                "age_minutes": round(judgment.age_minutes(), 1)
                if judgment and judgment.age_minutes() is not None else None,
                "feed_error": self.feed.last_error,
            },
            "position": ({**position, "unrealized_pips": unreal}
                         if position else None),
            "entry_block_reason": block,
            "comparison": self._comparison_status(price),
            "kill_switch": self.kill_path.exists(),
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
        self.paper_hayachan.on_signal(
            hayachan_signal, bid, ask, now,
            reason=judgment.headline if judgment else "",
            guards_ok=guards_ok)
        self.paper_ai.on_signal(
            ai_signal, bid, ask, now,
            reason=self.ai_strategy.last_signal.get("reasoning", ""),
            guards_ok=guards_ok)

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
            "rules": {"quantity": self.quantity,
                      "stop_pips": self.stop_pips, "take_profit": None,
                      "trail_pips": self.trail_pips,
                      "daily_loss_limit_pips":
                          self.daily_loss_limit_pips,
                      "fills": "live bid/ask (spread included)"},
        }

    def _enter(self, judgment: Judgment, quote: dict) -> None:
        direction = judgment.judgment.upper()
        ref = quote["ask"] if direction == "BUY" else quote["bid"]
        stop_price = round(ref - self.stop_pips * PIP, 3) \
            if direction == "BUY" else round(ref + self.stop_pips * PIP, 3)
        # Record intent before ordering so a crash cannot double-enter.
        self.state["pending_entry"] = {
            "at": datetime.now(JST).isoformat(), "direction": direction,
            "reference_price": ref, "stop_price": stop_price,
            "judgment_updated_at": judgment.updated_at.isoformat()
            if judgment.updated_at else None,
        }
        self._save_state()
        result = self.client.open_position(
            self.instrument, direction, self.quantity,
            stop_loss=stop_price)  # no take-profit, by design
        self._event("entry", direction=direction, quantity=self.quantity,
                    reference_price=ref, stop_price=stop_price,
                    order_id=result["order_id"],
                    judgment_confidence=judgment.confidence,
                    headline=judgment.headline)
        # Read back from Saxo (source of truth) on the next tick; keep the
        # pending marker until the position is adopted.

    # -- run loop + dashboard ----------------------------------------------
    def run(self, dashboard_port: int = 8765) -> None:
        account = self.client.get_account_info()
        self._event("engine_start", environment=self.client.environment,
                    account_currency=account.get("currency"),
                    balance=account.get("balance"))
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
<tbody id="comparison"></tbody></table><small id="aiSignal"></small></div>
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
      ((cmp.ai_legacy||{}).signal||{}).direction);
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
