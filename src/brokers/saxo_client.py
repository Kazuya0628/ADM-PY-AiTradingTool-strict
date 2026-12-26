"""Saxo Bank OpenAPI broker client (SIM by default, LIVE opt-in).

Replaces the OANDA / Twelve Data connection. Standard library only, so the
realtime engine runs anywhere Python 3.10+ runs (no pandas/flask needed).

Auth modes (SAXO_AUTH):
  - "muse"  : Muse custom-connector surrogate credential. Used when the app
              runs on the Muse VM; the real OAuth token never touches disk.
              Connector id via SAXO_MUSE_CONNECTOR
              (SIM: custom.saxo-openapi-sim / LIVE: custom.saxo-openapi).
  - "oauth" : standalone OAuth2 refresh-token flow for a user's own server.
              Needs SAXO_APP_KEY / SAXO_APP_SECRET / SAXO_REFRESH_TOKEN.
              Rotated refresh tokens are persisted to SAXO_TOKEN_FILE.
  - "token" : SAXO_ACCESS_TOKEN bearer token (short-lived, for smoke tests).

Environment (SAXO_ENV): "sim" (default, virtual funds) or "live".
Live trading additionally requires SAXO_LIVE_CONFIRM=I_UNDERSTAND_LIVE_TRADING
so a stray env change can never silently switch to real money.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

BASES = {
    "sim": "https://gateway.saxobank.com/sim/openapi",
    "live": "https://gateway.saxobank.com/openapi",
}
TOKEN_URLS = {
    "sim": "https://sim.logonvalidation.net/token",
    "live": "https://live.logonvalidation.net/token",
}
# Well-known Saxo Uics for spot FX (resolved via API for anything else).
KNOWN_UICS = {"USD_JPY": 42, "USDJPY": 42}
LIVE_CONFIRM_VALUE = "I_UNDERSTAND_LIVE_TRADING"

Transport = Callable[[str, str, dict | None, dict], tuple[int, dict]]


class SaxoError(RuntimeError):
    """Saxo API returned an error or the client is misconfigured."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any) -> None:
        raise SaxoError("redirect refused; verify the endpoint")


def _urllib_transport(method: str, url: str, body: dict | None,
                      headers: dict) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    for key, value in headers.items():
        req.add_header(key, value)
    if data:
        req.add_header("Content-Type", "application/json")
    opener = urllib.request.build_opener(_NoRedirect())
    try:
        with opener.open(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode() or "{}")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read().decode() or "{}")
        except Exception:
            return exc.code, {}


class SaxoClient:
    """Saxo OpenAPI client implementing the repo's BrokerClient surface."""

    def __init__(
        self,
        environment: str = "sim",
        auth: str = "muse",
        connector_id: str = "custom.saxo-openapi-sim",
        app_key: str = "",
        app_secret: str = "",
        refresh_token: str = "",
        access_token: str = "",
        token_file: str = "",
        transport: Transport | None = None,
    ) -> None:
        self.environment = environment.lower()
        if self.environment not in BASES:
            raise SaxoError(f"SAXO_ENV must be sim or live, got {environment!r}")
        if self.environment == "live" and \
                os.getenv("SAXO_LIVE_CONFIRM", "") != LIVE_CONFIRM_VALUE:
            raise SaxoError(
                "live environment refused: set "
                f"SAXO_LIVE_CONFIRM={LIVE_CONFIRM_VALUE} to enable real-money "
                "trading explicitly")
        self.auth = auth.lower()
        self.connector_id = connector_id
        self.app_key = app_key
        self.app_secret = app_secret
        self.refresh_token = refresh_token
        self._access_token = access_token
        self._token_expires_at = 0.0
        self.token_file = token_file
        self.base = BASES[self.environment]
        self._transport = transport or _urllib_transport
        self._account_key: str | None = None
        self._uic_cache: dict[str, int] = dict(KNOWN_UICS)
        if self.token_file and Path(self.token_file).exists():
            try:
                saved = json.loads(Path(self.token_file).read_text())
                self.refresh_token = saved.get("refresh_token",
                                               self.refresh_token)
            except (OSError, ValueError):
                pass

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None,
                 connector_id: str | None = None) -> "SaxoClient":
        env = env if env is not None else dict(os.environ)
        saxo_env = env.get("SAXO_ENV", "sim").lower()
        default_connector = ("custom.saxo-openapi-sim" if saxo_env == "sim"
                             else "custom.saxo-openapi")
        return cls(
            environment=saxo_env,
            auth=env.get("SAXO_AUTH", "muse"),
            connector_id=connector_id or env.get("SAXO_MUSE_CONNECTOR")
            or default_connector,
            app_key=env.get("SAXO_APP_KEY", ""),
            app_secret=env.get("SAXO_APP_SECRET", ""),
            refresh_token=env.get("SAXO_REFRESH_TOKEN", ""),
            access_token=env.get("SAXO_ACCESS_TOKEN", ""),
            token_file=env.get("SAXO_TOKEN_FILE", ""),
        )

    # -- low level ---------------------------------------------------------
    def _oauth_access_token(self) -> str:
        if self._access_token and time.time() < self._token_expires_at - 60:
            return self._access_token
        if not (self.app_key and self.app_secret and self.refresh_token):
            raise SaxoError(
                "oauth auth needs SAXO_APP_KEY, SAXO_APP_SECRET and "
                "SAXO_REFRESH_TOKEN")
        basic = base64.b64encode(
            f"{self.app_key}:{self.app_secret}".encode()).decode()
        form = urllib.parse.urlencode({
            "grant_type": "refresh_token",
            "refresh_token": self.refresh_token,
        }).encode()
        req = urllib.request.Request(TOKEN_URLS[self.environment], data=form,
                                     method="POST")
        req.add_header("Authorization", f"Basic {basic}")
        req.add_header("Content-Type", "application/x-www-form-urlencoded")
        opener = urllib.request.build_opener(_NoRedirect())
        try:
            with opener.open(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode() or "{}")
        except urllib.error.HTTPError as exc:
            raise SaxoError(f"token refresh failed: HTTP {exc.code}") from exc
        self._access_token = payload["access_token"]
        self._token_expires_at = time.time() + int(payload.get("expires_in", 1200))
        new_refresh = payload.get("refresh_token")
        if new_refresh and new_refresh != self.refresh_token:
            self.refresh_token = new_refresh
            if self.token_file:
                path = Path(self.token_file)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"refresh_token": new_refresh}))
                path.chmod(0o600)
        return self._access_token

    def call(self, method: str, path: str,
             body: dict | None = None) -> dict:
        """Call the Saxo API; raise SaxoError on non-2xx."""
        url = self.base + path
        if self.auth == "muse":
            return self._call_muse(method, url, body)
        headers: dict[str, str] = {}
        if self.auth == "oauth":
            headers["Authorization"] = f"Bearer {self._oauth_access_token()}"
        elif self.auth == "token":
            if not self._access_token:
                raise SaxoError("token auth needs SAXO_ACCESS_TOKEN")
            headers["Authorization"] = f"Bearer {self._access_token}"
        else:
            raise SaxoError(f"unknown SAXO_AUTH {self.auth!r}")
        status, payload = self._transport(method, url, body, headers)
        if status >= 300:
            raise SaxoError(f"{method} {path} -> HTTP {status}: "
                            f"{json.dumps(payload)[:300]}")
        return payload

    def _call_muse(self, method: str, url: str,
                   body: dict | None) -> dict:
        import sys
        sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
        from dynamic_credentials import (add_surrogate_to_request,
                                         read_json_response)
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        if data:
            req.add_header("Content-Type", "application/json")
        add_surrogate_to_request(req, self.connector_id,
                                 allowed_hosts=["gateway.saxobank.com"])
        opener = urllib.request.build_opener(_NoRedirect())
        try:
            with opener.open(req, timeout=30) as resp:
                return read_json_response(resp)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            raise SaxoError(f"{method} {url} -> HTTP {exc.code}: {detail}") \
                from exc

    # -- BrokerClient surface ----------------------------------------------
    def connect(self) -> bool:
        try:
            self.account_key()
            return True
        except SaxoError:
            return False

    def disconnect(self) -> None:
        self._account_key = None

    def ensure_session(self) -> None:
        self.account_key()

    def account_key(self) -> str:
        if not self._account_key:
            data = self.call("GET", "/port/v1/accounts/me").get("Data", [])
            if not data:
                raise SaxoError("no Saxo account returned")
            self._account_key = data[0]["AccountKey"]
            self._account = data[0]
        return self._account_key

    def get_account_info(self) -> dict:
        self.account_key()
        bal = self.call("GET", "/port/v1/balances/me")
        return {
            "account_id": getattr(self, "_account", {}).get("AccountId"),
            "account_name": getattr(self, "_account", {}).get("AccountId"),
            "balance": bal.get("CashBalance", 0),
            "available": bal.get("MarginAvailableForTrading", 0),
            "unrealized_pl": bal.get("UnrealizedPositionsValue", 0),
            "nav": bal.get("TotalValue", 0),
            "currency": bal.get("Currency", ""),
            "environment": self.environment,
        }

    def resolve_uic(self, instrument: str) -> int:
        key = instrument.upper()
        if key in self._uic_cache:
            return self._uic_cache[key]
        keyword = key.replace("_", "")
        query = urllib.parse.urlencode(
            {"Keywords": keyword, "AssetTypes": "FxSpot"})
        data = self.call("GET", f"/ref/v1/instruments?{query}").get("Data", [])
        for item in data:
            if item.get("Symbol", "").upper() == keyword:
                self._uic_cache[key] = int(item["Identifier"])
                return self._uic_cache[key]
        raise SaxoError(f"instrument not found: {instrument}")

    def get_market_info(self, instrument: str = "USD_JPY") -> dict:
        uic = self.resolve_uic(instrument)
        query = urllib.parse.urlencode(
            {"AssetType": "FxSpot", "Uic": uic,
             "FieldGroups": "Quote,PriceInfo"})
        payload = self.call("GET", f"/trade/v1/infoprices?{query}")
        quote = payload.get("Quote", {})
        bid, ask = quote.get("Bid"), quote.get("Ask")
        return {
            "instrument": instrument,
            "uic": uic,
            "bid": bid,
            "offer": ask,
            "ask": ask,
            "mid": quote.get("Mid"),
            "spread": (ask - bid) if bid is not None and ask is not None
                      else None,
            "market_status": quote.get("MarketState"),
            "market_open": quote.get("MarketState") == "Open",
            "last_updated": payload.get("LastUpdated"),
            "delayed_by_minutes": quote.get("DelayedByMinutes"),
        }

    def get_historical_prices(self, instrument: str, resolution: str,
                              count: int = 500) -> list[dict]:
        """OHLC candles as a list of dicts (mid prices).

        resolution accepts repo names (MINUTE_5/HOUR/HOUR_4/DAY) or a Saxo
        horizon in minutes.
        """
        horizons = {"MINUTE": 1, "MINUTE_5": 5, "MINUTE_15": 15,
                    "HOUR": 60, "HOUR_4": 240, "DAY": 1440}
        horizon = horizons.get(resolution.upper(),
                               int(resolution) if resolution.isdigit() else 60)
        uic = self.resolve_uic(instrument)
        query = urllib.parse.urlencode(
            {"AssetType": "FxSpot", "Uic": uic, "Horizon": horizon,
             "Count": count})
        payload = self.call("GET", f"/chart/v3/charts?{query}")
        candles = []
        for row in payload.get("Data", []):
            def mid(name: str) -> float | None:
                bid, ask = row.get(f"{name}Bid"), row.get(f"{name}Ask")
                if bid is not None and ask is not None:
                    return (bid + ask) / 2
                return row.get(name)
            candles.append({
                "time": row.get("Time"),
                "open": mid("Open"), "high": mid("High"),
                "low": mid("Low"), "close": mid("Close"),
                "volume": row.get("Volume", 0),
            })
        return candles

    def get_positions(self) -> list[dict]:
        """Open positions, scoped to this account via AccountKey.

        The filter keeps positions of other accounts inside the auth
        scope out of reach (2026-12-26 review F15).
        """
        query = urllib.parse.urlencode({"AccountKey": self.account_key()})
        data = self.call(
            "GET", f"/port/v1/positions/me?{query}").get("Data", [])
        positions = []
        for item in data:
            base = item.get("PositionBase", {})
            view = item.get("PositionView", {})
            amount = base.get("Amount", 0)
            positions.append({
                "deal_id": str(item.get("PositionId", "")),
                "position_id": str(item.get("PositionId", "")),
                "instrument": base.get("Uic"),
                "uic": base.get("Uic"),
                "direction": "BUY" if amount > 0 else "SELL",
                "size": abs(amount),
                "amount": amount,
                "entry_price": base.get("OpenPrice"),
                "current_price": view.get("CurrentPrice"),
                "unrealized_pl": view.get("ProfitLossOnTrade"),
                "status": base.get("Status"),
            })
        return positions

    def get_open_positions(self) -> list[dict]:
        return self.get_positions()

    def get_orders(self) -> list[dict]:
        """Working orders, scoped to this account via AccountKey.

        The filter keeps orders of other accounts inside the auth scope
        out of reach (2026-12-26 review F15).
        """
        query = urllib.parse.urlencode({"AccountKey": self.account_key()})
        data = self.call(
            "GET", f"/port/v1/orders/me?{query}").get("Data", [])
        return [{
            "order_id": str(item.get("OrderId", "")),
            "direction": item.get("BuySell"),
            # orders/me calls it OpenOrderType (verified live
            # 2026-12-26); OrderType is the request-side field name.
            "order_type": item.get("OpenOrderType")
                          or item.get("OrderType"),
            "price": item.get("Price"),
            "amount": item.get("Amount"),
            "uic": item.get("Uic"),
            "status": item.get("Status"),
            "asset_type": item.get("AssetType"),
            "related_open_orders": item.get("RelatedOpenOrders", []),
        } for item in data]

    def open_position(self, epic: str, direction: str, size: float,
                      order_type: str = "MARKET", stop_loss: float = 0,
                      take_profit: float = 0,
                      trailing_stop: bool = False) -> dict:
        """Market order. A stop-loss related order is mandatory here:
        this system never enters without one (owner instruction)."""
        if not stop_loss:
            raise SaxoError("refusing to open a position without a stop-loss")
        direction = direction.upper()
        if direction not in ("BUY", "SELL"):
            raise SaxoError(f"direction must be BUY or SELL, got {direction}")
        uic = self.resolve_uic(epic)
        opp = "Sell" if direction == "BUY" else "Buy"
        related = [{
            "BuySell": opp, "OrderPrice": round(stop_loss, 3),
            "OrderType": "Stop", "ManualOrder": False,
            "OrderDuration": {"DurationType": "GoodTillCancel"},
        }]
        if take_profit:
            related.append({
                "BuySell": opp, "OrderPrice": round(take_profit, 3),
                "OrderType": "Limit", "ManualOrder": False,
                "OrderDuration": {"DurationType": "GoodTillCancel"},
            })
        body = {
            "AccountKey": self.account_key(),
            "Amount": int(size),
            "BuySell": direction.capitalize(),
            "OrderType": "Market",
            "ManualOrder": False,
            "Uic": uic,
            "AssetType": "FxSpot",
            "OrderDuration": {"DurationType": "DayOrder"},
            "Orders": related,
        }
        payload = self.call("POST", "/trade/v2/orders", body)
        return {"success": True, "deal_id": str(payload.get("OrderId", "")),
                "order_id": str(payload.get("OrderId", "")),
                "stop_loss": stop_loss, "take_profit": take_profit or None,
                "response": payload}

    def close_position(self, deal_id: str = "",
                       instrument: str = "USD_JPY") -> dict:
        """Close the open position on the instrument with a market order."""
        uic = self.resolve_uic(instrument)
        positions = [p for p in self.get_positions() if p["uic"] == uic]
        if not positions:
            raise SaxoError("no open position to close")
        pos = positions[0]
        opp = "Sell" if pos["direction"] == "BUY" else "Buy"
        body = {
            "AccountKey": self.account_key(),
            "Amount": int(pos["size"]),
            "BuySell": opp,
            "OrderType": "Market",
            "ManualOrder": False,
            "Uic": uic,
            "AssetType": "FxSpot",
            "OrderDuration": {"DurationType": "DayOrder"},
        }
        payload = self.call("POST", "/trade/v2/orders", body)
        return {"success": True, "order_id": str(payload.get("OrderId", "")),
                "closed_direction": pos["direction"],
                "entry_price": pos["entry_price"], "response": payload}

    def update_position(self, deal_id: str,
                        stop_level: float | None = None,
                        limit_level: float | None = None,
                        epic: str = "") -> bool:
        """Move an existing stop/limit order (deal_id = Saxo OrderId)."""
        price = stop_level if stop_level is not None else limit_level
        if price is None:
            raise SaxoError("update_position needs stop_level or limit_level")
        # Saxo PATCH requires the entire order structure; a partial
        # {"Orders": [...]} body is rejected with
        # "'Order Type' must not be empty" (observed 2026-12-23).
        existing = next((o for o in self.get_orders()
                         if o["order_id"] == str(deal_id)), None)
        if existing is None:
            raise SaxoError(f"order {deal_id} not found for update")
        order_type = "Stop" if stop_level is not None else "Limit"
        # Amount is mandatory in the PATCH body; if the order listing
        # omitted it, fall back to the open position size on the same
        # Uic instead of raising TypeError (2026-12-26 review F26).
        amount = existing.get("amount")
        if amount is None:
            for pos in self.get_positions():
                if pos.get("uic") == existing.get("uic"):
                    amount = pos.get("size")
                    break
        if amount is None:
            raise SaxoError(f"order {deal_id} has no Amount to PATCH")
        body = {
            "AccountKey": self.account_key(),
            "Amount": int(amount),
            "BuySell": existing["direction"],
            "OrderType": order_type,
            "OrderPrice": round(price, 3),
            "OrderId": str(deal_id),
            "Uic": existing["uic"],
            "AssetType": existing.get("asset_type") or "FxSpot",
            "ManualOrder": False,
            "OrderDuration": {"DurationType": "GoodTillCancel"},
        }
        self.call("PATCH", "/trade/v2/orders", body)
        return True

    def place_stop_order(self, instrument: str, direction: str,
                         size: float, stop_price: float) -> dict:
        """Standalone stop order (repair path for a position lacking one).
        direction is the position side; the stop trades the opposite way."""
        opp = "Sell" if direction.upper() == "BUY" else "Buy"
        body = {
            "AccountKey": self.account_key(),
            "Amount": int(size),
            "BuySell": opp,
            "OrderType": "Stop",
            "OrderPrice": round(stop_price, 3),
            "ManualOrder": False,
            "Uic": self.resolve_uic(instrument),
            "AssetType": "FxSpot",
            "OrderDuration": {"DurationType": "GoodTillCancel"},
        }
        payload = self.call("POST", "/trade/v2/orders", body)
        return {"success": True,
                "order_id": str(payload.get("OrderId", "")),
                "response": payload}

    def cancel_order(self, order_id: str) -> bool:
        query = urllib.parse.urlencode({"AccountKey": self.account_key()})
        self.call("DELETE", f"/trade/v2/orders/{order_id}?{query}")
        return True
