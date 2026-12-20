"""Legacy AI strategy (Gemini chart analysis) as a comparison signal.

Wraps the existing AIChartAnalyzer (chart image -> Gemini -> pattern
signal) so it can run side by side with はやちゃん's supervisor-monitor
judgment on USD/JPY, under identical paper-trading rules.

The Google SDK is bypassed: GeminiRestModel speaks the Gemini REST API
directly and is injected as analyzer._model. Auth:
  - GEMINI_AUTH=muse (default when no API key): Muse custom-connector
    surrogate (custom.gemini); no token on disk. VM operation.
  - GEMINI_API_KEY set: sent as the x-goog-api-key header (own server).
  Note: a Google AI Pro subscription does not include API usage; the
  API is billed separately (free tier / monthly Cloud credits).

pandas / the analyzer are imported lazily inside refresh() so the
stdlib realtime engine path never breaks if the heavy deps are absent;
any failure lands in last_signal["error"] with direction "skip".
"""

from __future__ import annotations

import base64
import io
import json
import os
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

JST = timezone(timedelta(hours=9))
GEMINI_HOST = "generativelanguage.googleapis.com"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused; verify the endpoint")


class GeminiRestModel:
    """Drop-in for the SDK model: generate_content([prompt, image])."""

    def __init__(self, model: str | None = None,
                 api_key: str | None = None,
                 auth: str | None = None) -> None:
        self.model = model or os.getenv("GEMINI_MODEL",
                                        "gemini-3.5-flash-lite")
        self.api_key = api_key if api_key is not None \
            else os.getenv("GEMINI_API_KEY", "")
        self.auth = (auth or os.getenv("GEMINI_AUTH", "")).lower() \
            or ("api_key" if self.api_key else "muse")

    def generate_content(self, parts: list) -> SimpleNamespace:
        payload_parts = []
        for part in parts:
            if isinstance(part, str):
                payload_parts.append({"text": part})
            else:  # PIL.Image (or anything with .save)
                buf = io.BytesIO()
                part.save(buf, format="PNG")
                payload_parts.append({"inline_data": {
                    "mime_type": "image/png",
                    "data": base64.b64encode(buf.getvalue()).decode(),
                }})
        body = json.dumps(
            {"contents": [{"parts": payload_parts}]}).encode()
        url = (f"https://{GEMINI_HOST}/v1beta/models/"
               f"{self.model}:generateContent")
        req = urllib.request.Request(url, data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        if self.auth == "muse":
            import sys
            sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
            from dynamic_credentials import add_surrogate_to_request
            add_surrogate_to_request(req, "custom.gemini",
                                     allowed_hosts=[GEMINI_HOST])
        elif self.api_key:
            req.add_header("x-goog-api-key", self.api_key)
        else:
            raise RuntimeError(
                "Gemini auth not configured: set GEMINI_AUTH=muse or "
                "GEMINI_API_KEY")
        opener = urllib.request.build_opener(_NoRedirect())
        try:
            with opener.open(req, timeout=120) as resp:
                payload = json.loads(resp.read().decode() or "{}")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            raise RuntimeError(
                f"Gemini API HTTP {exc.code}: {detail}") from exc
        texts = []
        for candidate in payload.get("candidates", []) or []:
            for part in (candidate.get("content", {}) or {}).get(
                    "parts", []) or []:
                if part.get("text"):
                    texts.append(part["text"])
        return SimpleNamespace(text="".join(texts))


class LegacyAIStrategy:
    """Hourly Gemini chart signal for USD/JPY (legacy AI strategy)."""

    def __init__(self, client, interval_sec: float | None = None,
                 confidence_threshold: float | None = None,
                 model=None) -> None:
        self.client = client
        self.interval_sec = interval_sec if interval_sec is not None \
            else float(os.getenv("AI_STRATEGY_INTERVAL_SEC", "3600"))
        self.confidence_threshold = confidence_threshold \
            if confidence_threshold is not None else float(
                os.getenv("AI_CONFIDENCE_THRESHOLD", "55"))
        self._model = model  # injectable for tests
        self.last_signal: dict = {
            "direction": "skip", "confidence": None, "reasoning": "",
            "pattern": None, "updated_at": None, "error": "",
        }
        self._last_refresh_at: datetime | None = None
        self._refreshing = threading.Lock()

    # -- signal production -------------------------------------------------
    def refresh(self, now: datetime | None = None) -> dict:
        """Fetch H1 candles, run Gemini chart analysis, store signal."""
        now = now or datetime.now(JST)
        try:
            candles = self.client.get_historical_prices(
                "USD_JPY", "HOUR", 200)
            df = self._to_dataframe(candles)
            from src.strategies.ai_analyzer import AIChartAnalyzer
            analyzer = AIChartAnalyzer(
                api_key="",
                config={"model": os.getenv("GEMINI_MODEL",
                                           "gemini-3.5-flash-lite")})
            analyzer._model = self._model or GeminiRestModel()
            signal = analyzer.analyze_chart(
                df=df, pair_name="USD/JPY", timeframe="H1")
            direction = str(getattr(signal.direction, "value",
                                    signal.direction)).upper()
            confidence = float(signal.confidence or 0)
            mapped = direction.lower() if direction in ("BUY", "SELL") \
                and confidence >= self.confidence_threshold else "skip"
            self.last_signal = {
                "direction": mapped,
                "raw_direction": direction.lower(),
                "confidence": confidence,
                "reasoning": signal.reasoning or "",
                "pattern": str(getattr(signal.pattern, "value",
                                       signal.pattern)),
                "updated_at": now.isoformat(),
                "error": "",
            }
        except Exception as exc:  # never break the engine loop
            self.last_signal = {
                "direction": "skip", "confidence": None, "reasoning": "",
                "pattern": None, "updated_at": now.isoformat(),
                "error": f"{type(exc).__name__}: {exc}"[:300],
            }
        self._last_refresh_at = now
        return self.last_signal

    @staticmethod
    def _to_dataframe(candles: list[dict]):
        import pandas as pd
        df = pd.DataFrame(candles)
        if df.empty:
            raise ValueError("no candles returned from Saxo")
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.set_index("time").sort_index()
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["open", "high", "low", "close"])
        # Saxo FX candles carry no volume; mplfinance then drops panel 1
        # while the RSI addplot hard-codes panel 2, breaking chart render.
        if not df["volume"].fillna(0).sum() > 0:
            df["volume"] = 1.0
        # Indicators the chart renderer overlays (SMA / Bollinger / RSI).
        close = df["close"]
        for window in (20, 50, 200):
            df[f"sma_{window}"] = close.rolling(
                window, min_periods=1).mean()
        mid = close.rolling(20, min_periods=1).mean()
        std = close.rolling(20, min_periods=2).std().fillna(0)
        df["bb_upper"] = mid + 2 * std
        df["bb_lower"] = mid - 2 * std
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14, min_periods=1).mean()
        loss = (-delta.clip(upper=0)).rolling(14, min_periods=1).mean()
        df["rsi"] = (100 - 100 / (1 + gain / loss.replace(
            0, float("nan")))).fillna(50.0)
        return df

    def maybe_refresh(self, now: datetime | None = None) -> bool:
        """Start a background refresh if due. Returns True if started."""
        now = now or datetime.now(JST)
        if self._last_refresh_at is not None and (
                now - self._last_refresh_at).total_seconds() \
                < self.interval_sec:
            return False
        if not self._refreshing.acquire(blocking=False):
            return False

        def _run() -> None:
            try:
                self.refresh(now)
            finally:
                self._refreshing.release()

        threading.Thread(target=_run, daemon=True,
                         name="ai-strategy-refresh").start()
        return True

    def current_direction(self, now: datetime | None = None) -> str:
        """Signal direction if fresh (< interval*1.5), else skip."""
        now = now or datetime.now(JST)
        if self._last_refresh_at is None:
            return "skip"
        age = (now - self._last_refresh_at).total_seconds()
        if age > self.interval_sec * 1.5:
            return "skip"
        return self.last_signal.get("direction", "skip")
