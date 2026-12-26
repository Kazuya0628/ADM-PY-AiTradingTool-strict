"""Coverage tests for src/strategies (AI analyzer, Groq reviewer,
consensus, strategy engine, pattern detector, MA cross).

Gemini/Groq clients are mocked; no network and no API keys are used.
"""

from __future__ import annotations

import io
import json
import sys
import time
import types
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.domain.enums import ConsensusMode
from src.strategies.ai_analyzer import AIChartAnalyzer
from src.strategies.consensus_engine import (
    ConsensusEngine,
    ConsensusResult,
    ConsensusVote,
)
from src.strategies.groq_reviewer import GroqReviewer
from src.strategies.ma_cross import MovingAverageCrossStrategy
from src.strategies.pattern_detector import (
    PatternDetector,
    PatternSignal,
    PatternType,
    SignalDirection,
)
from src.strategies.strategy_engine import StrategyEngine, TradeSignal

BUY, SELL, NONE = SignalDirection.BUY, SignalDirection.SELL, SignalDirection.NONE


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def ohlc(prices, volume=1000.0, **extra_cols) -> pd.DataFrame:
    close = np.asarray(prices, dtype=float)
    df = pd.DataFrame({
        "open": close,
        "high": close + 0.5,
        "low": close - 0.5,
        "close": close,
        "volume": volume,
    })
    for name, values in extra_cols.items():
        df[name] = values
    df.index = pd.date_range("2024-01-01", periods=len(close), freq="4h")
    return df


def anchor_prices(anchors, n):
    """Piecewise-linear close prices through (index, price) anchors."""
    idx = [a[0] for a in anchors]
    val = [a[1] for a in anchors]
    return np.interp(np.arange(n), idx, val)


def png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
    return buf.getvalue()


class FakeGeminiModel:
    """Queue of response texts / exceptions for generate_content."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def generate_content(self, parts):
        self.calls.append(parts)
        outcome = self.outcomes.pop(0) if self.outcomes else "{}"
        if isinstance(outcome, Exception):
            raise outcome
        if outcome is None:
            return None
        return types.SimpleNamespace(text=outcome)


def make_analyzer(outcomes=(), config=None) -> AIChartAnalyzer:
    analyzer = AIChartAnalyzer("", config or {})
    analyzer._model = FakeGeminiModel(outcomes)
    analyzer._save_audit_chart = lambda *a, **k: None  # keep repo clean
    return analyzer


class FakeGroqClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.calls.append(kwargs)
                outcome = outer.outcomes.pop(0) if outer.outcomes else "{}"
                if isinstance(outcome, Exception):
                    raise outcome
                msg = types.SimpleNamespace(content=outcome)
                return types.SimpleNamespace(
                    choices=[types.SimpleNamespace(message=msg)])

        self.chat = types.SimpleNamespace(completions=_Completions())


def make_groq(outcomes=(), **kwargs) -> GroqReviewer:
    return GroqReviewer(client=FakeGroqClient(outcomes), **kwargs)


def signal(direction=BUY, confidence=80.0, pattern=PatternType.DOUBLE_BOTTOM,
           **kw) -> PatternSignal:
    defaults = dict(entry_price=100.0, stop_loss=95.0, take_profit=110.0)
    defaults.update(kw)
    return PatternSignal(pattern, direction, confidence, **defaults)


SENTIMENT = {
    "economic_calendar": [
        {"date": "2024-01-02", "time": "10:00", "currency": "USD",
         "event": "CPI", "forecast": "3.0", "previous": "2.9"},
    ],
    "fx_news": {"usd": [
        {"age_hours": 5, "title": "old news"},
        {"age_hours": 1, "title": "fresh news"},
    ]},
    "reddit": [{"score": 42, "title": "yen discussion"}],
}

INDICATORS = {"atr": 0.5, "adx": 30, "rsi": 55, "price": 150.0,
              "ma20": 149.0, "ma200": 140.0, "bb_width": 0.02}


# ----------------------------------------------------------------------
# AIChartAnalyzer: init / chart image
# ----------------------------------------------------------------------

class TestAIAnalyzerInit:
    def test_no_api_key_no_model(self):
        analyzer = AIChartAnalyzer("")
        assert analyzer._model is None
        assert analyzer._cache == {}

    def test_init_model_with_fake_genai(self, monkeypatch):
        seen = {}

        class FakeModel:
            def __init__(self, name):
                seen["model"] = name

        fake = types.ModuleType("google.generativeai")
        fake.configure = lambda api_key: seen.update(key=api_key)
        fake.GenerativeModel = FakeModel
        google_pkg = types.ModuleType("google")
        google_pkg.generativeai = fake
        monkeypatch.setitem(sys.modules, "google", google_pkg)
        monkeypatch.setitem(sys.modules, "google.generativeai", fake)
        analyzer = AIChartAnalyzer("dummy-key", {"model": "gemini-test"})
        assert isinstance(analyzer._model, FakeModel)
        assert seen == {"key": "dummy-key", "model": "gemini-test"}

    def test_init_model_failure(self, monkeypatch):
        fake = types.ModuleType("google.generativeai")

        def boom(api_key):
            raise RuntimeError("bad key")

        fake.configure = boom
        google_pkg = types.ModuleType("google")
        google_pkg.generativeai = fake
        monkeypatch.setitem(sys.modules, "google", google_pkg)
        monkeypatch.setitem(sys.modules, "google.generativeai", fake)
        analyzer = AIChartAnalyzer("dummy-key")
        assert analyzer._model is None


class TestChartImage:
    def _df(self, n=80, **cols):
        close = np.linspace(100, 110, n) + np.sin(np.arange(n) / 5)
        return ohlc(close, **cols)

    def test_full_indicators(self):
        n = 80
        df = self._df(
            sma_20=np.linspace(99, 109, n), sma_50=np.linspace(98, 108, n),
            sma_200=np.linspace(95, 105, n),
            bb_upper=np.linspace(102, 112, n), bb_lower=np.linspace(98, 108, n),
            rsi=np.linspace(40, 60, n), adx=30.0,
            macd=np.linspace(-0.1, 0.1, n), macd_signal=np.zeros(n),
            macd_hist=np.linspace(-1, 1, n),
        )
        img = AIChartAnalyzer("").generate_chart_image(df, "USD/JPY", "H4")
        assert img is not None and img[:4] == b"\x89PNG"

    def test_no_indicators_no_volume(self):
        df = self._df(volume=0)
        img = AIChartAnalyzer("").generate_chart_image(
            df, include_indicators=False)
        assert img is not None

    def test_partial_indicators(self):
        df = self._df(rsi=50.0)  # RSI only, no ADX/MACD panels
        assert AIChartAnalyzer("").generate_chart_image(df) is not None

    def test_too_short_and_empty(self):
        analyzer = AIChartAnalyzer("")
        assert analyzer.generate_chart_image(self._df(5)) is None
        assert analyzer.generate_chart_image(pd.DataFrame()) is None

    def test_missing_columns_returns_none(self):
        df = pd.DataFrame({"close": np.arange(20.0)},
                          index=pd.date_range("2024-01-01", periods=20, freq="4h"))
        assert AIChartAnalyzer("").generate_chart_image(df) is None


# ----------------------------------------------------------------------
# AIChartAnalyzer: analyze_chart
# ----------------------------------------------------------------------

VALID_BUY_JSON = json.dumps({
    "signal": 1, "direction": "BUY", "pattern": "double_bottom",
    "confidence": 82,
    "trend": {"current": "BULLISH", "reversal": True,
              "strength": "strong", "evidence": "higher lows"},
    "key_levels": {"support": 98.0, "resistance": 112.0, "neckline": 105.0},
    "reasoning": "W bottom",
})


class TestAnalyzeChart:
    def test_no_model(self):
        result = AIChartAnalyzer("").analyze_chart(df=ohlc([100] * 30))
        assert not result.is_valid

    def test_rate_limited_today(self):
        analyzer = make_analyzer([VALID_BUY_JSON])
        analyzer._rate_limited_utc_date = datetime.utcnow().strftime("%Y-%m-%d")
        result = analyzer.analyze_chart(image_bytes=png_bytes())
        assert not result.is_valid
        assert analyzer._model.calls == []

    def test_no_image_no_df(self):
        analyzer = make_analyzer([VALID_BUY_JSON])
        assert not analyzer.analyze_chart().is_valid

    def test_image_generation_failure(self):
        analyzer = make_analyzer([VALID_BUY_JSON])
        assert not analyzer.analyze_chart(df=ohlc([100] * 5)).is_valid

    def test_success_and_cache_hit(self):
        analyzer = make_analyzer([VALID_BUY_JSON])
        df = ohlc(np.linspace(100, 106, 40))
        first = analyzer.analyze_chart(image_bytes=png_bytes(), df=df,
                                       pair_name="USD/JPY", timeframe="H4")
        assert first.is_valid and first.direction == BUY
        assert first.entry_price == pytest.approx(106.0)
        second = analyzer.analyze_chart(image_bytes=png_bytes(), df=df,
                                        pair_name="USD/JPY", timeframe="H4")
        assert second is first
        assert len(analyzer._model.calls) == 1

    def test_success_from_df_generates_image(self):
        analyzer = make_analyzer([VALID_BUY_JSON])
        df = ohlc(np.linspace(100, 106, 40))
        result = analyzer.analyze_chart(df=df, pair_name="USD/JPY",
                                        timeframe="H4",
                                        context_data=SENTIMENT)
        assert result.is_valid

    def test_no_signal_response(self):
        analyzer = make_analyzer(['{"signal": 0}'])
        result = analyzer.analyze_chart(image_bytes=png_bytes())
        assert not result.is_valid

    def test_empty_and_none_response(self):
        for outcome in ("", None):
            analyzer = make_analyzer([outcome])
            result = analyzer.analyze_chart(image_bytes=png_bytes())
            assert not result.is_valid

    def test_rate_limit_error_trips_breaker(self):
        analyzer = make_analyzer([RuntimeError("429 RESOURCE_EXHAUSTED")])
        result = analyzer.analyze_chart(image_bytes=png_bytes())
        assert not result.is_valid
        assert analyzer._is_rate_limited_today()

    def test_generic_error(self):
        analyzer = make_analyzer([RuntimeError("boom")])
        result = analyzer.analyze_chart(image_bytes=png_bytes())
        assert not result.is_valid
        assert not analyzer._is_rate_limited_today()

    def test_prompt_template_config(self):
        analyzer = make_analyzer([VALID_BUY_JSON],
                                 config={"prompt_template": "CUSTOM"})
        analyzer.analyze_chart(image_bytes=png_bytes())
        assert analyzer._model.calls[0][0] == "CUSTOM"


class TestParseAIResponse:
    def setup_method(self):
        self.analyzer = AIChartAnalyzer("")
        self.df = ohlc([100.0, 101.0, 102.0])

    def test_fenced_json(self):
        result = self.analyzer._parse_ai_response(
            f"```json\n{VALID_BUY_JSON}\n```", self.df)
        assert result.direction == BUY
        assert result.stop_loss == 98.0 and result.take_profit == 112.0
        assert result.extra["trend_reversal"] is True

    def test_plain_fence_and_embedded(self):
        assert self.analyzer._parse_ai_response(
            f"```\n{VALID_BUY_JSON}\n```", self.df).is_valid
        assert self.analyzer._parse_ai_response(
            f"Here is my analysis: {VALID_BUY_JSON} done", self.df).is_valid

    def test_sell_with_levels(self):
        text = json.dumps({
            "signal": 1, "direction": "SELL", "pattern": "head and shoulders",
            "confidence": 70,
            "key_levels": {"support": 90, "resistance": 110, "neckline": 100},
        })
        result = self.analyzer._parse_ai_response(text, self.df)
        assert result.direction == SELL
        assert result.pattern == PatternType.HEAD_SHOULDERS
        assert result.stop_loss == 110 and result.take_profit == 90

    def test_neckline_fallback_levels(self):
        text = json.dumps({
            "signal": 1, "direction": "BUY", "pattern": "channel_breakout",
            "confidence": 60, "key_levels": {"neckline": 99.0},
        })
        result = self.analyzer._parse_ai_response(text, self.df)
        assert result.support == 99.0 and result.resistance == 99.0
        assert result.stop_loss == 99.0 and result.take_profit == 99.0

    def test_default_levels_without_key_levels(self):
        buy = self.analyzer._parse_ai_response(json.dumps(
            {"signal": 1, "direction": "BUY", "pattern": "ma_crossover"}),
            self.df)
        assert buy.stop_loss == pytest.approx(102 * 0.99)
        assert buy.take_profit == pytest.approx(102 * 1.02)
        sell = self.analyzer._parse_ai_response(json.dumps(
            {"signal": 1, "direction": "SELL", "pattern": "double_top"}),
            self.df)
        assert sell.stop_loss == pytest.approx(102 * 1.01)
        assert sell.take_profit == pytest.approx(102 * 0.98)

    def test_unknown_pattern_and_direction(self):
        result = self.analyzer._parse_ai_response(json.dumps(
            {"signal": 1, "direction": "SIDEWAYS", "pattern": "triangle",
             "confidence": 55}), self.df)
        assert result.pattern == PatternType.NO_SIGNAL
        assert result.direction == NONE
        assert not result.is_valid

    def test_pattern_aliases(self):
        for name, expected in [
            ("inverse_head_and_shoulders", PatternType.INVERSE_HEAD_SHOULDERS),
            ("moving_average_crossover", PatternType.MA_CROSSOVER),
            ("double top", PatternType.DOUBLE_TOP),
        ]:
            result = self.analyzer._parse_ai_response(json.dumps(
                {"signal": 1, "direction": "BUY", "pattern": name}), self.df)
            assert result.pattern == expected

    def test_malformed(self):
        for text in ("not json at all", "{broken json", ""):
            result = self.analyzer._parse_ai_response(text, self.df)
            assert not result.is_valid

    def test_no_df(self):
        result = self.analyzer._parse_ai_response(VALID_BUY_JSON, None)
        assert result.entry_price == 0


class TestDefaultPrompt:
    def test_without_context(self):
        prompt = AIChartAnalyzer._default_prompt()
        assert "QUESTION 1" in prompt and "MACRO CONTEXT" not in prompt

    def test_with_context(self):
        prompt = AIChartAnalyzer._default_prompt(SENTIMENT)
        assert "MACRO CONTEXT" in prompt
        assert "fresh news" in prompt and "CPI" in prompt
        assert prompt.index("fresh news") < prompt.index("old news")

    def test_with_empty_context(self):
        prompt = AIChartAnalyzer._default_prompt(
            {"fx_news": {}, "economic_calendar": []})
        assert "None" in prompt


# ----------------------------------------------------------------------
# AIChartAnalyzer: regime / cache / evaluate / misc
# ----------------------------------------------------------------------

class TestFallbackRegime:
    def setup_method(self):
        self.analyzer = AIChartAnalyzer("")

    def test_empty_and_none(self):
        for df in (pd.DataFrame(), None):
            result = self.analyzer._fallback_regime_analysis(df)
            assert result["risk_multiplier"] == 0.8

    @pytest.mark.parametrize("atr,adx,regime,vol,risk", [
        (0.1, 45, "trending", "low", 1.0),       # strong trend, low vol
        (0.7, 30, "trending", "medium", 1.0),    # moderate trend
        (3.0, 45, "trending", "extreme", 0.8),   # trending but extreme vol
        (0.1, 10, "ranging", "low", 0.6),        # ranging low vol
        (3.0, 10, "ranging", "extreme", 0.3),    # extreme vol
        (1.5, 10, "ranging", "high", 0.5),       # high vol
        (0.7, 10, "ranging", "medium", 0.6),     # default branch
    ])
    def test_atr_adx_matrix(self, atr, adx, regime, vol, risk):
        df = ohlc([100.0] * 10, atr=atr, adx=adx)
        result = self.analyzer._fallback_regime_analysis(df)
        assert result["regime"] == regime
        assert result["volatility_level"] == vol
        assert result["risk_multiplier"] == risk

    def test_no_indicator_columns(self):
        result = self.analyzer._fallback_regime_analysis(ohlc([100.0] * 10))
        assert result["regime"] == "normal"


REGIME_JSON = json.dumps({
    "regime": "trending", "volatility_level": "low",
    "trend_strength": "strong", "risk_multiplier": 1.0,
    "confidence": 88, "reasoning": "clear trend",
})


class TestAnalyzeRegime:
    def _df(self):
        return ohlc(np.linspace(100, 110, 40), atr=0.3, adx=35.0, rsi=55.0)

    def test_no_model_fallback(self):
        result = AIChartAnalyzer("").analyze_market_regime(self._df(), "USD/JPY")
        assert result["regime"] == "trending"

    def test_success_and_cache(self):
        analyzer = make_analyzer([REGIME_JSON])
        df = self._df()
        first = analyzer.analyze_market_regime(df, "USD/JPY")
        assert first["risk_multiplier"] == 1.0
        second = analyzer.analyze_market_regime(df, "USD/JPY")
        assert second is first
        assert len(analyzer._model.calls) == 1

    def test_rate_limited_fallback(self):
        analyzer = make_analyzer([REGIME_JSON])
        analyzer._rate_limited_utc_date = datetime.utcnow().strftime("%Y-%m-%d")
        result = analyzer.analyze_market_regime(self._df(), "USD/JPY")
        assert "Indicator-based" in result["reasoning"]

    def test_image_failure_fallback(self):
        analyzer = make_analyzer([REGIME_JSON])
        result = analyzer.analyze_market_regime(ohlc([100.0] * 5), "USD/JPY")
        assert result["regime"] in ("normal", "ranging", "trending")

    def test_empty_response_fallback(self):
        analyzer = make_analyzer([""])
        result = analyzer.analyze_market_regime(self._df(), "USD/JPY")
        assert "Indicator-based" in result["reasoning"]

    def test_rate_limit_and_generic_error(self):
        for exc in (RuntimeError("quota exceeded"), RuntimeError("boom")):
            analyzer = make_analyzer([exc])
            result = analyzer.analyze_market_regime(self._df(), "USD/JPY")
            assert "Indicator-based" in result["reasoning"]


class TestParseRegime:
    def setup_method(self):
        self.analyzer = AIChartAnalyzer("")

    def test_valid_and_clamped(self):
        result = self.analyzer._parse_regime_response(json.dumps(
            {"regime": "volatile", "risk_multiplier": 5.0}))
        assert result["risk_multiplier"] == 1.0
        result = self.analyzer._parse_regime_response(json.dumps(
            {"risk_multiplier": 0.01}))
        assert result["risk_multiplier"] == 0.1

    def test_fenced_and_embedded(self):
        assert self.analyzer._parse_regime_response(
            f"```json\n{REGIME_JSON}\n```")["regime"] == "trending"
        assert self.analyzer._parse_regime_response(
            f"```\n{REGIME_JSON}\n```")["regime"] == "trending"
        assert self.analyzer._parse_regime_response(
            f"answer: {REGIME_JSON}")["regime"] == "trending"

    def test_malformed_default(self):
        result = self.analyzer._parse_regime_response("garbage")
        assert result["regime"] == "normal"
        assert result["risk_multiplier"] == 0.8


class TestCacheAndRateLimit:
    def test_cache_roundtrip_and_expiry(self):
        analyzer = AIChartAnalyzer("", {"cache_ttl_seconds": 60})
        key = analyzer._make_cache_key("chart", "USD/JPY", "H4",
                                       ohlc([100.0, 101.0]))
        assert analyzer._get_cache(key) is None
        analyzer._set_cache(key, {"x": 1})
        assert analyzer._get_cache(key) == {"x": 1}
        analyzer._cache[key]["expires_at"] = time.time() - 1
        assert analyzer._get_cache(key) is None

    def test_cache_key_without_df(self):
        analyzer = AIChartAnalyzer("")
        assert analyzer._make_cache_key("regime", "EUR/USD", "", None)
        assert analyzer._make_cache_key("regime", "EUR/USD", "",
                                        pd.DataFrame())

    def test_set_cache_evicts_stale(self):
        analyzer = AIChartAnalyzer("", {"cache_ttl_seconds": 60})
        analyzer._cache["old"] = {"result": 1, "expires_at": time.time() - 5}
        analyzer._set_cache("new", 2)
        assert "old" not in analyzer._cache

    def test_rate_limit_reset_next_day(self):
        analyzer = AIChartAnalyzer("")
        analyzer._rate_limited_utc_date = "2000-01-01"
        assert not analyzer._is_rate_limited_today()
        assert analyzer._rate_limited_utc_date == ""

    @pytest.mark.parametrize("msg,expected", [
        ("HTTP 429", True), ("RESOURCE_EXHAUSTED", True),
        ("quota exceeded", True), ("timeout", False),
    ])
    def test_handle_rate_limit(self, msg, expected):
        analyzer = AIChartAnalyzer("")
        assert analyzer._handle_rate_limit(RuntimeError(msg)) is expected


class TestEvaluatePosition:
    def _df(self):
        return ohlc(np.linspace(100, 105, 40))

    def _eval(self, analyzer, direction="BUY"):
        return analyzer.evaluate_position(
            self._df(), "USD/JPY", "H4", direction, 100.0, 105.0)

    def test_no_model_hold(self):
        result = self._eval(AIChartAnalyzer(""))
        assert result["action"] == "HOLD"

    def test_close_success_and_cache(self):
        text = json.dumps({"action": "CLOSE", "confidence": 90,
                           "direction": "SELL", "reasoning": "reversal"})
        analyzer = make_analyzer([text])
        result = self._eval(analyzer)
        assert result["action"] == "CLOSE"
        assert result["direction"] == SELL
        assert self._eval(analyzer) is result
        assert len(analyzer._model.calls) == 1

    def test_sell_position_hold(self):
        text = json.dumps({"action": "HOLD", "confidence": 60,
                           "direction": "SELL", "reasoning": "ok"})
        analyzer = make_analyzer([text])
        assert self._eval(analyzer, "SELL")["action"] == "HOLD"

    def test_rate_limited_hold(self):
        analyzer = make_analyzer(["{}"])
        analyzer._rate_limited_utc_date = datetime.utcnow().strftime("%Y-%m-%d")
        assert self._eval(analyzer)["action"] == "HOLD"
        assert analyzer._model.calls == []

    def test_image_failure_hold(self):
        analyzer = make_analyzer(["{}"])
        result = analyzer.evaluate_position(
            ohlc([100.0] * 5), "USD/JPY", "H4", "BUY", 100.0, 101.0)
        assert result["action"] == "HOLD"

    def test_empty_response_hold(self):
        analyzer = make_analyzer([""])
        assert self._eval(analyzer)["action"] == "HOLD"

    def test_errors_hold(self):
        for exc in (RuntimeError("429"), RuntimeError("boom")):
            analyzer = make_analyzer([exc])
            assert self._eval(analyzer)["action"] == "HOLD"

    def test_parse_variants(self):
        analyzer = AIChartAnalyzer("")
        buy = analyzer._parse_eval_response(
            '```json\n{"action":"close","confidence":85,"direction":"buy",'
            '"reasoning":"x"}\n```', "SELL")
        assert buy["action"] == "CLOSE" and buy["direction"] == BUY
        plain = analyzer._parse_eval_response(
            '```\n{"action":"HOLD","direction":"NONE"}\n```', "BUY")
        assert plain["direction"] == NONE
        embedded = analyzer._parse_eval_response(
            'result: {"action":"HOLD","confidence":55} end', "BUY")
        assert embedded["confidence"] == 55
        bad = analyzer._parse_eval_response("no json", "BUY")
        assert bad["action"] == "HOLD" and bad["direction"] == NONE


class TestAuditAndSaveChart:
    def test_save_audit_chart(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        AIChartAnalyzer("")._save_audit_chart(
            png_bytes(), "USD/JPY", "H4", "analysis")
        saved = list((tmp_path / "data" / "gemini_audit").rglob("*.png"))
        assert len(saved) == 1

    def test_save_audit_chart_failure_swallowed(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        # pair_name=None raises inside; must be swallowed
        AIChartAnalyzer("")._save_audit_chart(png_bytes(), None, "H4", "x")

    def test_save_chart(self, tmp_path):
        path = AIChartAnalyzer("").save_chart(
            png_bytes(), "chart.png", str(tmp_path / "charts"))
        assert (tmp_path / "charts" / "chart.png").exists()
        assert path.endswith("chart.png")


# ----------------------------------------------------------------------
# GroqReviewer
# ----------------------------------------------------------------------

class TestGroqInit:
    def test_injected_client(self):
        reviewer = make_groq()
        assert reviewer.available
        assert reviewer.daily_count == 0

    def test_no_api_key(self, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        reviewer = GroqReviewer()
        assert not reviewer.available
        assert reviewer.get_status()["available"] is False

    def test_api_key_with_fake_groq_module(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "dummy")
        fake = types.ModuleType("groq")
        fake.Groq = lambda api_key: object()
        monkeypatch.setitem(sys.modules, "groq", fake)
        assert GroqReviewer().available

    def test_api_key_import_error(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "dummy")
        monkeypatch.setitem(sys.modules, "groq", None)
        assert not GroqReviewer().available

    @pytest.mark.parametrize("configured,env,expected", [
        (50, None, 50), (0, None, 1), ("bad", None, 9999),
        (None, "30", 30), (None, "0", 1), (None, "bad", 9999),
        (None, None, 9999),
    ])
    def test_daily_limit_resolution(self, monkeypatch, configured, env, expected):
        if env is None:
            monkeypatch.delenv("GROQ_DAILY_HARD_LIMIT", raising=False)
        else:
            monkeypatch.setenv("GROQ_DAILY_HARD_LIMIT", env)
        assert GroqReviewer._resolve_daily_limit(configured) == expected


class TestGroqBudget:
    def test_counter_and_remaining(self):
        reviewer = make_groq(daily_limit=3)
        reviewer._consume_daily_call()
        reviewer._consume_daily_call()
        assert reviewer.daily_count == 2
        assert reviewer.daily_remaining == 1
        status = reviewer.get_status()
        assert status == {"available": True, "daily_used": 2,
                          "daily_hard_limit": 3, "daily_remaining": 1}

    def test_limit_reached_unavailable(self):
        reviewer = make_groq(daily_limit=1)
        reviewer._consume_daily_call()
        assert not reviewer.available
        assert reviewer.daily_remaining == 0

    def test_counter_resets_on_new_day(self):
        reviewer = make_groq(daily_limit=5)
        reviewer._consume_daily_call()
        reviewer._daily_count_utc_date = "2000-01-01"
        assert reviewer.daily_count == 0

    def test_rate_limit_breaker_and_reset(self):
        reviewer = make_groq()
        assert reviewer._handle_rate_limit(RuntimeError("429 rate_limit"))
        assert not reviewer.available
        reviewer._rate_limited_date = "2000-01-01"
        assert reviewer.available
        assert reviewer._rate_limited_date == ""

    def test_non_rate_limit_error(self):
        reviewer = make_groq()
        assert not reviewer._handle_rate_limit(RuntimeError("timeout"))
        assert reviewer.available


TRADES = [
    {"pnl": 1000, "pattern": "double_bottom"},
    {"pnl": -500, "pattern": "double_bottom"},
    {"pnl": -300, "pattern": "double_top"},
    {"pnl": -200, "pattern": "double_top"},
    {"pnl": 2000, "pattern": "channel_breakout"},
    {"pnl": 0, "pattern": "channel_breakout"},
]


class TestGroqWeeklyReview:
    def test_unavailable_adopts_proposal(self, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        result = GroqReviewer().review_weekly_performance(TRADES, 55, 60)
        assert result["approved"] and result["final_threshold"] == 60

    def test_success(self):
        reviewer = make_groq([json.dumps({
            "approved": False, "final_threshold": 58,
            "reasoning": "keep", "warnings": ["small sample"]})])
        result = reviewer.review_weekly_performance(TRADES, 55, 60, "trending")
        assert result["approved"] is False
        assert result["final_threshold"] == 58
        assert result["warnings"] == ["small sample"]
        assert reviewer.daily_count == 1

    def test_malformed_responses_fallback(self):
        for raw in ("no json here", "{broken}"):
            reviewer = make_groq([raw])
            result = reviewer.review_weekly_performance(TRADES, 55, 60)
            assert result["approved"] and result["final_threshold"] == 60

    def test_exception_fallback(self):
        reviewer = make_groq([RuntimeError("api down")])
        result = reviewer.review_weekly_performance(TRADES, 55, 50)
        assert result["approved"] and result["final_threshold"] == 50
        assert "api down" in result["reasoning"]

    def test_trade_summary(self):
        summary = make_groq()._build_trade_summary(TRADES)
        assert summary["total"] == 6
        assert summary["win_rate"] == "33.3%"
        assert summary["max_consecutive_losses"] == 3
        assert summary["pattern_stats"]["double_bottom"] == "1/2 (50%)"
        assert summary["avg_win"] == 1500
        assert summary["avg_loss"] == -333

    def test_trade_summary_empty_and_all_wins(self):
        reviewer = make_groq()
        assert reviewer._build_trade_summary([]) == {"total": 0}
        summary = reviewer._build_trade_summary(
            [{"pnl": 100}, {"pnl": 200, "pattern": "x"}])
        assert summary["profit_factor"] == 999.0
        assert summary["avg_loss"] == 0

    def test_prompt_direction(self):
        reviewer = make_groq()
        summary = reviewer._build_trade_summary(TRADES)
        assert "引き上げ" in reviewer._build_prompt(summary, 55, 60, "ranging")
        assert "引き下げ" in reviewer._build_prompt(summary, 60, 55, "ranging")


class TestGroqRegime:
    def test_unavailable_default(self, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        result = GroqReviewer().analyze_market_regime(INDICATORS, SENTIMENT)
        assert result["regime"] == "ranging"

    def test_success(self):
        reviewer = make_groq([json.dumps({
            "regime": "trending", "volatility_level": "low",
            "trend_strength": "strong", "risk_multiplier": 1.1,
            "confidence": 85, "reasoning": "trend"})])
        result = reviewer.analyze_market_regime(
            INDICATORS, SENTIMENT, "USD/JPY")
        assert result["regime"] == "trending"
        assert result["risk_multiplier"] == 1.1
        assert reviewer.daily_count == 1

    def test_rate_limit_and_generic_error_default(self):
        for exc in (RuntimeError("429"), RuntimeError("boom")):
            reviewer = make_groq([exc])
            result = reviewer.analyze_market_regime(INDICATORS, SENTIMENT)
            assert result["regime"] == "ranging"
        reviewer = make_groq([RuntimeError("429")])
        reviewer.analyze_market_regime(INDICATORS, SENTIMENT)
        assert not reviewer.available  # breaker tripped

    def test_prompt_variants(self):
        reviewer = make_groq()
        above = reviewer._build_regime_prompt(INDICATORS, SENTIMENT, "USD/JPY")
        assert "MA200上方" in above and "fresh news" in above
        assert "CPI" in above and "yen discussion" in above
        below = reviewer._build_regime_prompt(
            {**INDICATORS, "price": 130.0}, {}, "USD/JPY")
        assert "MA200下方" in below and "なし" in below
        bad = reviewer._build_regime_prompt(
            {"price": "N/A", "ma200": 0}, {}, "USD/JPY")
        assert "価格 vs MA200: N/A" in bad

    def test_parse_variants(self):
        reviewer = make_groq()
        assert reviewer._parse_regime_response("no json")["regime"] == "ranging"
        assert reviewer._parse_regime_response("{bad}")["regime"] == "ranging"
        parsed = reviewer._parse_regime_response(
            'prefix {"regime": "caution", "risk_multiplier": 0.7} suffix')
        assert parsed["regime"] == "caution"


class TestGroqDirectionalVote:
    def test_unavailable_neutral(self, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        result = GroqReviewer().get_directional_vote(
            "USD/JPY", INDICATORS, SENTIMENT)
        assert result["direction"] == NONE

    @pytest.mark.parametrize("raw,expected", [
        ('{"direction": "BUY", "confidence": 80, "reasoning": "up"}', BUY),
        ('{"direction": "SELL", "confidence": 70}', SELL),
        ('{"direction": "NEUTRAL", "confidence": 50}', NONE),
    ])
    def test_success(self, raw, expected):
        reviewer = make_groq([raw])
        result = reviewer.get_directional_vote(
            "USD/JPY", INDICATORS, SENTIMENT, "trending")
        assert result["direction"] == expected
        assert reviewer.daily_count == 1

    def test_errors_neutral(self):
        for exc in (RuntimeError("429 rate_limit"), RuntimeError("boom")):
            reviewer = make_groq([exc])
            result = reviewer.get_directional_vote(
                "USD/JPY", INDICATORS, SENTIMENT)
            assert result["direction"] == NONE

    def test_prompt_and_parse(self):
        reviewer = make_groq()
        prompt = reviewer._build_direction_prompt(
            "USD/JPY", INDICATORS, SENTIMENT, "trending")
        assert "USD/JPY" in prompt and "fresh news" in prompt
        empty = reviewer._build_direction_prompt("EUR/USD", {}, {}, "")
        assert "なし" in empty
        assert reviewer._parse_direction_response("nope")["direction"] == NONE
        assert reviewer._parse_direction_response("{bad}")["direction"] == NONE


# ----------------------------------------------------------------------
# ConsensusEngine
# ----------------------------------------------------------------------

class TestConsensus:
    def setup_method(self):
        self.engine = ConsensusEngine()

    def test_config_and_aliases(self):
        engine = ConsensusEngine({
            "three_vote_entry_threshold_initial": 58,
            "fallback_entry_threshold": 64,
            "ai_close_min_confidence": 75,
        })
        assert engine.THREE_VOTE_MIN_AVG_CONF == 58
        assert engine.FALLBACK_MIN_AVG_CONF == 64
        assert engine.CLOSE_MIN_CONF == 75
        assert self.engine.three_vote_threshold == 55.0

    def test_update_thresholds_clamped(self):
        self.engine.update_thresholds(three_vote=100, fallback=10)
        assert self.engine.three_vote_threshold == 65.0
        assert self.engine.fallback_threshold == 50.0
        self.engine.update_thresholds(three_vote=60)
        assert self.engine.three_vote_threshold == 60.0
        self.engine.update_thresholds()  # no-op

    def test_result_summary_and_fallback_flag(self):
        votes = [ConsensusVote("algorithm", BUY, 80),
                 ConsensusVote("groq", BUY, 70)]
        result = ConsensusResult(
            BUY, 75, votes=votes, consensus_reached=True, agree_count=2,
            total_votes=2, mode=ConsensusMode.FALLBACK_TWO_VOTE)
        assert result.is_fallback
        assert result.summary.startswith("[2V-FB 2/2]")
        three = ConsensusResult(BUY, 75, votes=votes, agree_count=2,
                                total_votes=3)
        assert not three.is_fallback
        assert three.summary.startswith("[3V 2/3]")

    def test_algo_gatekeeper_blocks(self):
        result = self.engine.decide_entry(NONE, 0, BUY, 90, BUY, 90)
        assert not result.consensus_reached
        assert "no directional" in result.reject_reason

    def test_three_vote_unanimous_and_majority(self):
        result = self.engine.decide_entry(BUY, 80, BUY, 70, SELL, 60)
        assert result.consensus_reached and result.direction == BUY
        assert result.agree_count == 2
        result = self.engine.decide_entry(SELL, 80, SELL, 80, SELL, 80)
        assert result.consensus_reached and result.agree_count == 3

    def test_three_vote_low_confidence_rejected(self):
        result = self.engine.decide_entry(BUY, 50, BUY, 50, NONE, 50)
        assert not result.consensus_reached
        assert "Average confidence" in result.reject_reason

    def test_three_vote_no_majority_with_algo(self):
        # Gemini+Groq agree against algorithm: no consensus
        result = self.engine.decide_entry(BUY, 80, SELL, 90, SELL, 90)
        assert not result.consensus_reached
        assert result.direction == NONE
        # All different / neutral
        result = self.engine.decide_entry(BUY, 80, NONE, 50, NONE, 50)
        assert not result.consensus_reached

    def test_fallback_agree(self):
        result = self.engine.decide_entry(
            BUY, 80, NONE, 0, BUY, 70, gemini_available=False)
        assert result.consensus_reached and result.is_fallback

    def test_fallback_low_confidence(self):
        result = self.engine.decide_entry(
            BUY, 55, NONE, 0, BUY, 55, gemini_available=False)
        assert not result.consensus_reached
        assert "Fallback avg" in result.reject_reason

    def test_fallback_disagree(self):
        result = self.engine.decide_entry(
            BUY, 80, NONE, 0, SELL, 80, gemini_available=False)
        assert not result.consensus_reached
        assert "disagree" in result.reject_reason

    def test_close_phase1_log_only(self):
        result = self.engine.decide_close(BUY, SELL, 90, SELL, 85, phase=1)
        assert not result.consensus_reached
        assert result.reject_reason == "Phase 1: log only"
        assert result.agree_count == 2
        result = self.engine.decide_close(BUY, BUY, 90, NONE, 50, phase=1)
        assert result.agree_count == 0

    def test_close_phase2_confirmed(self):
        result = self.engine.decide_close(SELL, BUY, 90, BUY, 82, phase=2)
        assert result.consensus_reached and result.direction == BUY

    def test_close_phase2_stale_gemini_blocked(self):
        result = self.engine.decide_close(
            BUY, SELL, 90, SELL, 90, phase=3, gemini_fresh=False)
        assert not result.consensus_reached
        assert result.reject_reason == "Gemini analysis stale"

    def test_close_phase2_low_confidence_hold(self):
        result = self.engine.decide_close(BUY, SELL, 90, SELL, 60, phase=2)
        assert not result.consensus_reached
        assert result.direction == BUY

    def test_close_phase2_one_vote_hold(self):
        result = self.engine.decide_close(BUY, SELL, 95, BUY, 70, phase=2)
        assert not result.consensus_reached
        assert result.agree_count == 1


# ----------------------------------------------------------------------
# StrategyEngine
# ----------------------------------------------------------------------

class StubDetector:
    def __init__(self, signals):
        self._signals = signals

    def detect_all_patterns(self, df):
        return list(self._signals)


class StubAnalyzer:
    def __init__(self, result=None, exc=None):
        self._result = result
        self._exc = exc

    def analyze_chart(self, df, pair_name, timeframe, context_data=None):
        if self._exc:
            raise self._exc
        return self._result


def trend_df(direction="up", n=250):
    if direction == "up":
        close = np.linspace(100, 150, n)
    elif direction == "down":
        close = np.linspace(150, 100, n)
    else:
        close = np.full(n, 100.0)
    return ohlc(close)


def primary_df(n=60, rising=True, **cols):
    close = np.linspace(100, 110, n) if rising else np.linspace(110, 100, n)
    return ohlc(close, **cols)


TF = {"primary": "HOUR_4", "trend": "DAY"}


class TestTradeSignal:
    def test_actionable_rr_and_dict(self):
        ts = TradeSignal("EPIC", "USD/JPY", BUY, 100, 95, 115, 80,
                         PatternType.DOUBLE_BOTTOM, "HOUR_4",
                         reasoning="w", sources=["pattern_detection"])
        assert ts.is_actionable
        assert ts.risk_reward_ratio == pytest.approx(3.0)
        d = ts.to_dict()
        assert d["direction"] == "BUY" and d["rr_ratio"] == 3.0
        assert d["pattern"] == "double_bottom"

    def test_not_actionable_and_zero_risk(self):
        ts = TradeSignal("E", "P", NONE, 100, 100, 110, 90,
                         PatternType.NO_SIGNAL, "H4")
        assert not ts.is_actionable
        assert ts.risk_reward_ratio == 0
        low = TradeSignal("E", "P", BUY, 100, 95, 110, 59,
                          PatternType.DOUBLE_BOTTOM, "H4")
        assert not low.is_actionable


class TestStrategyAnalyze:
    def test_empty_mtf(self):
        engine = StrategyEngine(StubDetector([]))
        assert engine.analyze("E", "USD/JPY", {}, TF) == []

    def test_pattern_trend_aligned_mtf_confirmed(self):
        engine = StrategyEngine(StubDetector([
            signal(BUY, 70),
            signal(NONE, 0, PatternType.NO_SIGNAL),  # invalid, skipped
        ]))
        signals = engine.analyze(
            "E", "USD/JPY",
            {"trend": trend_df("up"), "primary": primary_df(),
             "secondary": primary_df()},
            TF)
        assert len(signals) == 1
        assert signals[0].confidence == pytest.approx(95)  # 70+10+15
        assert signals[0].mtf_confirmed
        assert "trend_aligned" in signals[0].sources

    def test_pattern_trend_misaligned_no_mtf(self):
        engine = StrategyEngine(StubDetector([signal(SELL, 70)]))
        signals = engine.analyze(
            "E", "USD/JPY",
            {"trend": trend_df("up"), "primary": primary_df()},
            TF, use_gemini=False)
        assert signals[0].confidence == pytest.approx(60)  # 70-10
        assert not signals[0].mtf_confirmed

    def test_ai_agrees_boost_with_reversal(self):
        ai = signal(BUY, 75, extra={"trend_reversal": True,
                                    "trend_strength": "strong",
                                    "trend_current": "BEARISH",
                                    "trend_evidence": "higher lows"})
        engine = StrategyEngine(StubDetector([signal(BUY, 70)]),
                                StubAnalyzer(ai))
        signals = engine.analyze(
            "E", "USD/JPY",
            {"trend": trend_df("down"), "primary": primary_df()}, TF)
        assert len(signals) == 1
        assert signals[0].ai_confirmed
        assert any("trend_reversal(strong)" in s for s in signals[0].sources)
        assert engine.last_ai_signal is ai

    def test_ai_independent_signal(self):
        ai = signal(SELL, 72, PatternType.DOUBLE_TOP,
                    extra={"trend_reversal": True, "trend_strength": "weak",
                           "trend_evidence": "lower highs"})
        engine = StrategyEngine(StubDetector([]), StubAnalyzer(ai))
        signals = engine.analyze(
            "E", "USD/JPY", {"primary": primary_df(rising=False)}, TF)
        assert len(signals) == 1
        assert signals[0].direction == SELL
        assert signals[0].confidence == pytest.approx(72 + 5 + 5)
        assert "Trend reversal" in signals[0].reasoning

    def test_ai_invalid_and_exception(self):
        invalid = signal(NONE, 0, PatternType.NO_SIGNAL)
        engine = StrategyEngine(StubDetector([signal(BUY, 70)]),
                                StubAnalyzer(invalid))
        signals = engine.analyze(
            "E", "USD/JPY", {"primary": primary_df()}, TF)
        assert len(signals) == 1 and not signals[0].ai_confirmed

        engine = StrategyEngine(StubDetector([signal(BUY, 70)]),
                                StubAnalyzer(exc=RuntimeError("gemini down")))
        signals = engine.analyze(
            "E", "USD/JPY", {"primary": primary_df()}, TF)
        assert len(signals) == 1
        assert engine.last_ai_signal is None

    def test_groq_consensus_confirmed_three_vote(self):
        ai = signal(BUY, 80)
        engine = StrategyEngine(StubDetector([signal(BUY, 70)]),
                                StubAnalyzer(ai))
        signals = engine.analyze(
            "E", "USD/JPY", {"primary": primary_df()}, TF,
            groq_vote={"direction": BUY, "confidence": 80})
        assert signals[0].consensus_confirmed
        assert any(s.startswith("consensus(") for s in signals[0].sources)

    def test_groq_consensus_fallback_without_gemini(self):
        engine = StrategyEngine(StubDetector([signal(BUY, 80)]))
        signals = engine.analyze(
            "E", "USD/JPY", {"primary": primary_df()}, TF,
            groq_vote={"direction": BUY, "confidence": 80},
            use_gemini=False)
        assert signals[0].consensus_confirmed

    def test_groq_consensus_rejected(self):
        engine = StrategyEngine(StubDetector([signal(BUY, 80)]))
        signals = engine.analyze(
            "E", "USD/JPY", {"primary": primary_df()}, TF,
            groq_vote={"direction": SELL, "confidence": 90},
            use_gemini=False)
        assert not signals[0].consensus_confirmed

    def test_countertrend_filter_removes(self):
        ai = signal(NONE, 0, PatternType.NO_SIGNAL)
        engine = StrategyEngine(StubDetector([signal(SELL, 80)]),
                                StubAnalyzer(ai))
        signals = engine.analyze(
            "E", "USD/JPY",
            {"trend": trend_df("up"), "primary": primary_df()}, TF)
        assert signals == []

    def test_countertrend_allowed_when_reversal_confirmed(self):
        ai = signal(SELL, 85, PatternType.DOUBLE_TOP,
                    extra={"trend_reversal": True,
                           "trend_strength": "moderate"})
        engine = StrategyEngine(StubDetector([signal(SELL, 80)]),
                                StubAnalyzer(ai))
        signals = engine.analyze(
            "E", "USD/JPY",
            {"trend": trend_df("up"), "primary": primary_df()}, TF)
        assert len(signals) == 1 and signals[0].direction == SELL

    def test_sorted_by_confidence(self):
        engine = StrategyEngine(StubDetector([
            signal(BUY, 60), signal(SELL, 90, PatternType.DOUBLE_TOP)]))
        signals = engine.analyze(
            "E", "USD/JPY", {"primary": primary_df()}, TF, use_gemini=False)
        assert [s.confidence for s in signals] == sorted(
            [s.confidence for s in signals], reverse=True)


class TestStrategyHelpers:
    def setup_method(self):
        self.engine = StrategyEngine(StubDetector([]))

    @pytest.mark.parametrize("direction,trend,expected", [
        (BUY, "BULLISH", True), (BUY, "BEARISH", False),
        (SELL, "BEARISH", True), (SELL, "BULLISH", False),
        (BUY, "NEUTRAL", True), (NONE, "BULLISH", False),
    ])
    def test_trend_alignment(self, direction, trend, expected):
        assert self.engine._check_trend_alignment(direction, trend) is expected

    def test_mtf_confirmation(self):
        up = primary_df(rising=True)
        down = primary_df(rising=False)
        assert self.engine._mtf_confirmation(
            BUY, {"primary": up, "secondary": up}, TF)
        assert self.engine._mtf_confirmation(
            SELL, {"primary": down, "secondary": down}, TF)
        assert not self.engine._mtf_confirmation(
            BUY, {"primary": up, "secondary": down}, TF)
        assert not self.engine._mtf_confirmation(
            NONE, {"primary": up, "secondary": up}, TF)
        assert not self.engine._mtf_confirmation(BUY, {"primary": up}, TF)
        assert not self.engine._mtf_confirmation(
            BUY, {"primary": up, "secondary": primary_df(10)}, TF)
        assert not self.engine._mtf_confirmation(
            BUY, {"primary": up, "secondary": pd.DataFrame()}, TF)

    def test_run_ai_analysis(self):
        assert self.engine._run_ai_analysis(primary_df(), "P", "H4") is None
        ok = StrategyEngine(StubDetector([]), StubAnalyzer(signal()))
        assert ok._run_ai_analysis(primary_df(), "P", "H4").is_valid
        invalid = StrategyEngine(
            StubDetector([]),
            StubAnalyzer(signal(NONE, 0, PatternType.NO_SIGNAL)))
        assert not invalid._run_ai_analysis(primary_df(), "P", "H4").is_valid
        boom = StrategyEngine(StubDetector([]),
                              StubAnalyzer(exc=ValueError("x")))
        assert boom._run_ai_analysis(primary_df(), "P", "H4") is None

    def test_indicator_confluence_buy(self):
        df = primary_df(rsi=30.0, macd_histogram=0.5, bb_pct=0.1)
        ts = TradeSignal("E", "P", BUY, 100, 95, 110, 70,
                         PatternType.DOUBLE_BOTTOM, "H4")
        self.engine._apply_indicator_confluence([ts], df)
        assert ts.confidence == 70 + 5 + 3 + 3

    def test_indicator_confluence_sell_and_no_bonus(self):
        df = primary_df(rsi=75.0, macd_histogram=-0.5, bb_pct=0.9)
        sell = TradeSignal("E", "P", SELL, 100, 105, 90, 70,
                           PatternType.DOUBLE_TOP, "H4")
        buy = TradeSignal("E", "P", BUY, 100, 95, 110, 70,
                          PatternType.DOUBLE_BOTTOM, "H4")
        self.engine._apply_indicator_confluence([sell, buy], df)
        assert sell.confidence == 81
        assert buy.confidence == 70

    def test_indicator_confluence_empty_and_missing_cols(self):
        ts = TradeSignal("E", "P", BUY, 100, 95, 110, 70,
                         PatternType.DOUBLE_BOTTOM, "H4")
        self.engine._apply_indicator_confluence([ts], pd.DataFrame())
        self.engine._apply_indicator_confluence([ts], primary_df())
        assert ts.confidence == 70


# ----------------------------------------------------------------------
# PatternDetector
# ----------------------------------------------------------------------

class TestPatternDetectorExtra:
    def setup_method(self):
        self.detector = PatternDetector()

    def test_detect_all_empty_short_and_disabled(self):
        assert self.detector.detect_all_patterns(pd.DataFrame()) == []
        assert self.detector.detect_all_patterns(ohlc([100.0] * 20)) == []
        disabled = PatternDetector({"enabled_patterns": []})
        assert disabled.detect_all_patterns(ohlc([100.0] * 80)) == []

    def test_detect_all_each_enabled_subset(self):
        prices = anchor_prices(
            [(0, 100), (20, 95), (35, 99), (50, 95.5), (80, 101)], 81)
        df = ohlc(prices)
        for name in ("double_bottom", "double_top",
                     "inverse_head_shoulders", "head_shoulders",
                     "channel_breakout", "ma_crossover"):
            detector = PatternDetector({"enabled_patterns": [name]})
            result = detector.detect_all_patterns(df)
            assert isinstance(result, list)

    def test_double_bottom_with_volume_and_rsi_divergence(self):
        # Equal/lower second trough + RSI higher at trough2 + volume surge
        prices = anchor_prices(
            [(0, 100), (20, 95), (35, 99), (50, 94.8), (80, 100.5)], 81)
        volume = np.full(81, 100.0)
        volume[-5:] = 300.0
        rsi = np.linspace(30, 60, 81)
        df = ohlc(prices, volume=volume, rsi=rsi)
        result = self.detector.detect_double_bottom(df)
        assert result.is_valid and result.direction == BUY
        assert result.confidence >= 80

    def test_double_bottom_near_neckline(self):
        prices = anchor_prices(
            [(0, 100), (20, 95), (35, 99), (50, 95.5), (80, 98.9)], 81)
        result = self.detector.detect_double_bottom(ohlc(prices))
        assert result.is_valid  # within 0.2% band or above neckline-0.5 high

    def test_double_bottom_rejections(self):
        d = self.detector
        assert not d.detect_double_bottom(ohlc([100.0] * 10)).is_valid
        # monotonic: fewer than 2 swing lows
        assert not d.detect_double_bottom(
            ohlc(np.linspace(100, 120, 80))).is_valid
        # troughs too close together (min distance = min_bars // 2)
        strict = PatternDetector(
            {"double_bottom": {"min_pattern_bars": 40}})
        prices = anchor_prices(
            [(0, 100), (30, 95), (36, 99), (42, 95), (80, 101)], 81)
        assert not strict.detect_double_bottom(ohlc(prices)).is_valid
        # too shallow (tight high/low so depth stays under 0.5%)
        prices = anchor_prices(
            [(0, 100), (20, 99.9), (35, 100.1), (50, 99.9), (80, 100.2)], 81)
        shallow = ohlc(prices)
        shallow["high"] = shallow["close"] + 0.01
        shallow["low"] = shallow["close"] - 0.01
        assert not d.detect_double_bottom(shallow).is_valid
        # trough levels too different
        prices = anchor_prices(
            [(0, 100), (20, 90), (35, 99), (50, 97), (80, 101)], 81)
        assert not d.detect_double_bottom(ohlc(prices)).is_valid

    def test_double_top_valid_and_near_neckline(self):
        prices = anchor_prices(
            [(0, 100), (20, 105), (35, 101), (50, 104.5), (80, 99.5)], 81)
        result = self.detector.detect_double_top(ohlc(prices))
        assert result.is_valid and result.direction == SELL
        prices = anchor_prices(
            [(0, 100), (20, 105), (35, 101), (50, 104.5), (80, 101.1)], 81)
        assert self.detector.detect_double_top(ohlc(prices)).is_valid

    def test_double_top_rejections(self):
        d = self.detector
        assert not d.detect_double_top(ohlc([100.0] * 10)).is_valid
        assert not d.detect_double_top(
            ohlc(np.linspace(120, 100, 80))).is_valid
        strict = PatternDetector({"double_top": {"min_pattern_bars": 40}})
        prices = anchor_prices(
            [(0, 100), (30, 105), (36, 101), (42, 105), (80, 99)], 81)
        assert not strict.detect_double_top(ohlc(prices)).is_valid
        prices = anchor_prices(
            [(0, 100), (20, 100.1), (35, 99.9), (50, 100.1), (80, 99.8)], 81)
        shallow = ohlc(prices)
        shallow["high"] = shallow["close"] + 0.01
        shallow["low"] = shallow["close"] - 0.01
        assert not d.detect_double_top(shallow).is_valid
        prices = anchor_prices(
            [(0, 100), (20, 110), (35, 101), (50, 103), (80, 99)], 81)
        assert not d.detect_double_top(ohlc(prices)).is_valid

    def test_inverse_head_shoulders(self):
        prices = anchor_prices(
            [(0, 100), (20, 95), (35, 102), (50, 90), (65, 102),
             (80, 96), (95, 104)], 96)
        result = self.detector.detect_inverse_head_shoulders(ohlc(prices))
        assert result.is_valid and result.direction == BUY
        assert "Right shoulder up" in result.reasoning

    def test_inverse_head_shoulders_classic_and_rejections(self):
        d = self.detector
        prices = anchor_prices(
            [(0, 100), (20, 96), (35, 102), (50, 90), (65, 102),
             (80, 95.5), (95, 100)], 96)
        result = d.detect_inverse_head_shoulders(ohlc(prices))
        assert result.is_valid and "Classic" in result.reasoning
        assert not d.detect_inverse_head_shoulders(
            ohlc([100.0] * 20)).is_valid
        assert not d.detect_inverse_head_shoulders(
            ohlc(np.linspace(100, 130, 96))).is_valid
        # head not lowest
        prices = anchor_prices(
            [(0, 100), (20, 90), (35, 102), (50, 95), (65, 102),
             (80, 96), (95, 104)], 96)
        assert not d.detect_inverse_head_shoulders(ohlc(prices)).is_valid
        # shoulders too different
        prices = anchor_prices(
            [(0, 100), (20, 95), (35, 102), (50, 90), (65, 102),
             (80, 99.5), (95, 104)], 96)
        assert not d.detect_inverse_head_shoulders(ohlc(prices)).is_valid

    def test_head_shoulders(self):
        prices = anchor_prices(
            [(0, 100), (20, 105), (35, 98), (50, 110), (65, 98),
             (80, 104), (95, 96)], 96)
        result = self.detector.detect_head_shoulders(ohlc(prices))
        assert result.is_valid and result.direction == SELL

    def test_head_shoulders_rejections(self):
        d = self.detector
        assert not d.detect_head_shoulders(ohlc([100.0] * 20)).is_valid
        assert not d.detect_head_shoulders(
            ohlc(np.linspace(130, 100, 96))).is_valid
        # head not highest
        prices = anchor_prices(
            [(0, 100), (20, 110), (35, 98), (50, 105), (65, 98),
             (80, 104), (95, 96)], 96)
        assert not d.detect_head_shoulders(ohlc(prices)).is_valid
        # shoulders too different
        prices = anchor_prices(
            [(0, 100), (20, 105), (35, 98), (50, 110), (65, 98),
             (80, 100.5), (95, 96)], 96)
        assert not d.detect_head_shoulders(ohlc(prices)).is_valid

    def _channel_df(self, last, prev=100.0, atr=1.0):
        prices = np.full(40, 100.0)
        prices[-2] = prev
        prices[-1] = last
        df = ohlc(prices)
        df["high"] = 100.5
        df["low"] = 99.5
        df.loc[df.index[-1], "high"] = max(last, 100.5)
        df.loc[df.index[-1], "low"] = min(last, 99.5)
        if atr is not None:
            df["atr"] = atr
        return df

    def test_channel_breakout_buy_sell(self):
        buy = self.detector.detect_channel_breakout(self._channel_df(102.0))
        assert buy.is_valid and buy.direction == BUY
        sell = self.detector.detect_channel_breakout(self._channel_df(98.0))
        assert sell.is_valid and sell.direction == SELL

    def test_channel_breakout_rejections(self):
        d = self.detector
        assert not d.detect_channel_breakout(ohlc([100.0] * 10)).is_valid
        # inside channel
        assert not d.detect_channel_breakout(self._channel_df(100.2)).is_valid
        # not fresh: prev already above
        assert not d.detect_channel_breakout(
            self._channel_df(102.0, prev=101.0)).is_valid
        # no ATR column
        assert not d.detect_channel_breakout(
            self._channel_df(102.0, atr=None)).is_valid
        # breakout too small vs ATR
        assert not d.detect_channel_breakout(
            self._channel_df(100.6, atr=5.0)).is_valid

    def _ma_df(self, fast, slow, prefix="sma", adx=None, atr=1.0):
        n = 10
        fast_arr = np.full(n, fast[0], dtype=float)
        fast_arr[-2], fast_arr[-1] = fast
        slow_arr = np.full(n, slow[0], dtype=float)
        slow_arr[-2], slow_arr[-1] = slow
        cols = {f"{prefix}_20": fast_arr, f"{prefix}_50": slow_arr}
        if adx is not None:
            cols["adx"] = adx
        if atr is not None:
            cols["atr"] = atr
        return ohlc(np.full(n, 100.0), **cols)

    def test_ma_golden_and_death_cross(self):
        golden = self.detector.detect_ma_crossover(
            self._ma_df((99.5, 100.5), (100, 100), adx=30.0))
        assert golden.is_valid and golden.direction == BUY
        assert golden.confidence == 70.0
        death = self.detector.detect_ma_crossover(
            self._ma_df((100.5, 99.5), (100, 100), adx=10.0))
        assert death.is_valid and death.direction == SELL
        assert death.confidence == 60.0

    def test_ma_cross_ema_fallback_no_atr(self):
        result = self.detector.detect_ma_crossover(
            self._ma_df((99.5, 100.5), (100, 100), prefix="ema", atr=None))
        assert result.is_valid
        assert result.stop_loss == pytest.approx(99.0)

    def test_ma_cross_rejections(self):
        d = self.detector
        assert not d.detect_ma_crossover(ohlc([100.0] * 10)).is_valid
        assert not d.detect_ma_crossover(
            self._ma_df((101, 102), (100, 100))).is_valid  # no cross
        short = ohlc([100.0, 101.0], sma_20=[99.0, 101.0],
                     sma_50=[100.0, 100.0])
        assert not d.detect_ma_crossover(short).is_valid

    def test_swing_points(self):
        data = np.array([5, 4, 3, 4, 5, 6, 5, 4, 3, 4, 5], dtype=float)
        lows = PatternDetector._find_swing_points(data, order=2, mode="low")
        highs = PatternDetector._find_swing_points(data, order=2, mode="high")
        assert (2, 3.0) in lows and (8, 3.0) in lows
        assert (5, 6.0) in highs


# ----------------------------------------------------------------------
# MovingAverageCrossStrategy
# ----------------------------------------------------------------------

class TestMACrossExtra:
    def test_invalid_windows(self):
        with pytest.raises(ValueError):
            MovingAverageCrossStrategy(50, 20)
        with pytest.raises(ValueError):
            MovingAverageCrossStrategy(20, 20)

    def test_signals_backtest_summary(self):
        n = 200
        close = 100 + np.cumsum(np.sin(np.arange(n) / 10) * 2)
        df = pd.DataFrame(
            {"Open": close, "High": close + 1, "Low": close - 1,
             "Close": close, "Volume": 1000},
            index=pd.date_range("2024-01-01", periods=n, freq="D"))
        strategy = MovingAverageCrossStrategy(5, 20)
        signals = strategy.generate_signals(df)
        assert {"SMA_short", "SMA_long", "signal", "position"} <= set(
            signals.columns)
        backtest = strategy.backtest(df)
        assert "cumulative_strategy" in backtest.columns
        summary = strategy.summary(df)
        assert set(summary) == {"total_return", "buy_and_hold_return",
                                "num_trades", "sharpe_ratio"}
