"""Coverage tests for dashboard modules (mocked broker/config, no network)."""

from __future__ import annotations

import importlib.util
import json
import socket
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import pytest
from flask import Flask

from src import dashboard
from src import status_report
from src.models import position_store as position_store_mod
from src.web import dashboard as web_dashboard
from src.web import routes


def _load_hyphen_dashboard():
    path = Path(dashboard.__file__).parent / "dashboard-2405N0017.py"
    spec = importlib.util.spec_from_file_location("dashboard_hyphen", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["dashboard_hyphen"] = module
    spec.loader.exec_module(module)
    return module


hyphen = _load_hyphen_dashboard()


# ---------------------------------------------------------------------------
# Fakes / fixtures
# ---------------------------------------------------------------------------

def candles_df(rows=((161.0, 161.5), (161.5, 162.0)), dup=False):
    idx = pd.to_datetime(["2026-12-20 00:00", "2026-12-20 01:00"][: len(rows)])
    if dup and len(rows) == 2:
        idx = pd.to_datetime(["2026-12-20 00:00", "2026-12-20 00:00"])
    return pd.DataFrame(
        {
            "open": [r[0] for r in rows],
            "high": [r[1] + 0.2 for r in rows],
            "low": [r[0] - 0.2 for r in rows],
            "close": [r[1] for r in rows],
        },
        index=idx,
    )


def positions_df():
    return pd.DataFrame(
        [
            {"dealId": "D1", "epic": "USD_JPY", "direction": "BUY",
             "level": 161.0, "stopLevel": 160.5, "limitLevel": 162.5,
             "size": 1000, "unrealizedPL": 500, "openedAt": "2026-12-20T01:00:00"},
            {"dealId": "", "epic": "EUR_USD", "direction": "SELL",
             "level": 1.1, "stopLevel": 0, "limitLevel": 0,
             "size": 100, "unrealizedPL": 0, "openedAt": ""},
            {"dealId": "D2", "epic": "EUR_USD", "direction": "SELL",
             "level": 1.1000, "stopLevel": None, "limitLevel": None,
             "size": 2000, "unrealizedPL": -100, "openedAt": "2026-12-20T02:00:00"},
        ]
    )


class FakeBroker:
    def __init__(self, account=None, dfs=None, pos_df=None, fail=None):
        self.account = account or {
            "balance": 100000, "nav": 90000, "unrealized_pl": -500,
            "realized_pl": 200,
        }
        self.dfs = dfs if dfs is not None else {"USD_JPY": candles_df()}
        self.pos_df = pos_df if pos_df is not None else positions_df()
        self.fail = fail
        self.connected = False

    def connect(self):
        self.connected = True
        return True

    def ensure_session(self):
        if self.fail == "session":
            raise RuntimeError("session dead")

    def get_account_info(self):
        if self.fail == "account":
            raise RuntimeError("account boom")
        return self.account

    def get_historical_prices(self, instrument, resolution, num_points=100):
        if self.fail == "history":
            raise RuntimeError("history boom")
        return self.dfs.get(instrument, pd.DataFrame())

    def get_open_positions(self):
        if self.fail == "positions":
            raise RuntimeError("positions boom")
        return self.pos_df


class PrecisionBroker(FakeBroker):
    def _price_precision(self, instrument):
        return 3 if "JPY" in instrument else 5

    def get_pip_value(self, instrument):
        return 0.01 if "JPY" in instrument else 0.0  # 0 -> pips fallback


class StreamBroker(FakeBroker):
    def stream_prices(self, instruments, on_price, stop_event=None):
        for inst in instruments:
            on_price(inst, 161.0, 161.02, "2026-12-20T00:00:00Z")


def fake_config(pairs=("USD_JPY",)):
    return SimpleNamespace(
        active_pairs=list(pairs),
        pair_configs={p: {"name": p.replace("_", "/")} for p in pairs},
        env={},
        indicators={},
    )


@pytest.fixture(autouse=True)
def reset_dashboard_globals(monkeypatch):
    for mod in (dashboard, hyphen):
        monkeypatch.setattr(mod, "broker", None)
        monkeypatch.setattr(mod, "config", None)
        monkeypatch.setattr(mod, "tech_analyzer", None)
        monkeypatch.setattr(mod, "_cache", {})
        monkeypatch.setattr(mod, "_cache_time", 0)
        monkeypatch.setattr(mod, "_live_prices", {})
    monkeypatch.setattr(dashboard.time, "sleep", lambda s: None)
    monkeypatch.setattr(hyphen.time, "sleep", lambda s: None)
    yield
    routes.configure()


@pytest.fixture
def no_store(monkeypatch):
    class EmptyStore:
        def get_open_positions(self):
            return []

    monkeypatch.setattr(position_store_mod, "PositionStore", EmptyStore)


def write_trade_log(tmp_path, text):
    log_dir = tmp_path / "logs"
    log_dir.mkdir(exist_ok=True)
    (log_dir / "trades.log").write_text(text)


TRADE_LOG = (
    "2026-12-20 01:00:00 | OPEN|USD/JPY|BUY|entry=161.0|sl=160.5|tp=162.5"
    "|size=1000|pattern=channel|deal=D1\n"
    "2026-12-20 02:00:00 | OPEN|EUR/USD|SELL|entry=1.1|sl=1.11|tp=1.09"
    "|size=2000|pattern=double_top|deal=D2\n"
    "2026-12-20 03:00:00 | OPEN|GBP/JPY|BUY|entry=200|sl=199|tp=202|size=500\n"
    "no pipe here\n"
    "2026-12-20 04:00:00 | CLOSE|GBP/JPY|deal=D9\n"
    "2026-12-20 05:00:00 | OPEN|AUD/USD|BUY|entry=0.66\n"
)


# ---------------------------------------------------------------------------
# src/dashboard.py helpers
# ---------------------------------------------------------------------------

def test_safe_int():
    assert dashboard._safe_int("42") == 42
    assert dashboard._safe_int(3.9) == 3
    assert dashboard._safe_int(None) is None
    assert dashboard._safe_int("x") is None


def test_budget_snapshot_full():
    snap = dashboard._derive_budget_snapshot({
        "budget": {
            "gemini": {"daily_used": 5, "daily_hard_limit": 20},
            "groq": {"available": True, "daily_used": 3, "daily_hard_limit": 10},
        }
    })
    assert snap["gemini"]["daily_remaining"] == 15
    assert snap["groq"]["daily_remaining_label"] == "7/10"


def test_budget_snapshot_legacy_pairs_and_labels():
    snap = dashboard._derive_budget_snapshot({
        "pairs": {
            "USD_JPY": {"gemini_status": {"budget_used": 18, "budget_limit": 20},
                        "groq_vote": {"reasoning": "Groq未使用のため"}},
            "EUR_USD": "not-a-dict",
            "GBP_JPY": {"gemini_status": "bad", "groq_vote": "bad"},
        }
    })
    assert snap["gemini"] == {"daily_used": 18, "daily_hard_limit": 20,
                              "daily_remaining": 2}
    assert snap["groq"]["available"] is False
    assert snap["groq"]["daily_remaining_label"] == "停止中"

    snap2 = dashboard._derive_budget_snapshot({
        "pairs": {"USD_JPY": {"groq_vote": {"reasoning": "売り優勢"}}}
    })
    assert snap2["groq"]["daily_remaining_label"] == "利用可"

    snap3 = dashboard._derive_budget_snapshot({})
    assert snap3["groq"]["daily_remaining_label"] == "不明"
    assert snap3["gemini"]["daily_remaining"] is None

    # Groq available inferred from remaining; over-limit clamps to 0.
    snap4 = dashboard._derive_budget_snapshot({
        "budget": {"gemini": {"used": 30, "limit": 20},
                   "groq": {"used": 1, "limit": 4}}
    })
    assert snap4["gemini"]["daily_remaining"] == 0
    assert snap4["groq"]["available"] is True


def test_is_main_bot_command_edges():
    main_py = dashboard._MAIN_SCRIPT_PATH
    assert dashboard._is_main_bot_command(f"python {main_py}")
    assert dashboard._is_main_bot_command("python main.py")
    assert not dashboard._is_main_bot_command("")
    assert not dashboard._is_main_bot_command("python")
    assert not dashboard._is_main_bot_command("python -u")
    assert not dashboard._is_main_bot_command(f"grep python {main_py}")
    assert not dashboard._is_main_bot_command(f'python "{main_py} --status')
    assert not dashboard._is_main_bot_command(f"python {main_py} --trade-once")


def _fake_run(stdout="", returncode=0):
    return SimpleNamespace(stdout=stdout, returncode=returncode)


def test_detect_main_bot_process(monkeypatch):
    main_py = dashboard._MAIN_SCRIPT_PATH
    out = "\n".join([
        "",
        "garbage",
        "abc python main.py",
        f"111 python {main_py} --backtest",
        f"222 python {main_py}",
    ])
    monkeypatch.setattr(dashboard.subprocess, "run",
                        lambda *a, **k: _fake_run(out))
    assert dashboard._detect_main_bot_process() == {"alive": True, "pid": 222}

    monkeypatch.setattr(dashboard.subprocess, "run",
                        lambda *a, **k: _fake_run("", returncode=1))
    assert dashboard._detect_main_bot_process() == {"alive": False, "pid": None}

    def boom(*a, **k):
        raise OSError("no ps")

    monkeypatch.setattr(dashboard.subprocess, "run", boom)
    assert dashboard._detect_main_bot_process() == {"alive": False, "pid": None}


def test_is_pid_main_bot(monkeypatch):
    main_py = dashboard._MAIN_SCRIPT_PATH
    assert dashboard._is_pid_main_bot(0) is False
    assert dashboard._is_pid_main_bot(-3) is False
    monkeypatch.setattr(dashboard.subprocess, "run",
                        lambda *a, **k: _fake_run(f"python {main_py}\n"))
    assert dashboard._is_pid_main_bot(123) is True
    monkeypatch.setattr(dashboard.subprocess, "run",
                        lambda *a, **k: _fake_run("", returncode=1))
    assert dashboard._is_pid_main_bot(123) is False

    def boom(*a, **k):
        raise OSError("no ps")

    monkeypatch.setattr(dashboard.subprocess, "run", boom)
    assert dashboard._is_pid_main_bot(123) is False


def test_resolve_bot_process_status(monkeypatch):
    monkeypatch.setattr(dashboard, "_is_pid_main_bot", lambda pid: True)
    assert dashboard._resolve_bot_process_status("777") == {
        "process_alive": True, "process_pid": 777}
    monkeypatch.setattr(dashboard, "_is_pid_main_bot", lambda pid: False)
    monkeypatch.setattr(dashboard, "_detect_main_bot_process",
                        lambda: {"alive": False, "pid": None})
    assert dashboard._resolve_bot_process_status(None) == {
        "process_alive": False, "process_pid": None}
    assert dashboard._resolve_bot_process_status("bad") == {
        "process_alive": False, "process_pid": None}


# ---------------------------------------------------------------------------
# src/dashboard.py routes
# ---------------------------------------------------------------------------

def test_dashboard_index_and_prices(monkeypatch):
    client = dashboard.app.test_client()
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Dashboard" in resp.data
    monkeypatch.setattr(dashboard, "_live_prices",
                        {"USD_JPY": {"bid": 161.0, "ask": 161.02, "mid": 161.01}})
    assert client.get("/api/prices").get_json()["USD_JPY"]["mid"] == 161.01


def test_dashboard_api_data_uninitialized():
    resp = dashboard.app.test_client().get("/api/data")
    assert resp.status_code == 500
    assert resp.get_json()["error"] == "Not initialized"


def test_dashboard_api_data_fresh_and_cached(monkeypatch, tmp_path, no_store):
    monkeypatch.chdir(tmp_path)
    broker = PrecisionBroker(dfs={
        "USD_JPY": candles_df(dup=True),
        "EUR_USD": candles_df(((1.09, 1.095), (1.095, 1.10))),
    })
    monkeypatch.setattr(dashboard, "broker", broker)
    monkeypatch.setattr(dashboard, "config",
                        fake_config(("USD_JPY", "EUR_USD")))
    client = dashboard.app.test_client()
    data = client.get("/api/data").get_json()
    assert data["cached"] is False
    assert data["balance"] == "¥100,000"
    assert data["drawdown"] == "10.0%"
    assert len(data["pairs"][0]["candles"]) == 1  # duplicate ts removed
    assert data["pairs"][0]["position"]["direction"] == "BUY"
    assert data["pairs"][1]["position"]["direction"] == "SELL"
    by_inst = {p["instrument"]: p for p in data["positions"]}
    assert by_inst["USD_JPY"]["pnl_pips"] == 50.0  # dup ts: first candle kept
    assert by_inst["EUR_USD"]["pnl_pips"] == 0.0  # pip value 0 fallback

    cached = client.get("/api/data").get_json()
    assert cached["cached"] is True


def test_dashboard_api_data_empty_and_error(monkeypatch, tmp_path, no_store):
    monkeypatch.chdir(tmp_path)
    broker = FakeBroker(
        account={"balance": 0, "nav": 0, "profit_loss": 10},
        dfs={"AUD_USD": pd.DataFrame()},
        pos_df=pd.DataFrame(),
    )
    monkeypatch.setattr(dashboard, "broker", broker)
    monkeypatch.setattr(dashboard, "config", fake_config(("AUD_USD",)))
    data = dashboard.app.test_client().get("/api/data").get_json()
    assert data["pairs"][0]["candles"] == []
    assert data["pairs"][0]["position"] is None
    assert data["drawdown"] == "0.0%"
    assert data["unrealized_pnl_raw"] == 10

    monkeypatch.setattr(dashboard, "_cache", {})
    monkeypatch.setattr(dashboard, "broker", FakeBroker(fail="account"))
    resp = dashboard.app.test_client().get("/api/data")
    assert resp.status_code == 500
    assert "account boom" in resp.get_json()["error"]


def test_dashboard_debug(monkeypatch):
    client = dashboard.app.test_client()
    assert client.get("/api/debug").get_json() == {"error": "Not initialized"}
    monkeypatch.setattr(dashboard, "broker", FakeBroker())
    monkeypatch.setattr(dashboard, "config", fake_config())
    data = client.get("/api/debug").get_json()
    assert data["count"] == 2
    assert data["data"][0]["close"] == 161.5
    monkeypatch.setattr(dashboard, "broker",
                        FakeBroker(dfs={"USD_JPY": pd.DataFrame()}))
    assert client.get("/api/debug").get_json()["count"] == 0


def test_dashboard_divergence(monkeypatch):
    fake = types.ModuleType("src.divergence_checker")
    fake.run_check = lambda: {"ok": True, "diff": 0.1}
    monkeypatch.setitem(sys.modules, "src.divergence_checker", fake)
    client = dashboard.app.test_client()
    assert client.get("/api/divergence").get_json() == {"ok": True, "diff": 0.1}

    def boom():
        raise RuntimeError("div boom")

    fake.run_check = boom
    resp = client.get("/api/divergence")
    assert resp.status_code == 500
    assert "div boom" in resp.get_json()["error"]


def test_dashboard_ai_log_missing(monkeypatch):
    monkeypatch.setattr(dashboard, "_resolve_bot_process_status",
                        lambda pid: {"process_alive": False, "process_pid": None})
    with mock.patch.object(Path, "exists", return_value=False):
        data = dashboard.app.test_client().get("/api/ai_log").get_json()
    assert data["pairs"] == {}
    assert data["process_alive"] is False
    assert data["budget"]["groq"]["daily_remaining_label"] == "不明"


def test_dashboard_ai_log_present_and_error(monkeypatch):
    monkeypatch.setattr(dashboard, "_resolve_bot_process_status",
                        lambda pid: {"process_alive": True, "process_pid": pid})
    payload = json.dumps({
        "pid": 4242, "pairs": {"USD_JPY": {}}, "regime": {"mode": "normal"},
        "budget": {"gemini": {"daily_used": 1, "daily_hard_limit": 9}},
    })
    with mock.patch.object(Path, "exists", return_value=True), \
            mock.patch("builtins.open", mock.mock_open(read_data=payload)):
        data = dashboard.app.test_client().get("/api/ai_log").get_json()
    assert data["process_pid"] == 4242
    assert data["budget"]["gemini"]["daily_remaining"] == 8

    with mock.patch.object(Path, "exists", return_value=True), \
            mock.patch("builtins.open", mock.mock_open(read_data="[1,2]")):
        data = dashboard.app.test_client().get("/api/ai_log").get_json()
    assert data["pairs"] == {}

    with mock.patch.object(Path, "exists", return_value=True), \
            mock.patch("builtins.open", mock.mock_open(read_data="{bad json")):
        resp = dashboard.app.test_client().get("/api/ai_log")
    assert resp.status_code == 500


# ---------------------------------------------------------------------------
# _get_positions (both dashboard copies share the logic)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mod", [dashboard, hyphen], ids=["dashboard", "hyphen"])
def test_get_positions_from_broker_with_enrichment(mod, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    write_trade_log(tmp_path, TRADE_LOG)
    monkeypatch.setattr(mod, "broker", FakeBroker())

    class Store:
        def get_open_positions(self):
            return [{"deal_id": "D1", "stop_loss": 160.1, "take_profit": 163.0},
                    {"deal_id": "DX", "stop_loss": 1, "take_profit": 2}]

    monkeypatch.setattr(position_store_mod, "PositionStore", Store)
    positions = {p["deal_id"]: p for p in mod._get_positions()}
    assert set(positions) == {"D1", "D2"}
    assert positions["D1"]["pattern"] == "channel"  # enriched from log
    assert positions["D1"]["sl"] == 160.1  # SQLite overlay wins
    assert positions["D1"]["tp"] == 163.0
    # BUG: stopLevel=None becomes NaN via DataFrame, float(NaN or 0) stays NaN
    assert positions["D2"]["sl"] != positions["D2"]["sl"]  # NaN


@pytest.mark.parametrize("mod", [dashboard, hyphen], ids=["dashboard", "hyphen"])
def test_get_positions_log_fallback(mod, monkeypatch, tmp_path, no_store):
    monkeypatch.chdir(tmp_path)
    write_trade_log(tmp_path, TRADE_LOG)
    monkeypatch.setattr(mod, "broker", FakeBroker(fail="positions"))
    positions = {p["deal_id"]: p for p in mod._get_positions()}
    # GBP/JPY closed by unknown deal id stays; AUD short OPEN skipped (<7 parts
    # only when fields missing: parts = OPEN|AUD/USD|BUY|entry -> len 4).
    assert positions["D1"]["instrument"] == "USD_JPY"
    assert positions["D2"]["direction"] == "SELL"
    assert "GBP_JPY" in positions

    # CLOSE by pair name (no deal field) removes the position.
    write_trade_log(tmp_path, TRADE_LOG + "2026-12-20 06:00:00 | CLOSE|USD/JPY\n")
    monkeypatch.setattr(mod, "broker", None)
    positions = {p["deal_id"]: p for p in mod._get_positions()}
    assert "D1" not in positions


@pytest.mark.parametrize("mod", [dashboard, hyphen], ids=["dashboard", "hyphen"])
def test_get_positions_errors(mod, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mod, "broker", None)

    class BadStore:
        def __init__(self):
            raise RuntimeError("db boom")

    monkeypatch.setattr(position_store_mod, "PositionStore", BadStore)
    assert mod._get_positions() == []  # no log, store error swallowed

    write_trade_log(
        tmp_path,
        "2026-12-20 01:00:00 | OPEN|USD/JPY|BUY|entry=abc|sl=1|tp=2|size=3|deal=D1\n",
    )
    assert mod._get_positions() == []  # float parse error swallowed

    # Enrichment open() failure is swallowed when broker positions exist.
    monkeypatch.setattr(mod, "broker", FakeBroker())
    with mock.patch("builtins.open", side_effect=OSError("nope")):
        positions = mod._get_positions()
    assert {p["deal_id"] for p in positions} == {"D1", "D2"}


# ---------------------------------------------------------------------------
# init_app / price stream / main (both copies)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mod", [dashboard, hyphen], ids=["dashboard", "hyphen"])
def test_init_app(mod, monkeypatch):
    cfg = fake_config()
    broker = FakeBroker()
    monkeypatch.setattr(mod, "TradingConfig", lambda: cfg)
    monkeypatch.setattr(mod, "create_broker", lambda env: broker)
    monkeypatch.setattr(mod, "TechnicalAnalyzer", lambda ind: "analyzer")
    started = []
    monkeypatch.setattr(mod, "_start_price_stream", lambda: started.append(True))
    assert mod.init_app() is mod.app
    assert broker.connected
    assert mod.tech_analyzer == "analyzer"
    assert started == []  # no stream_prices on FakeBroker

    stream_broker = StreamBroker()
    monkeypatch.setattr(mod, "create_broker", lambda env: stream_broker)
    mod.init_app()
    assert started == [True]


@pytest.mark.parametrize("mod", [dashboard, hyphen], ids=["dashboard", "hyphen"])
def test_start_price_stream(mod, monkeypatch):
    captured = {}

    class FakeThread:
        def __init__(self, target=None, daemon=None, name=None):
            captured["target"] = target

        def start(self):
            captured["started"] = True

    monkeypatch.setattr(mod.threading, "Thread", FakeThread)
    broker = StreamBroker()
    monkeypatch.setattr(mod, "broker", broker)
    monkeypatch.setattr(mod, "config", fake_config(("USD_JPY",)))
    mod._start_price_stream()
    assert captured["started"]
    captured["target"]()  # runs stream, on_price fills _live_prices
    assert mod._live_prices["USD_JPY"]["mid"] == 161.01

    monkeypatch.setattr(mod, "config", None)
    mod._start_price_stream()
    captured["target"]()  # no instruments -> returns quietly


def _occupy(port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    sock.listen(1)
    return sock


@pytest.mark.parametrize("mod", [dashboard, hyphen], ids=["dashboard", "hyphen"])
def test_dashboard_main_port_selection(mod, monkeypatch):
    captured = {}
    monkeypatch.setattr(mod, "init_app", lambda: mod.app)
    monkeypatch.setattr(mod.app, "run", lambda **kw: captured.update(kw))

    monkeypatch.setattr(sys, "argv", ["dashboard.py", "--host", "127.0.0.1",
                                      "--port", "0"])
    mod.main()
    assert captured["port"] == 0

    blocker = _occupy(0)
    taken = blocker.getsockname()[1]
    try:
        monkeypatch.setattr(sys, "argv",
                            ["dashboard.py", "--host", "127.0.0.1",
                             "--port", str(taken)])
        mod.main()
        assert captured["port"] != taken  # fell back to a free port
    finally:
        blocker.close()


@pytest.mark.parametrize("mod", [dashboard, hyphen], ids=["dashboard", "hyphen"])
def test_dashboard_main_no_port_available(mod, monkeypatch):
    monkeypatch.setattr(mod, "init_app", lambda: mod.app)
    monkeypatch.setattr(mod.app, "run", lambda **kw: None)
    socks = []
    base = None
    for _ in range(50):
        probe = _occupy(0)
        candidate = probe.getsockname()[1]
        probe.close()
        try:
            socks = [_occupy(candidate + i) for i in range(21)]
            base = candidate
            break
        except OSError:
            for s in socks:
                s.close()
            socks = []
    assert base is not None
    try:
        monkeypatch.setattr(sys, "argv",
                            ["dashboard.py", "--host", "127.0.0.1",
                             "--port", str(base)])
        with pytest.raises(SystemExit):
            mod.main()
    finally:
        for s in socks:
            s.close()


# ---------------------------------------------------------------------------
# Hyphen dashboard routes (older copy)
# ---------------------------------------------------------------------------

def test_hyphen_routes(monkeypatch, tmp_path, no_store):
    monkeypatch.chdir(tmp_path)
    client = hyphen.app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/api/prices").get_json() == {}
    assert client.get("/api/data").status_code == 500
    assert client.get("/api/debug").get_json() == {"error": "Not initialized"}

    broker = FakeBroker(dfs={
        "USD_JPY": candles_df(),
        "EUR_USD": pd.DataFrame(),
    })
    monkeypatch.setattr(hyphen, "broker", broker)
    monkeypatch.setattr(hyphen, "config", fake_config(("USD_JPY", "EUR_USD")))
    data = client.get("/api/data").get_json()
    assert data["cached"] is False
    assert data["pairs"][1]["candles"] == []
    assert client.get("/api/data").get_json()["cached"] is True
    assert client.get("/api/debug").get_json()["count"] == 2

    monkeypatch.setattr(hyphen, "_cache", {})
    monkeypatch.setattr(hyphen, "broker", FakeBroker(fail="history"))
    assert client.get("/api/data").status_code == 500


def test_hyphen_ai_log_and_divergence(monkeypatch):
    client = hyphen.app.test_client()
    with mock.patch.object(Path, "exists", return_value=False):
        assert client.get("/api/ai_log").get_json()["pairs"] == {}
    with mock.patch.object(Path, "exists", return_value=True), \
            mock.patch("builtins.open",
                       mock.mock_open(read_data='{"pairs": {"USD_JPY": {}}}')):
        assert "USD_JPY" in client.get("/api/ai_log").get_json()["pairs"]
    with mock.patch.object(Path, "exists", return_value=True), \
            mock.patch("builtins.open", mock.mock_open(read_data="{bad")):
        assert client.get("/api/ai_log").status_code == 500

    fake = types.ModuleType("src.divergence_checker")
    fake.run_check = lambda: {"ok": True}
    monkeypatch.setitem(sys.modules, "src.divergence_checker", fake)
    assert client.get("/api/divergence").get_json() == {"ok": True}
    fake.run_check = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    assert client.get("/api/divergence").status_code == 500


# ---------------------------------------------------------------------------
# src/web/routes.py
# ---------------------------------------------------------------------------

def routes_client(**services):
    routes.configure(**services)
    app = Flask("routes-test")
    app.register_blueprint(routes.api)
    return app.test_client()


def write_ai_log(tmp_path, payload):
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    (data_dir / "ai_analysis_log.json").write_text(
        payload if isinstance(payload, str) else json.dumps(payload))


def test_routes_helpers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert routes._read_ai_log() == {}
    write_ai_log(tmp_path, "{invalid")
    assert routes._read_ai_log() == {}
    write_ai_log(tmp_path, {"a": 1})
    assert routes._read_ai_log() == {"a": 1}
    assert routes._safe_float("1.5") == 1.5
    assert routes._safe_float(None, 2.0) == 2.0
    assert routes._safe_float("x", 3.0) == 3.0


def test_routes_summary(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_ai_log(tmp_path, {"regime": {"mode": "normal"},
                            "updated_at": "2026-12-20T00:00:00"})
    portfolio = SimpleNamespace(get_snapshot=lambda: {
        "balance": 500, "nav": 480, "unrealized_pl": -20, "peak_nav": 520,
        "drawdown_pct": 7.7, "open_positions": 2,
        "currency_exposure": {"JPY": 100},
    })
    broker = SimpleNamespace(get_account_info=lambda: {"balance": 1000,
                                                       "nav": 990})
    data = routes_client(portfolio_service=portfolio,
                         broker=broker).get("/api/summary").get_json()
    assert data["account"]["balance"] == 1000
    assert data["account"]["open_positions"] == 2
    assert data["regime"] == {"mode": "normal"}

    def boom():
        raise RuntimeError("down")

    data = routes_client(
        portfolio_service=SimpleNamespace(get_snapshot=boom),
        broker=SimpleNamespace(get_account_info=boom),
    ).get("/api/summary").get_json()
    assert data["account"]["balance"] == 0

    data = routes_client().get("/api/summary").get_json()
    assert data["account"]["currency_exposure"] == {}


def test_routes_positions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    broker = SimpleNamespace(get_positions=lambda: [
        {"deal_id": "D1", "instrument": "USD_JPY", "direction": "BUY",
         "size": 1000, "level": 0, "current_price": 161.5,
         "stopLevel": 160.5, "limitLevel": 162.5, "profit": 500,
         "opened_at": "2026-12-20"},
        {"id": "D2", "epic": "EUR_USD", "direction": "SELL", "units": 500,
         "price": 1.1, "stop_loss": 1.11, "take_profit": 1.09,
         "unrealized_pl": -50, "created_at": "2026-12-19"},
    ])
    store = SimpleNamespace(get_open_positions=lambda: [
        {"deal_id": "D1", "pattern": "channel", "confidence": 0.8,
         "is_fallback": True, "signal_id": "S1", "entry_price": 161.0},
    ])
    data = routes_client(broker=broker,
                         position_store=store).get("/api/positions").get_json()
    assert data["count"] == 2
    assert data["positions"][0]["pattern"] == "channel"
    assert data["positions"][0]["entry_price"] == 161.0  # filled from store
    assert data["positions"][1]["entry_price"] == 1.1

    def boom():
        raise RuntimeError("down")

    # Broker down + store fallback.
    data = routes_client(
        broker=SimpleNamespace(get_positions=boom),
        position_store=SimpleNamespace(get_open_positions=lambda: [
            {"deal_id": "D9", "instrument": "GBP_JPY", "direction": "BUY",
             "size": 100, "entry_price": 200.0, "stop_loss": 199.0,
             "take_profit": 202.0, "pattern": "flag", "confidence": 0.5},
        ]),
    ).get("/api/positions").get_json()
    assert data["positions"][0]["deal_id"] == "D9"

    # Enrichment failure and fallback failure are swallowed.
    data = routes_client(
        broker=broker,
        position_store=SimpleNamespace(get_open_positions=boom),
    ).get("/api/positions").get_json()
    assert data["count"] == 2
    data = routes_client(
        position_store=SimpleNamespace(get_open_positions=boom),
    ).get("/api/positions").get_json()
    assert data == {"positions": [], "count": 0}
    assert routes_client().get("/api/positions").get_json()["count"] == 0


def test_routes_history_signals_status_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_ai_log(tmp_path, {"pid": 99, "updated_at": "2026-12-20T01:00:00",
                            "pairs": {"USD_JPY": {"signal": "buy"}},
                            "regime": {"mode": "normal"}})
    store = SimpleNamespace(
        get_trade_history=lambda limit=50: [
            {"deal_id": "D1", "instrument": "USD_JPY", "direction": "BUY",
             "size": 1000, "entry_price": 161.0, "exit_price": 162.0,
             "pnl": 1000, "exit_reason": "tp", "pattern": "channel",
             "confidence": 0.9, "opened_at": "a", "closed_at": "b"},
        ],
        get_open_positions=lambda: [],
    )
    runtime = SimpleNamespace(
        cycle_log={"EUR_USD": {"signal": "sell"}},
        run_mode=SimpleNamespace(value="live"),
        phase=SimpleNamespace(value=2),
        safe_stop_reason=None,
        next_4h_time="04:00",
        last_cycle_finished_at="2026-12-20T00:00:00",
        running=True,
    )
    client = routes_client(position_store=store, runtime_state=runtime,
                           portfolio_service=SimpleNamespace(
                               get_snapshot=lambda: {"balance": 1000,
                                                     "nav": 1010}),
                           broker=SimpleNamespace(
                               get_positions=lambda: [{"deal_id": "D5"}]))
    history = client.get("/api/history").get_json()
    assert history["count"] == 1
    assert history["history"][0]["pnl"] == 1000
    assert client.get("/api/signals/recent").get_json() == {
        "pairs": {"EUR_USD": {"signal": "sell"}}}
    status = client.get("/api/system/status").get_json()
    assert status["mode"] == "live" and status["phase"] == 2
    assert status["alive"] is True and status["pid"] == 99
    data = client.get("/api/data").get_json()
    assert data["account"]["balance"] == 1000
    assert data["pairs"] == [{"deal_id": "D5"}]
    assert data["trade_history"][0]["deal_id"] == "D1"

    def boom(*a, **k):
        raise RuntimeError("down")

    class BadRuntime:
        @property
        def cycle_log(self):
            raise RuntimeError("bad")

        @property
        def run_mode(self):
            raise RuntimeError("bad")

    client = routes_client(
        position_store=SimpleNamespace(get_trade_history=boom),
        runtime_state=BadRuntime(),
        portfolio_service=SimpleNamespace(get_snapshot=boom),
        broker=SimpleNamespace(get_positions=boom),
    )
    assert client.get("/api/history").get_json()["count"] == 0
    assert client.get("/api/signals/recent").get_json() == {
        "pairs": {"USD_JPY": {"signal": "buy"}}}
    assert client.get("/api/system/status").get_json()["mode"] == "unknown"
    data = client.get("/api/data").get_json()
    assert data["account"]["balance"] == 0 and data["pairs"] == []

    client = routes_client()
    assert client.get("/api/history").get_json()["count"] == 0
    assert client.get("/api/system/status").get_json()["alive"] is True


# ---------------------------------------------------------------------------
# src/web/dashboard.py
# ---------------------------------------------------------------------------

def test_web_dashboard_create_app_and_main(monkeypatch):
    # NOTE: real register_blueprint after the shared dashboard app has
    # handled a request raises AssertionError, so stub registration here.
    registered = []
    monkeypatch.delitem(web_dashboard.dashboard_app.blueprints, "api",
                        raising=False)
    monkeypatch.setattr(web_dashboard.dashboard_app, "register_blueprint",
                        lambda bp: registered.append(bp))
    app1 = web_dashboard.create_app(broker=SimpleNamespace())
    assert len(registered) == 1
    monkeypatch.setitem(web_dashboard.dashboard_app.blueprints, "api",
                        registered[0])
    app2 = web_dashboard.create_app()  # already registered -> no re-register
    assert app1 is app2
    assert len(registered) == 1

    captured = {}
    fake_app = SimpleNamespace(run=lambda **kw: captured.update(kw))
    monkeypatch.setattr(web_dashboard, "create_app", lambda: fake_app)
    monkeypatch.setattr(sys, "argv", ["dashboard.py", "--port", "8123",
                                      "--host", "127.0.0.1"])
    web_dashboard.main()
    assert captured == {"host": "127.0.0.1", "port": 8123, "debug": False}


# ---------------------------------------------------------------------------
# src/status_report.py
# ---------------------------------------------------------------------------

def test_status_report_main(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    write_trade_log(tmp_path, (
        "2026-12-20 01:00:00 | OPEN|USD/JPY|BUY|entry=161.0|sl=160.5|tp=162.5"
        "|size=1000|pattern=channel\n"
        "2026-12-20 02:00:00 | OPEN|EUR/USD|SELL|entry=1.1000|sl=1.1100"
        "|tp=1.0900|size=2000|pattern=double_top\n"
        "2026-12-20 03:00:00 | OPEN|GBP/JPY|BUY|entry=200|sl=199|tp=202|size=500\n"
        "2026-12-20 04:00:00 | CLOSE|GBP/JPY\n"
        "garbage line\n"
    ))
    broker = FakeBroker(dfs={
        "USD_JPY": candles_df(((161.0, 162.0),)),
        "EUR_USD": pd.DataFrame(),
    })
    sent = {}

    class FakeNotifier:
        def __init__(self, line_config=None):
            sent["config"] = line_config

        def send(self, title, msg):
            sent["title"] = title
            sent["msg"] = msg

    monkeypatch.setattr(status_report, "TradingConfig",
                        lambda: SimpleNamespace(env={}))
    monkeypatch.setattr(status_report, "create_broker", lambda env: broker)
    monkeypatch.setattr(status_report, "Notifier", FakeNotifier)
    monkeypatch.setenv("LINE_CHANNEL_ACCESS_TOKEN", "tok")
    status_report.main()
    out = capsys.readouterr().out
    assert "USD/JPY BUY" in out
    assert "EUR/USD SELL" in out
    assert "GBP/JPY" not in out
    assert "Positions: 2" in out
    assert sent["title"] == "Status Report"
    assert sent["config"]["channel_access_token"] == "tok"


def test_status_report_no_log(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(status_report, "TradingConfig",
                        lambda: SimpleNamespace(env={}))
    monkeypatch.setattr(status_report, "create_broker",
                        lambda env: FakeBroker())
    monkeypatch.setattr(status_report, "Notifier",
                        lambda line_config=None: SimpleNamespace(
                            send=lambda title, msg: None))
    status_report.main()
    out = capsys.readouterr().out
    assert "Positions: 0" in out
    assert "Total Unrealized: +0" in out
