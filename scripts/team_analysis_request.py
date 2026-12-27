#!/usr/bin/env python3
"""AI-team USD/JPY analysis bridge (third, paper-only strategy).

Two modes:
  (default)  Fetch USD/JPY H1 candles (200) from Saxo SIM (first
             account, muse auth), compute a compact technical summary
             and print an AI-team board task detail (<=3500 chars)
             instructing the team to reply ONLY with a JSON judgment.
  --parse    Read the team's reply text from stdin, extract and
             validate the JSON judgment, and write TEAM_JUDGMENT_FILE
             (env, or --file, default data/team-judgment.json) with
             updated_at=now JST (judged_at keeps the reply's own
             timestamp when it carries one). Exit nonzero on invalid
             input.

The realtime engine paper-trades this judgment under the same rules
as the other strategies; it never places SIM orders.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

JST = timezone(timedelta(hours=9))


def _sma(values, window):
    if len(values) < window:
        return None
    return sum(values[-window:]) / window


def _rsi14(closes):
    if len(closes) < 15:
        return None
    gains, losses = [], []
    for prev, cur in zip(closes[-15:-1], closes[-14:]):
        delta = cur - prev
        gains.append(max(delta, 0.0))
        losses.append(max(-delta, 0.0))
    avg_gain, avg_loss = sum(gains) / 14, sum(losses) / 14
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    return 100 - 100 / (1 + avg_gain / avg_loss)


def summarize(candles):
    rows = [c for c in candles
            if c.get("close") is not None and c.get("high") is not None
            and c.get("low") is not None]
    if len(rows) < 50:
        raise ValueError(f"not enough candles: {len(rows)}")
    closes = [float(c["close"]) for c in rows]
    last = closes[-1]
    sma20, sma50, sma200 = _sma(closes, 20), _sma(closes, 50), _sma(closes, 200)
    window = closes[-20:]
    std = math.sqrt(sum((v - sma20) ** 2 for v in window) / len(window))
    upper, lower = sma20 + 2 * std, sma20 - 2 * std
    bb_pos = (last - lower) / (upper - lower) if upper > lower else 0.5
    recent = rows[-24:]
    if sma20 and sma50 and last > sma50 and sma20 > sma50:
        trend = "up"
    elif sma20 and sma50 and last < sma50 and sma20 < sma50:
        trend = "down"
    else:
        trend = "range/mixed"
    rsi = _rsi14(closes)
    return {
        "last_time": rows[-1].get("time"),
        "last_close": round(last, 3),
        "sma20": round(sma20, 3) if sma20 else None,
        "sma50": round(sma50, 3) if sma50 else None,
        "sma200": round(sma200, 3) if sma200 else None,
        "rsi14": round(rsi, 1) if rsi else None,
        "bb_upper": round(upper, 3),
        "bb_lower": round(lower, 3),
        "bb_position_pct": round(bb_pos * 100),
        "high_24h": round(max(float(c["high"]) for c in recent), 3),
        "low_24h": round(min(float(c["low"]) for c in recent), 3),
        "last_12_closes": [round(v, 3) for v in closes[-12:]],
        "trend": trend,
        "candles": len(rows),
    }


def board_task_text(summary):
    lines = [
        "ドル円(USD/JPY) H1テクニカル分析をお願いします。"
        "第3戦略（AIチーム判断、ペーパーのみ）のシグナル生成です。",
        "",
        f"【データ】Saxo SIM H1足{summary['candles']}本の要約"
        f"（{summary['last_time']}時点）",
        f"- 現在値: {summary['last_close']}",
        f"- SMA20/50/200: {summary['sma20']} / {summary['sma50']}"
        f" / {summary['sma200']}",
        f"- RSI14: {summary['rsi14']}",
        f"- ボリンジャー(20,2σ): 上限{summary['bb_upper']}"
        f" 下限{summary['bb_lower']} 位置{summary['bb_position_pct']}%",
        f"- 直近24時間 高値/安値: {summary['high_24h']}"
        f" / {summary['low_24h']}",
        f"- 直近12本の終値: {summary['last_12_closes']}",
        f"- 機械的トレンド判定: {summary['trend']}",
        "",
        "【運用ルール】1,000通貨・損切り30pips必須・利確なし"
        "トレーリング・最大1建玉。方向が逆転したら決済される。"
        "確信が持てなければskipでよい（無理に方向を出さない）。",
        "",
        "【回答形式】タスク結果には次のJSONだけを記録してください。"
        "前置き・説明文は不要です。",
        '{"judgment": "buy|sell|skip", "confidence": 0-100の数値, '
        '"headline": "一言見出し", "reasons": ["根拠1", "根拠2"]}',
    ]
    return "\n".join(lines)[:3500]


def extract_judgment(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no JSON object found in input")
    try:
        data = json.loads(match.group(0))
    except ValueError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("JSON is not an object")
    judgment = str(data.get("judgment", "")).lower()
    if judgment not in ("buy", "sell", "skip"):
        raise ValueError(f"judgment must be buy/sell/skip, got {judgment!r}")
    confidence = data.get("confidence", "")
    if isinstance(confidence, (int, float)):
        if not 0 <= confidence <= 100:
            raise ValueError("confidence out of range 0-100")
    elif str(confidence) not in ("高", "中", "低", ""):
        raise ValueError(f"bad confidence: {confidence!r}")
    reasons = data.get("reasons", [])
    if not isinstance(reasons, list) or not all(
            isinstance(r, str) for r in reasons):
        raise ValueError("reasons must be a list of strings")
    # Keep the judgment execution time from the reply itself when it is
    # present; updated_at stays the parse time (2026-12-26 review F21).
    judged_at = next((data.get(key)
                      for key in ("updatedAt", "updated_at", "judgment_at",
                                  "judged_at") if data.get(key)), None)
    return {
        "judgment": judgment,
        "confidence": confidence,
        "headline": str(data.get("headline", "")),
        "reasons": reasons,
        "updated_at": datetime.now(JST).isoformat(),
        "judged_at": judged_at,
        "source": "ai-team",
    }


def write_judgment(payload, path):
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    tmp.replace(path)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parse", action="store_true",
                        help="parse team reply from stdin and write file")
    parser.add_argument("--file", default="",
                        help="judgment file (default: $TEAM_JUDGMENT_FILE "
                             "or data/team-judgment.json)")
    args = parser.parse_args(argv)
    target = args.file or os.getenv("TEAM_JUDGMENT_FILE", "") \
        or "data/team-judgment.json"
    if args.parse:
        try:
            payload = extract_judgment(sys.stdin.read())
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        path = write_judgment(payload, target)
        print(f"wrote {path}: {payload['judgment']} "
              f"confidence={payload['confidence']}")
        return 0
    from src.brokers.saxo_client import SaxoClient
    client = SaxoClient.from_env()  # first SIM account, muse auth
    candles = client.get_historical_prices("USD_JPY", "HOUR", 200)
    print(board_task_text(summarize(candles)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
