#!/usr/bin/env python3
"""Reconcile the engine state with actual Saxo SIM orders/positions.

Read-only periodic check against the Saxo SIM account (2026-12-26
review F17). It exists so the 2026-12-26 duplicate-stop incident
(11 working stops, found about 3 days late) cannot repeat unnoticed.

Checks (whole account):
  1. duplicate stops : 2+ Stop orders on the same Uic            -> NG
  2. orphan stops    : Stop order on a Uic with no position      -> NG
  3. naked positions : open position with no Stop on its Uic     -> NG
  4. engine state    : sim.hayachan.position in the status file
                       (--status-file, $REALTIME_STATUS_FILE, or
                       $REALTIME_DATA_DIR/realtime-status.json):
                       a) its stop_order_id missing on Saxo      -> NG
                       b) stop price gap vs Saxo > 3 pips        -> WARN
                       c) status file missing/unreadable         -> WARN
  5. account info    : environment / balance / nav printed with
                       identifiers masked to the last 4 characters.

Only GET endpoints are used (get_orders, get_positions,
get_account_info, resolve_uic). Refuses to run outside the "sim"
environment.

Usage:
  python3 scripts/check_saxo_orders.py
  python3 scripts/check_saxo_orders.py --status-file /path/status.json
  python3 scripts/check_saxo_orders.py --json

Exit codes: 0 = no NG (WARN allowed), 1 = NG found,
            2 = non-SIM environment / connection / Saxo API error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.brokers.saxo_client import SaxoClient, SaxoError

PIP = 0.01                # USD/JPY pip size (same convention as the engine)
STOP_GAP_WARN_PIPS = 3.0  # WARN threshold for engine vs Saxo stop gap


def mask_identifier(value):
    """Mask an identifier (account id etc.) to its last 4 characters."""
    text = str(value or "")
    return "****" + text[-4:] if len(text) > 4 else "****"


def status_file_path(explicit=""):
    """Resolve the engine status file path from args/env."""
    if explicit:
        return explicit
    env_path = os.getenv("REALTIME_STATUS_FILE", "")
    if env_path:
        return env_path
    return os.path.join(os.getenv("REALTIME_DATA_DIR", "data"),
                        "realtime-status.json")


def load_status(path):
    """Parse the engine status JSON; None when absent/unreadable."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def working_stops(orders):
    """Stop orders among the account's working orders."""
    return [o for o in orders
            if str(o.get("order_type", "")).lower() == "stop"]


def uic_label(client, uic):
    """Best-effort instrument label for a Uic (no extra API call)."""
    resolver = getattr(client, "resolve_uic", None)
    if resolver is None or uic is None:
        return str(uic)
    try:
        if resolver("USD_JPY") == uic:  # KNOWN_UICS cache hit
            return f"{uic} (USD/JPY)"
    except SaxoError:
        pass
    return str(uic)


def check_duplicate_stops(orders):
    """NG: two or more Stop orders on the same Uic."""
    by_uic = {}
    for order in working_stops(orders):
        by_uic.setdefault(order.get("uic"), []).append(order)
    findings = []
    for uic in sorted(by_uic, key=str):
        stops = by_uic[uic]
        if len(stops) < 2:
            continue
        findings.append({
            "check": "duplicate_stops", "severity": "NG", "uic": uic,
            "count": len(stops),
            "orders": [{"order_id": s.get("order_id"),
                        "price": s.get("price"),
                        "direction": s.get("direction")} for s in stops],
        })
    return findings


def check_orphan_stops(orders, positions):
    """NG: Stop order on a Uic with no open position."""
    position_uics = {p.get("uic") for p in positions}
    return [{
        "check": "orphan_stop", "severity": "NG", "uic": order.get("uic"),
        "order_id": order.get("order_id"), "price": order.get("price"),
        "direction": order.get("direction"),
    } for order in working_stops(orders)
        if order.get("uic") not in position_uics]


def check_naked_positions(orders, positions):
    """NG: open position with no Stop order on the same Uic."""
    stop_uics = {o.get("uic") for o in working_stops(orders)}
    return [{
        "check": "naked_position", "severity": "NG", "uic": pos.get("uic"),
        "deal_id": pos.get("deal_id"), "direction": pos.get("direction"),
        "size": pos.get("size"), "entry_price": pos.get("entry_price"),
    } for pos in positions if pos.get("uic") not in stop_uics]


def check_engine_state(status, orders, path):
    """Check sim.hayachan.position against the Saxo-side stop order.

    Returns (findings, notes); notes are informational lines that do
    not affect the summary.
    """
    if status is None:
        return [{
            "check": "status_file_missing", "severity": "WARN",
            "path": path,
        }], []
    sim = status.get("sim") or {}
    position = (sim.get("hayachan") or {}).get("position")
    if not position:
        return [], ["エンジン建玉なし（sim.hayachan.position 無し）"]
    stop_id = str(position.get("stop_order_id") or "")
    saxo_stop = None
    if stop_id:
        saxo_stop = next((o for o in working_stops(orders)
                          if str(o.get("order_id")) == stop_id), None)
    if saxo_stop is None:
        return [{
            "check": "engine_stop_missing", "severity": "NG",
            "uic": position.get("uic"), "stop_order_id": stop_id or None,
        }], []
    findings, notes = [], []
    try:
        gap_pips = abs(float(saxo_stop.get("price"))
                       - float(position.get("stop_price"))) / PIP
    except (TypeError, ValueError):
        findings.append({
            "check": "engine_stop_price_unknown", "severity": "WARN",
            "stop_order_id": stop_id,
            "saxo_price": saxo_stop.get("price"),
            "engine_stop_price": position.get("stop_price"),
        })
    else:
        notes.append(
            f"エンジンStop突合: stop_order_id={stop_id} "
            f"Saxo={saxo_stop.get('price')} "
            f"engine={position.get('stop_price')} "
            f"差={round(gap_pips, 1)}pips")
        if gap_pips > STOP_GAP_WARN_PIPS:
            findings.append({
                "check": "engine_stop_price_gap", "severity": "WARN",
                "stop_order_id": stop_id,
                "saxo_price": saxo_stop.get("price"),
                "engine_stop_price": position.get("stop_price"),
                "gap_pips": round(gap_pips, 1),
            })
    return findings, notes


def add_uic_labels(findings, client):
    """Attach a readable instrument label to findings carrying a Uic."""
    for finding in findings:
        if finding.get("uic") is not None:
            finding["uic_label"] = uic_label(client, finding["uic"])
    return findings


def build_report(client, path):
    """Run every check against the client (GET endpoints only)."""
    orders = client.get_orders()
    positions = client.get_positions()
    info = client.get_account_info()
    status = load_status(path)
    findings = (check_duplicate_stops(orders)
                + check_orphan_stops(orders, positions)
                + check_naked_positions(orders, positions))
    engine_findings, notes = check_engine_state(status, orders, path)
    findings += engine_findings
    add_uic_labels(findings, client)
    ng_count = sum(1 for f in findings if f.get("severity") == "NG")
    warn_count = sum(1 for f in findings if f.get("severity") == "WARN")
    if ng_count:
        summary = "NG"
    elif warn_count:
        summary = f"WARN {warn_count}"
    else:
        summary = "OK"
    return {
        "environment": client.environment,
        "account": {
            "account_id": mask_identifier(info.get("account_id")),
            "account_name": mask_identifier(info.get("account_name")),
            "balance": info.get("balance"),
            "nav": info.get("nav"),
            "currency": info.get("currency"),
        },
        "status_file": path,
        "orders_count": len(orders),
        "positions_count": len(positions),
        "stops": [{"order_id": o.get("order_id"), "uic": o.get("uic"),
                   "price": o.get("price"), "direction": o.get("direction")}
                  for o in working_stops(orders)],
        "findings": findings,
        "notes": notes,
        "summary": summary,
        "ng_count": ng_count,
        "warn_count": warn_count,
    }


def finding_text(finding):
    """One human-readable line for a finding."""
    check = finding.get("check", "")
    uic = finding.get("uic_label") or finding.get("uic")
    if check == "duplicate_stops":
        stops = " / ".join(f"{o['order_id']} {o['direction']}@{o['price']}"
                           for o in finding["orders"])
        return f"Stop重複 uic={uic} {finding['count']}件: {stops}"
    if check == "orphan_stop":
        return (f"孤児Stop（建玉無し）uic={uic} "
                f"order_id={finding['order_id']} "
                f"{finding['direction']}@{finding['price']}")
    if check == "naked_position":
        return (f"建玉にStop無し uic={uic} {finding['direction']} "
                f"{finding['size']}@{finding['entry_price']} "
                f"deal_id={finding['deal_id']}")
    if check == "engine_stop_missing":
        return (f"エンジン状態のStopがSaxo側に無い "
                f"stop_order_id={finding['stop_order_id']} uic={uic}")
    if check == "engine_stop_price_unknown":
        return (f"Stop価格を数値検証できず "
                f"stop_order_id={finding['stop_order_id']} "
                f"Saxo={finding['saxo_price']} "
                f"engine={finding['engine_stop_price']}")
    if check == "engine_stop_price_gap":
        return (f"Stop価格差{finding['gap_pips']}pips"
                f"（閾値{STOP_GAP_WARN_PIPS:g}超） "
                f"stop_order_id={finding['stop_order_id']} "
                f"Saxo={finding['saxo_price']} "
                f"engine={finding['engine_stop_price']}")
    if check == "status_file_missing":
        return f"状態ファイル無し: {finding['path']}"
    return json.dumps(finding, ensure_ascii=False)


def render_report(report):
    """Human-readable output ending with the summary line."""
    account = report["account"]
    lines = [
        f"environment={report['environment']} "
        f"balance={account['balance']} nav={account['nav']} "
        f"currency={account['currency']}",
        f"account_id={account['account_id']} "
        f"account_name={account['account_name']}",
        f"orders={report['orders_count']} "
        f"positions={report['positions_count']} "
        f"stops={len(report['stops'])}",
    ]
    for note in report["notes"]:
        lines.append(f"note: {note}")
    for finding in report["findings"]:
        lines.append(f"[{finding.get('severity', 'NG')}] "
                     f"{finding_text(finding)}")
    lines.append(f"summary: {report['summary']}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status-file", default="",
                        help="engine status JSON (default: "
                             "$REALTIME_STATUS_FILE, then "
                             "$REALTIME_DATA_DIR/realtime-status.json)")
    parser.add_argument("--json", action="store_true",
                        help="print the full report as JSON")
    args = parser.parse_args(argv)

    try:
        client = SaxoClient.from_env()
    except SaxoError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if client.environment != "sim":
        print("SIM以外では実行不可: SAXO_ENV=sim のみ許可", file=sys.stderr)
        return 2

    path = status_file_path(args.status_file)
    try:
        report = build_report(client, path)
    except SaxoError as exc:
        print(f"error: Saxo API call failed: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=1,
                         default=str))
    else:
        print(render_report(report))
    return 0 if report["ng_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
