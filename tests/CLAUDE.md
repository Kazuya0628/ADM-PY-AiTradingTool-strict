# テスト

## テスト実行コマンド

```bash
pytest tests/ -v                       # 全テスト実行（現行22テストファイル＋__init__.py）
pytest tests/test_patterns.py -v       # パターン検出テスト
pytest tests/test_risk_manager.py -v   # リスク管理テスト
pytest tests/test_indicators.py -v     # テクニカル指標テスト
pytest tests/test_backtest.py -v       # バックテストテスト
pytest tests/test_ma_cross.py -v       # MAクロスオーバーテスト
pytest tests/test_saxo_realtime.py -v  # Saxoクライアント＋realtimeエンジン
```

## テストファイル一覧

| ファイル | カバー領域 |
| --- | --- |
| `test_ai_sim_trading.py` | 第2SIM口座（従来AI戦略）の実注文・ガード・ペーパー比較の並行動作（fake client） |
| `test_backtest.py` | `backtest_engine.py` — Fixed/Adaptive バックテスト |
| `test_chart_technicals.py` | エンジンstatusのチャート＋テクニカル計算（純Python・ネットワークなし） |
| `test_circuit_breakers.py` | Gemini/LINE サーキットブレーカー動作 |
| `test_cov_brokers.py` | 旧OANDA / Twelve Data ブローカークライアント（モック） |
| `test_cov_core.py` | コアモジュール全般のカバレッジ（models/services/app/utils/main/saxo/realtime・外部I/O全モック） |
| `test_cov_dashboard.py` | ダッシュボードモジュールのカバレッジ（モック・ネットワークなし） |
| `test_cov_data.py` | divergence_checker・`src.data`・`src.domain` のカバレッジ（合成データ・HTTP/yfinanceモック） |
| `test_cov_strategies.py` | `src/strategies` のカバレッジ（AI analyzer・Groq reviewer・consensus・戦略エンジン等・クライアントモック） |
| `test_cov_trading_bot.py` | `trading_bot.py` オーケストレータのカバレッジ（全依存MagicMock） |
| `test_dashboard_bot_status.py` | ダッシュボードAPIのプロセスベースbot状態解決 |
| `test_dual_strategy.py` | ペーパーポートフォリオ＋旧AIシグナルの双戦略比較（fake・チャート画像生成は実依存） |
| `test_engine_resilience.py` | エンジン耐障害：口座別エラー分離（401等）・quote stale・認証backoff、判断履歴・イベントガード・ストップ消失間隔修復・複数建玉・PATCH/409退行検知 |
| `test_groq_budget_counter.py` | Groq 日次バジェットカウンタとai_log出力 |
| `test_indicators.py` | `indicators.py` — SMA/EMA/RSI/MACD/ATR/ADX計算 |
| `test_ma_cross.py` | `ma_cross.py` — MAクロスオーバー戦略 |
| `test_patterns.py` | `pattern_detector.py` — 6チャートパターン検出 |
| `test_risk_manager.py` | `risk_manager.py` — リスク計算・適応的スケーリング |
| `test_saxo_realtime.py` | Saxoクライアント＋realtimeエンジン（stdlibのみ・ネットワークなし） |
| `test_sim_comparison.py` | `SimTrader.status()` のSIM口座比較データ（累計pips・決済数・口座残高キャッシュ） |
| `test_supervisor_technicals.py` | 監督（ユーちぇる）D1テクニカル＋AIテクニカルのstatus出力 |
| `test_team_strategy.py` | 第3戦略：AIチーム判断（ペーパーのみ・ネットワークなし） |

## 規約

トレード戦略のロジック（`src/strategies/`、`src/models/`）は**必ずテストを書く**。
新パターンや新リスクルールを追加した場合は対応テストを同一PRに含めること。
