# ai-trading-tool

<!-- SECTION:ORG_GOVERNANCE_START (共通ガバナンス領域：直接編集厳禁・ADM-PS-OrgManagement-strict同期対象) -->
<details>
<summary>📘 組織標準ガイドライン・正本ドキュメント（1.2系／クリックして展開）</summary>

本リポジトリは組織標準ガイドライン（1.2系・個人アカウント適応版）準拠の AI 協調型開発リポジトリです（利用AIは所有者が許可したものに限る。機密情報・認証情報を未許可の外部AIへ入力しない）。

- **正本ドキュメント:** [`AGENTS.md`](AGENTS.md)（開発フロー・合意ゲート・変更権限境界） / [`TECH_STACK.md`](TECH_STACK.md)（技術標準・命名規則） / [`SECURITY.md`](SECURITY.md)（脆弱性窓口・禁止事項） / [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)（設計・復旧手順） / [`docs/adr/`](docs/adr/)（設計判断記録）
- **開発・PR基本ルール:** `main` 直接プッシュ禁止。作業ブランチから PR を起票し、単体テスト同時作成・CI合格・担当者による正確性保証のうえ Squash マージ（通常ルート＝所有者確認／厳格ルート＝所有者の明示承認必須）。
- **編集境界・初期設定:** 本セクション（`ORG_GOVERNANCE`）の直接編集は禁止。案件固有の記述は下段 `PROJECT_CUSTOM` のみ編集すること（`ADM-PS-OrgManagement-strict` からの新規立ち上げ時は初期セットアップPRで `.github/CODEOWNERS` の先頭 `*` 保護行を解除する）。

</details>
<!-- SECTION:ORG_GOVERNANCE_END -->

<!-- SECTION:PROJECT_CUSTOM_START (プロジェクト個別領域：案件ごとに自由に編集) -->
## プロジェクト概要

ドル円「監督基準モニター」のはやちゃん判断（ユーちぇる監督の基準8項目＋
テクニカル・タイミング分析）で、Saxo Bank OpenAPIへリアルタイムに
自動売買するアプリ（2026-12-20にOANDA/Twelve Data接続から切替）。

- **常時稼働**: `python main.py --realtime`（標準ライブラリのみ）。
  Saxo価格を5秒間隔、判断を30秒間隔で監視し、買い/売り判断で即エントリー。
- **ルール**: ドル円1,000通貨・最大1建玉・損切り30pips必須（関連ストップ注文）・
  利確は事前に置かずトレーリング（+30pipsで損切りを建値へ移し、以降は
  最良価格−30pipsで連続追随（1pips刻み）、逆行方向へは動かさない。
  旧記載の「+60で+30ロック」の段階制ではなく、この連続追随を仕様とする
  ——2026-12-26 オーナー指示により現行実装を正として確定）・判断反転で決済・
  SIMは0〜7時JSTも新規可（本番liveは0〜7時新規なしを維持）・
  判断が90分より古ければ入らない・日次損失60pipsで新規停止（実現pipsのみで
  判定、既存建玉は決済しない）・キルスイッチ付き。
- **skip時の建玉**: 見送り判断・判断が古い場合でも建玉は維持する
  （決済はストップ/トレーリングと判断反転のみ。無効条件が晴れた場合の
  機械決済は実装しない——2026-12-26時点の仕様。オーナーが変更したくなったら
  別途決定する）。
- **量の写像根拠**: 1,000通貨・損切り30pips・TPなし・最大1建玉は
  トライアル運用のオーナー承認値（2026-12-20・コード内 owner-approved
  コメントと同じ由来）。基準文書の「許容損失1〜2%・RR1:2〜1:3」から
  この固定値への写像はオーナー承認済みの簡略化であり、自動計算はしない。
- **運用の正（deploy系との差分）**: 現行の正の稼働形態は
  `fedwatch/saxo-realtime.service`（systemd user unit・`--realtime` あり・
  `REALTIME_DATA_DIR=fedwatch/realtime`）。`deploy/install.sh` が生成する
  サービス定義は旧ペーパー常駐であり現行とは一致しない（校閲F19）。
  二重起動防止は DASHBOARD_PORT の衝突に依存しているため、同一マシンで
  複数有効化しないこと。
- **接続**: 既定はSaxo SIM（デモ・仮想資金）。本番（live）は
  `SAXO_ENV=live` に加え `SAXO_LIVE_CONFIRM` の明示設定が無いと起動しない。
  認証は Museコネクタ（VM運用）/ OAuthリフレッシュトークン（自前サーバー）/
  アクセストークン の3方式（`.env.example`参照）。
- **判断フィード**: `JUDGMENT_FILE`（監督基準モニターの
  gethayachananalysisを1時間ごとに書き出したJSON）または `JUDGMENT_URL`。
- **ダッシュボード**: 起動中 `http://127.0.0.1:8765/` に価格・判断・建玉・
  ストップ・イベント・キルスイッチをリアルタイム表示。
- **ドル円専用**: `INSTRUMENT`（旧 `TRADE_INSTRUMENT`）にUSD_JPY以外を
  設定すると起動を拒否する。
- **戦略比較（ペーパー）**: はやちゃん判断と従来AI戦略（Geminiチャート
  分析、1時間ごと・確度55%以上で採用）が、同一のSaxoリアルタイム価格・
  同一ルール（1,000通貨・損切り30pips・利確なしトレーリング・判断反転で
  決済・日次損失60pipsで新規停止）でペーパー建玉を運用し、ダッシュ
  ボードに累計pips/円・勝率・PF・最大DD・取引数を並べて表示する。
  約定は実bid/ask（スプレッド込み）。はやちゃん判断は従来どおりSaxo SIM
  への実注文も継続し、従来AI戦略も `SAXO_AI_CONNECTOR`（2つ目のSIM
  口座のMuseコネクタ）を設定すると同一ルールでその口座へ実注文する
  （未設定時はペーパーのみ）。ペーパー比較は公平比較のため併走する。
  **入力データ・周期の不均衡（比較解釈の限定・校閲F3）**: 3戦略はルールと
  約定は同一だが、入力と周期が異なる——はやちゃん＝ファンダ＋D1テクニカル
  のフル判断（1時間ごと更新）／従来AI＝H1チャート画像のみ（1時間ごと）／
  AIチーム＝H1テクニカル要約のみでファンダデータを供給されない（4時間ごと）。
  ファンダで方向を出す基準のため、AIチーム戦略は構造的に見送りに偏る。
  この比較は「判断力の差」でなく「入力データ・周期の差」を含むため、
  AIチーム戦略の成績はその限定のもとで解釈すること（データ供給を均す
  改善はオーナー判断事項）。Gemini認証は Museコネクタ（`GEMINI_AUTH=muse`、
  既定）または `GEMINI_API_KEY`。Google AI Proのサブスク枠はAPI利用を
  含まない。
- **第3戦略（AIチーム判断・ペーパーのみ）**: AIチーム運用ボードへ
  `scripts/team_analysis_request.py` が生成するドル円H1要約タスクを登録し、
  チームのJSON回答（buy/sell/skip・確度・根拠）を同スクリプト `--parse` で
  `TEAM_JUDGMENT_FILE`（既定 `<REALTIME_DATA_DIR>/team-judgment.json`）へ
  書き出す。エンジンは同一ルールでペーパー建玉のみ運用し（SIM実注文なし）、
  判断が6時間（`TEAM_JUDGMENT_MAX_AGE_MIN`）より古い／ファイルが無い場合は
  見送りとして理由をダッシュボードに表示する。Gemini戦略は継続。
- **旧モード**: Gemini分析＋ペーパートレードは `DATA_SOURCE=oanda|twelvedata`
  で従来どおり（`python main.py`）。
- **テスト**: `pytest tests/test_saxo_realtime.py tests/test_dual_strategy.py tests/test_ai_sim_trading.py tests/test_team_strategy.py`
> 命名規則の例外: 既存リポジトリ名 `ai-trading-tool` は改名しない（デプロイ・リンク破壊回避）。公開範囲も所有者の決定を維持する。
<!-- SECTION:PROJECT_CUSTOM_END -->
