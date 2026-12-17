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

（概要は次回作業時に記録する）
> 命名規則の例外: 既存リポジトリ名 `ai-trading-tool` は改名しない（デプロイ・リンク破壊回避）。公開範囲も所有者の決定を維持する。
<!-- SECTION:PROJECT_CUSTOM_END -->
