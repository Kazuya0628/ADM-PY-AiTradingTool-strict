# 技術スタック標準・命名規則

<!-- SECTION:ORG_GOVERNANCE_START (共通ガバナンス領域：直接編集厳禁・ADM-PS-OrgManagement-strict同期対象) -->
本ドキュメントは、本リポジトリにおける採用技術、検証済みバージョン、および命名規則の単一正本である。
組織標準ガイドライン（1.2系・個人アカウント適応版）第3章3.1節および管理者セットアップマニュアルに基づき運用される。
AIエージェントおよび開発者は、実装・命名・依存関係追加時に必ず本ドキュメントに準拠すること。

---

## 1. リポジトリ命名規則
新規リポジトリは以下の命名フォーマットを原則とする。**既存リポジトリは改名しない**（デプロイ・リンク・交換先の破壊を避けるため）。既存名が規則外の場合は例外として `README.md` の `PROJECT_CUSTOM` にその旨を明記する。公開範囲（public/private）も所有者の決定を維持し、変更は所有者の明示承認を必須とする。

### 命名フォーマット
`[スコープ]-[主要技術]-[機能名][-strict]`

| 要素 | 選択肢 | 意味 |
| :--- | :--- | :--- |
| **スコープ** | `ADM` / `ALL` / `DEV` | 管理用 / 全社用 / 検証用 |
| **主要技術** | `SPFX` / `PS` / `PA` / `PAD` / `TS` / `PY` | SPFx / PowerShell / Power Platform / Power Automate Desktop / TypeScript / Python |
| **機能名** | PascalCase | 機能を表す簡潔な名称（例: お知らせ表示、ユーザー同期、ログ出力など） |
| **サフィックス** | `-strict`（付与または省略） | 不可逆操作、データ削除、大量変更、外部送信を伴う場合に**必須付与** |

### 命名例
- **通常リポジトリ（所有者 1名の確認でマージ可能）:**
  - `ALL-SPFX-PortalNotice`: 全社向けお知らせパーツ
  - `ADM-PS-ExportUsers`: ユーザー情報エクスポートツール
- **厳格リポジトリ（所有者の承認必須）:**
  - `ADM-PS-SyncMailbox-strict`: メールボックス同期・更新・削除を伴う自動化ツール
  - `ALL-TS-MemberProvisioning-strict`: ユーザー権限付与・アカウント更新スクリプト

---

## 2. 実行ランタイム・基盤環境（共通配置原則）
開発環境、ローカル環境、自動検査環境における差異を排除するため、以下の基盤環境を採用する。

- **ローカル開発作業フォルダー（共通原則）:**
  - 標準配置場所: `C:\dev\<リポジトリ名>`（または `C:\repos\<リポジトリ名>`）
  - 配置禁止場所: **PCのダウンロードフォルダー（`Downloads`）、デスクトップ（`Desktop`）、ドキュメント（`Documents`）、およびクラウド同期対象フォルダー（`OneDrive` 等）でのクローン・作業は厳禁**とする（誤削除、無関係な一時ファイルの誤コミット、WindowsのMAX_PATH 260文字制限エラー、同期競合によるGit破損を防止するため）。

---

## 3. コード・識別子命名規則
プロジェクト全体の一貫性を保ち、可読性を最大化するため、以下のコーディング規約を遵守する。

### 3.1 TypeScript / Web 共通規約
| 対象 | 命名規則 | 適用例 |
| :--- | :--- | :--- |
| **ファイル & ディレクトリ** | `kebab-case` | `user-service.ts`, `portal-header.tsx`, `auth/` |
| **クラス & コンポーネント** | `PascalCase` | `UserProfile`, `NotificationBanner`, `AuthManager` |
| **関数 & メソッド** | `camelCase` | `getUserProfile()`, `calculateTotal()`, `handleSubmit()` |
| **変数 & プロパティ** | `camelCase` | `userData`, `retryCount`, `isLoading` |
| **定数** | `UPPER_SNAKE_CASE` | `MAX_RETRY_COUNT`, `DEFAULT_TIMEOUT_MS`, `API_ENDPOINT` |
| **型定義・インターフェース** | `PascalCase`（接頭辞を付与しない） | `UserProfile`, `ChangeLog`, `TaskStatus` |

### 3.2 PowerShell 共通規約
| 対象 | 命名規則 | 適用例 |
| :--- | :--- | :--- |
| **スクリプトファイル名** | `Verb-Noun.ps1` | `Invoke-PadFlow.ps1`, `Start-Provisioning.ps1` |
| **関数名・コマンドレット** | `Verb-Noun`（承認済み動詞を使用） | `Get-UserReport`, `Set-ConfigData` |
| **パラメーター名** | `PascalCase` | `$InputPath`, `$Credential` |
| **変数名** | `camelCase` または `PascalCase` | `$targetList`, `$ItemCount` |
| **文字コード（重要）** | `UTF-8 with BOM` | PSScriptAnalyzer（`PSUseBOMForUnicodeEncodedFile`）および文字化け防止のため必須 |

---

## 4. 依存関係の追加・更新ルール
1. **動作確認済みバージョンの採用と記録:**
   - 外部ライブラリと実行環境は、AIが都度異なる版を選ばないよう、利用技術の対応範囲、脆弱性情報、既存プロジェクトとの互換性を確認して動作確認が取れた検証済みの版を採用し、単一正本である本ドキュメント（`TECH_STACK.md`）へ記録する。
   - 一律の完全固定は強制しない。Node.js 等のプロジェクトでは `.nvmrc` および `package-lock.json` 等のロックファイルを登録して環境再現性を確保する（パッケージ追加時にバージョンを固定したいプロジェクトのみ `.npmrc` の `save-exact=true` を有効化する。他技術では本ドキュメントで指定した同等の仕組みを適用する）。
2. **新規ライブラリ導入時の事前合意:**
   - 新しい外部パッケージを導入する場合は、独断で設定ファイルを更新せず、事前に所有者（`@Kazuya0628`）へ相談して合意を得ること。
   - 合意後、本ドキュメントの個別領域テーブルに動作確認済みバージョンと選定理由を追記してプルリクエストを作成する。
3. **脆弱性対応・アップデート:**
   - Dependabot、CIによる版指定検査、ランタイム固定の具体設定は、対象技術とGitHub環境で動作確認してから標準化する。検証前に自動更新案を取り込まず、更新理由、互換性、テスト結果をプルリクエストへ記録する。
<!-- SECTION:ORG_GOVERNANCE_END -->

<!-- SECTION:PROJECT_CUSTOM_START (プロジェクト個別領域：案件ごとに自由に編集) -->
## 本プロジェクトの採用技術スタック & 検証済みベースライン

- 採用技術: Python
- 検証済みバージョンは未記録。依存関係の追加・版変更時に、動作確認済みの版をここへ同時記録する。
<!-- SECTION:PROJECT_CUSTOM_END -->
