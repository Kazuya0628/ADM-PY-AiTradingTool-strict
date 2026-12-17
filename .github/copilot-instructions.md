# GitHub Copilot 開発指示書

共通原則・合意ゲート・PR判定基準はリポジトリルートの `AGENTS.md` に準拠する。コード提案・補完・チャット時は以下を厳守すること。

## 1. シンプル設計とコードスタイル（トークン・手戻り最小化）
- **シンプルさ最優先・過剰抽象化の禁止:** 要求仕様にない処理を推測や先回りで追加しない（`AGENTS.md` 3.1・3.4項のドキュメント更新・共通ナレッジ提案義務を除く）。単用途コードへの不要な関数・クラス分割や起こり得ないケースのエラーハンドリングを避け、**50行で書けるものを200行にしない**（不要な分岐は全分岐テスト義務を膨張させ手戻りの原因になる）。
- **外科的変更とスタイル追従:** 指示スコープ外のファイル構成改変・リファクタリング、および隣接する無関係なコード・コメントの「ついで改善」を行わない。1関数・1コンポーネントは単一責任でコンパクトに保ち、既存コードのスタイル・命名に完全に合わせる。
- **厳格な型安全性とモダン構文:** TS は `strict: true`（`any`・暗黙キャスト禁止）、Python は型ヒント明記（Flake8 複雑度10以下・1行127文字以内）、PowerShell は承認済み動詞（`Verb-Noun`）を使用。可能な限り `const`・読取専用・モダン構文を用い、不要コード・未参照 import・コメントアウトは即削除する。
- **文字コード境界の厳守:** 本番 PowerShell（`.ps1`, `.psm1`, `.psd1` ※`tests/` 配下・`*.Tests.ps1` 除外）と CSV（`.csv`）は非ASCII文字の有無を問わず **`[System.Text.UTF8Encoding]::new($true)` 等で UTF-8 with BOM（`EF BB BF`）** で保存する。JSON（`package.json`, `tsconfig.json` 等）・JS/TS・Python・Markdown・YAML は **BOM なし UTF-8** を厳守する（BOM 混入によるビルド破綻防止）。

## 2. 目的駆動の実装と AI 自律カバレッジ防衛
- **バグ再現先行とテスト同時作成:** バグ修正時は当てずっぽうで書き換えず、まず再現テストまたは最小検証で原因を特定してから修正する。実行可能コード（`src/`, `scripts/` 等）を変更・追加する PR では必ず同一 PR 内で単体テスト（`tests/` 配下の `*.test.*`, `*.Tests.ps1`, `test_*.py`）を作成・更新する（純設定・文書単独変更は除外）。
- **全分岐網羅・カバレッジ非回帰:** 条件分岐（`if`, `switch`, `try-catch`, 三項演算子等）追加時は正常系＋全分岐・境界値・異常系（DB/SharePoint/Graph等の外部通信はモック化）を網羅する。着手前にベースブランチ（`main`）のカバレッジを把握し、70%以上かつ **0.01% の低下も許さない**（低下時は人間に聞く前にAI自身が未通過行を特定・補強してから完了報告する）。
- **テストの妥協・形骸化禁止:** `.skip`、`xit`、`xdescribe`、`-Skip`、`@pytest.mark.skip`、`pytest.skip()`、`@unittest.skip`、空 `catch`、`echo ... && exit 0`、`--passWithNoTests` の使用を固く禁ずる。

## 3. 機密情報保護とプレースホルダー
- APIキー、パスワード、トークン、秘密鍵、認証トークン付きURL（SAS/Webhook/`sig=`等）、実在社員名、本番業務データを出力しない。実行コード（`src/`, `scripts/`）・テストデータ・横断リポジトリ（`ADM-PS-OrgManagement-strict`, `docs/adr/`）では社内URL・本番テナント情報もプレースホルダーを使用する。実 `.env`・秘密鍵（`.pfx`/`.pem`/`.key`）・一時ファイル（`issue-body.md`/`pr-body.md`）はコミットしない。
- 環境変数（`process.env.*`, `os.environ`, `os.getenv`, `$env:*`, `dotenv` 等）を新規参照時はダミー値・説明付きの `.env.example`（または `.env.sample`）を同時作成・更新する。
- **非機密の構成メタデータ例外:** 個別案件の Private リポジトリの `docs/`・`README.md`・`config/` および Power Platform 定義（フロー定義 JSON、`customizations.xml` 等）では、認証情報・個人情報を含まない構成メタデータ（Azure リソース識別子、Key Vault シークレット名のみ、テナント/クライアント ID、SharePoint サイト URL/パス、GUID 等）の記載を許容する（詳細は `SECURITY.md` 第4節参照）。

## 4. 合意徹底・勝手な判断の禁止
- **未定義仕様は即時質問:** 仕様書・Issue に明記がない事項は推測で決め打ちせず「確認が必要です」と明示して質問し、回答を得てから実装する。
- **合意ゲート遵守:** `AGENTS.md` の Gate 1（Issue・ブランチ前）、Gate 2（実装仕様・テスト計画・3.1文書要否の合意後／編集前）、Gate 3（精査・保証合意後／PR作成前）で必ず一時停止する。
- **無断削除・作成者推測の禁止:** フォルダ名が `tmp` や `temp` であっても一時ゴミと決めつけず、Git 未追跡フォルダ（`tmp/`, `scratch/` 等）の独断削除（`Remove-Item -Recurse` 等）を行わない（削除時は事前一覧提示と明示許可が必須、自動削除可は `issue-body.md` / `pr-body.md` のみ。PRマージ後・ブランチ切替時の自発的クリーンアップ抱き合わせ実行も禁止）。OS/Git 設定からの著作権・作成者表記の推測付与を行わない。PR 本文には必ず `Fixes #<Issue番号>` を記載する。
- **Issue / PR 本文の冒頭要約（詳細省略禁止）:** AI が Issue・PR 本文を作成・起票する際は、テンプレートの各項目や詳細を省略・削減せず記載したうえで、**本文の冒頭に `## 要約（3〜4行）` を設け、目的・主な変更/事象・影響や確認ポイントの要点を 3〜4 行で簡潔に記載する**。

## 5. 正本・共通ナレッジとセクション境界
- **正本:** [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md)、[`TECH_STACK.md`](../TECH_STACK.md)、各リポジトリの `docs/adr/`（共通ナレッジ）（`AGENTS.md` 3.3・3.4項に従い MCP または `gh` CLI＋`git` で開発開始・エラー時の検索・フォルダ確認、および解決・検証完了時の**自律提案**・ブランチ作成・PR提出を行う。`main` 直書込・自動マージ禁止）。コードコメントとチャット回答は**日本語**で簡潔に記述する。
- **セクション境界厳守:** `AGENTS.md`, `TECH_STACK.md`, `README.md`, `docs/ARCHITECTURE.md` の上段 `ORG_GOVERNANCE` 領域を編集・削除せず、`PROJECT_CUSTOM` 内のみ編集する（境界タグ自体を削除・移動・重複作成しない）。

## 6. スタック別の必須構成
- **Node.js / SPFx:** `.nvmrc` には `TECH_STACK.md` の具体メジャー番号（例: `22`、`lts/*` 禁止）を記載。純 TS/Node.js は `test` スクリプト必須（`build`/`lint` 任意、`npm test` で `all files | <Line%>` を出力）。モノレポ `workspaces` 時はルート `node_modules` シンボリックリンクを参照。未初期化 SPFx は最小稼働 `package.json`（Heft は `build` 必須、非 Heft は `build`/`lint`/`test`）＋ `tests/sample.test.js`（`node:test` 形式、本開発は `Jest`）を配備。依存マニフェスト変更時は所有者事前合意の上、同一 PR で `TECH_STACK.md` を更新する。
- **PowerShell:** Pester ドットソース時のハング・副作用防止のため関数定義と実行部を分離し、実行部を `if ($MyInvocation.InvocationName -ne '.') { ... }` で囲む。
- **Python:** `requirements.txt` または `pyproject.toml` と `tests/test_*.py` を必須とする。

## 7. AIスキル（`.github/skills/`）
- `.github/skills/<skill-name>/SKILL.md` 作成・編集時は先頭に YAML フロントマター（`name`, `description`）を必須とし、相対パス参照（`references/*`, `scripts/*` 等）のリンク切れがないことを確認する。
