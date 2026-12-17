@{
    # 検査対象の重大度（Error と Warning を検査）
    Severity     = @('Error', 'Warning')

    # 除外ルール設定
    # PSAvoidUsingWriteHost: コンソール対話出力・進捗表示用 Write-Host の使用を許容
    # PSUseDeclaredVarsMoreThanAssignments: スクリプトブロック内での一時変数代入の警告を除外
    ExcludeRules = @(
        'PSAvoidUsingWriteHost',
        'PSUseDeclaredVarsMoreThanAssignments'
    )
}
