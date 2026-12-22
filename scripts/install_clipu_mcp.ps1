param(
    [string]$ApiUrl = "http://127.0.0.1:8000",
    [string]$ApiToken = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$PyExe = (Get-Command python).Source

$Targets = @(
    "$env:APPDATA\Claude\claude_desktop_config.json",
    "$env:USERPROFILE\.claude.json",
    "$env:USERPROFILE\.gemini\antigravity\mcp_config.json",
    "$env:USERPROFILE\.cursor\mcp.json"
)

foreach ($CfgPath in $Targets) {
    $ParentDir = Split-Path -Parent $CfgPath
    if (-not (Test-Path $ParentDir)) {
        continue
    }
    $Data = @{ mcpServers = @{} }
    if (Test-Path $CfgPath) {
        Copy-Item $CfgPath "$CfgPath.bak" -Force
        try {
            $Raw = Get-Content $CfgPath -Raw | ConvertFrom-Json -AsHashtable
            if ($Raw -is [hashtable]) {
                $Data = $Raw
            }
        } catch {
            Write-Warning "Skipping unreadable JSON: $CfgPath"
            continue
        }
    }
    if (-not $Data.ContainsKey("mcpServers") -or -not ($Data["mcpServers"] -is [hashtable])) {
        $Data["mcpServers"] = @{}
    }
    $Data["mcpServers"]["clipu"] = @{
        command = $PyExe
        args = @("-m", "mcp_server.clipu_mcp")
        cwd = $RepoRoot
        env = @{
            CLIPU_API_URL = $ApiUrl
            CLIPU_API_TOKEN = $ApiToken
        }
    }
    $Data | ConvertTo-Json -Depth 8 | Set-Content -Path $CfgPath -Encoding UTF8
    Write-Host "Merged clipu MCP server into $CfgPath (backup at $CfgPath.bak)"
}
