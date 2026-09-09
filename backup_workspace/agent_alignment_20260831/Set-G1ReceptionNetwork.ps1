[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$DreamBaseUrl,
    [Parameter(Mandatory = $true)][string]$DreamReviewUrl,
    [Parameter(Mandatory = $true)][string]$VlaBaseUrl,
    [Parameter(Mandatory = $true)][string]$AgentHost
)

$ErrorActionPreference = "Stop"
$BrainRoot = "C:\Program Files (x86)\brain"
$ConfigPath = Join-Path $BrainRoot "master\config.yaml"
$ToolsPath = Join-Path $BrainRoot "tools"
$NetworkPath = Join-Path $ToolsPath "g1_reception_network.json"
$BackupRoot = Join-Path $BrainRoot "backup_network_sync"
New-Item -ItemType Directory -Force -Path $ToolsPath, $BackupRoot | Out-Null

$text = [IO.File]::ReadAllText($ConfigPath)
$updated = [regex]::Replace(
    $text,
    '(?m)^(\s*dream_base_url:\s*)"[^"]*"\s*$',
    ('$1"{0}"' -f $DreamBaseUrl)
)
$updated = [regex]::Replace(
    $updated,
    '(?m)^(\s*vla_base_url:\s*)"[^"]*"\s*$',
    ('$1"{0}"' -f $VlaBaseUrl)
)
if ($updated -eq $text -and (
        $text -notmatch [regex]::Escape($DreamBaseUrl) -or
        $text -notmatch [regex]::Escape($VlaBaseUrl))) {
    throw "Agent master config did not contain replaceable reception URLs."
}
if ($updated -ne $text) {
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    Copy-Item -LiteralPath $ConfigPath -Destination (
        Join-Path $BackupRoot "config_$stamp.yaml")
    [IO.File]::WriteAllText(
        $ConfigPath, $updated, [Text.UTF8Encoding]::new($false))
}

$network = [ordered]@{
    contract_version = "fq/reception-network/v1"
    agent_host = $AgentHost
    dream_base_url = $DreamBaseUrl
    dream_review_url = $DreamReviewUrl
    vla_base_url = $VlaBaseUrl
}
[IO.File]::WriteAllText(
    $NetworkPath,
    ($network | ConvertTo-Json -Depth 4) + [Environment]::NewLine,
    [Text.UTF8Encoding]::new($false)
)
Write-Output "AGENT_RECEPTION_NETWORK_SYNC_OK"
