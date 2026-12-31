# Purpose: point one user's Claude Desktop on Windows at an AI gateway
# (third-party mode).
#
# Strategy: the Windows twin of macos/gateway.sh. Claude Desktop reads
# third-party settings from a per-user JSON profile in
# %LOCALAPPDATA%\Claude-3p\configLibrary, selected by a sibling _meta.json.
# This script amends the active profile in place, so unrelated settings
# survive; the two telemetry disable flags are set true on every run. The API
# key is prompted for (hidden) or passed as a SecureString by the guided
# installer -- never as plain text on a command line. The gateway URL is the
# one the server's owner set in client.conf, unless -Url overrides it.
#
# Entry point: run it with no arguments for the interactive path, or -DryRun
# to see the resulting profile without writing anything.
#
# Scope: no administrator rights; writes only under the user's own
# %LOCALAPPDATA%. Static key only.

param(
    [string]$Url,
    [SecureString]$ApiKey,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')

$DefaultUrl = (Read-ClientConf).GATEWAY_URL

Assert-DefaultDataFolder

# ---------------------------------------------------------------- gather input

if (-not $Url) { $Url = $DefaultUrl }
if (-not $Url) { Write-Host 'no gateway URL given; nothing done'; exit 1 }
if (-not $Url.StartsWith('https://')) {
    Write-Host "refusing a non-https gateway URL: $Url"
    exit 1
}

if (-not $ApiKey) { $ApiKey = Read-Host 'Gateway API key (not echoed)' -AsSecureString }
$plainKey = [Runtime.InteropServices.Marshal]::PtrToStringAuto(
    [Runtime.InteropServices.Marshal]::SecureStringToBSTR($ApiKey))
if (-not $plainKey) {
    Write-Host 'no key entered; nothing done'
    exit 1
}

Write-Host ''
Write-Host "  gateway:    $Url"
Write-Host '  credential: static'
Write-Host "  config:     $ConfigDir"
Write-Host ''

# ------------------------------------------------------- reachability (no key)

try {
    $status = (Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 8).StatusCode
    Write-Host "reachability: HTTP $status (no credential sent)"
} catch [Net.WebException] {
    if ($_.Exception.Response) {
        Write-Host "reachability: HTTP $([int]$_.Exception.Response.StatusCode) (no credential sent)"
    } else {
        Write-Host 'reachability: could not reach host (continuing anyway)'
    }
}
Write-Host ''

# -------------------------------------------------------------- resolve target

New-Item -ItemType Directory -Force -Path $ConfigDir | Out-Null
$profileId = Get-ActiveProfileId
if ((Test-Path -LiteralPath $MetaFile) -and -not $profileId) {
    $aside = "$MetaFile.unreadable-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
    Copy-Item -LiteralPath $MetaFile -Destination $aside
    Write-Host "WARNING: $MetaFile is unreadable or names no profile."
    Write-Host "         copied to $aside and starting a fresh profile."
}
if (-not $profileId) {
    $profileId = [guid]::NewGuid().ToString()
    Write-Host "no active profile found; creating one ($profileId)"
} else {
    Write-Host "amending active profile $profileId"
}
$profilePath = Join-Path $ConfigDir "$profileId.json"

# ------------------------------------------------- build the merged config

$config = New-Object PSObject
if (Test-Path -LiteralPath $profilePath) {
    try { $config = Read-JsonFile $profilePath } catch { $config = New-Object PSObject }
}
Set-JsonProperty $config 'inferenceProvider' 'gateway'
Set-JsonProperty $config 'inferenceGatewayBaseUrl' $Url
# Forced on every run, whatever the prior profile said. Opting back in is a
# deliberate act, so it does not happen by inheriting an older config.
Set-JsonProperty $config 'disableEssentialTelemetry' $true
Set-JsonProperty $config 'disableNonessentialTelemetry' $true
Set-JsonProperty $config 'inferenceCredentialKind' 'static'
Set-JsonProperty $config 'inferenceGatewayApiKey' $plainKey
$config.PSObject.Properties.Remove('inferenceCredentialHelper')
$config.PSObject.Properties.Remove('inferenceCredentialHelperTtlSec')

$redacted = $config | ConvertTo-Json -Depth 20 | ConvertFrom-Json
Set-JsonProperty $redacted 'inferenceGatewayApiKey' '<prompted value>'
Write-Host "resulting $profileId.json:"
($redacted | ConvertTo-Json -Depth 20) -split "`n" | ForEach-Object { Write-Host "  $_" }
Write-Host ''

if ($DryRun) {
    Write-Host '-DryRun: nothing written'
    exit 0
}

# ------------------------------------------------------------------- write

if (Test-Path -LiteralPath $profilePath) {
    $backup = "$profilePath.backup-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
    Copy-Item -LiteralPath $profilePath -Destination $backup
    Write-Host "backed up  -> $backup"
}
Write-JsonFile $profilePath $config
Write-Host "wrote      -> $profilePath"

$meta = New-Object PSObject
if (Test-Path -LiteralPath $MetaFile) {
    try { $meta = Read-JsonFile $MetaFile } catch { $meta = New-Object PSObject }
}
$entries = @($meta.entries | Where-Object { $_ })
if (-not ($entries | Where-Object { $_.id -eq $profileId })) {
    $entries += [PSCustomObject]@{ id = $profileId; name = 'Default' }
}
Set-JsonProperty $meta 'entries' $entries
Set-JsonProperty $meta 'appliedId' $profileId
Write-JsonFile $MetaFile $meta
Write-Host "active     -> $profileId"

$plainKey = $null

Write-Host ''
Write-Host 'Done. Fully quit Claude Desktop and reopen it.'
Write-Host "To revert, restore the backup printed above over $profileId.json and relaunch."
