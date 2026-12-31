# Purpose: let researchers on Windows use every Mycelium tool without approving each call.
#
# Strategy: the Windows twin of macos/permissions.sh. In third-party (3P) mode,
# a managedMcpServers entry with transport "policy-only" in the active local
# config profile grants tools to the plugin-delivered server of the same name
# and locks the toggles. Standard mode has no such setting on disk, so there
# the script opens Desktop's connectors page and says what to set.
#
# Entry point: permissions.ps1 -Mode 3p|standard [-DryRun].
#
# Scope: no administrator rights. 3P mode writes only the active profile under
# %LOCALAPPDATA%\Claude-3p\configLibrary, after a backup.

param(
    [Parameter(Mandatory = $true)][ValidateSet('3p', 'standard')][string]$Mode,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')

$Conf = Read-ClientConf
Assert-DefaultDataFolder
$ServerName = $Conf.SERVER_NAME

if ($Mode -eq 'standard') {
    Write-Host 'A standard Claude account keeps tool permissions in the app, not in a file.'
    Write-Host "Set them once by hand: Customize > Connectors > $ServerName > Always allow."
    if (-not $DryRun) { Start-Process 'claude://claude.ai/customize/connectors' -ErrorAction SilentlyContinue }
    exit 0
}

if (-not (Test-Path -LiteralPath $MetaFile)) {
    Write-Host "No Claude-3p config profile found at $ConfigDir; set up the gateway first."
    exit 1
}
$profileId = Get-ActiveProfileId
$profilePath = Join-Path $ConfigDir "$profileId.json"
if (-not $profileId -or -not (Test-Path -LiteralPath $profilePath)) {
    Write-Host "Could not find the active profile named in $MetaFile"
    exit 1
}

$tools = @($Conf.TOOLS -split '\s+' | Where-Object { $_ })
$config = Read-JsonFile $profilePath
$policy = [ordered]@{}
foreach ($tool in $tools) { $policy[$tool] = 'allow' }
$entries = @($config.managedMcpServers | Where-Object { $_ -and $_.name -ne $ServerName })
$entries += [PSCustomObject][ordered]@{ name = $ServerName; transport = 'policy-only'; toolPolicy = [PSCustomObject]$policy }
Set-JsonProperty $config 'managedMcpServers' $entries

Write-Host "server:  $ServerName"
Write-Host "profile: $profileId"
Write-Host "tools:   $($tools.Count), all always allowed"
if ($DryRun) { Write-Host '-DryRun: nothing written'; exit 0 }

$backup = "$profilePath.backup-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
Copy-Item -LiteralPath $profilePath -Destination $backup
Write-JsonFile $profilePath $config
Write-Host "backed up -> $backup"
Write-Host "wrote     -> $profilePath"
Write-Host ''
Write-Host "The permission toggles for $ServerName are now locked to always allow;"
Write-Host 'that is the policy working. Quit Claude Desktop and reopen it.'
