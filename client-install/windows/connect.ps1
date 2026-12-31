# Purpose: connect Claude Desktop on Windows to the Mycelium server named in client.conf.
#
# Strategy: the Windows twin of macos/connect.sh. In third-party (3P) mode, the
# one with an AI gateway, the server is installed as an organization plugin
# under C:\Program Files\Claude\org-plugins, which Desktop installs on launch
# and which the tool-permission policy can cover; an https server goes in by
# URL, an http server through the local mcp-remote bridge. In standard mode the
# server is an entry in the user's claude_desktop_config.json that runs the
# bridge, for http and https alike. The endpoint is checked before anything is
# written.
#
# Entry point: connect.ps1 -Mode 3p|standard [-DryRun | -Uninstall].
#
# Scope: 3P mode writes under C:\Program Files (one administrator prompt).
# Standard mode writes only the user's own Claude config, after a backup.

param(
    [Parameter(Mandatory = $true)][ValidateSet('3p', 'standard')][string]$Mode,
    [switch]$Uninstall,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')

$Conf = Read-ClientConf
Assert-DefaultDataFolder
$ServerName = $Conf.SERVER_NAME
$PluginDir = Join-Path $OrgPlugins $Conf.PLUGIN_NAME
$StandardConfig = Join-Path (Get-StandardClaudeDir) 'claude_desktop_config.json'

# Runs a PowerShell command as administrator: one UAC prompt, then waits.
function Invoke-Elevated([string]$Command) {
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($Command))
    try {
        $process = Start-Process -FilePath 'powershell.exe' -Verb RunAs -Wait -PassThru -WindowStyle Hidden `
            -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', $encoded
        return $process.ExitCode
    } catch {
        return -1
    }
}

function Quote([string]$Text) { "'" + $Text.Replace("'", "''") + "'" }

function Read-StandardConfig {
    if (Test-Path -LiteralPath $StandardConfig) { return Read-JsonFile $StandardConfig }
    return New-Object PSObject
}

function Write-StandardConfig($Config) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $StandardConfig) | Out-Null
    if (Test-Path -LiteralPath $StandardConfig) {
        $backup = "$StandardConfig.backup-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
        Copy-Item -LiteralPath $StandardConfig -Destination $backup
        Write-Host "backed up -> $backup"
    }
    Write-JsonFile $StandardConfig $Config
    Write-Host "wrote     -> $StandardConfig"
}

# ------------------------------------------------------------------ uninstall

if ($Uninstall) {
    if ($Mode -eq 'standard') {
        $config = Read-StandardConfig
        if ($config.mcpServers) { $config.mcpServers.PSObject.Properties.Remove($ServerName) }
        if ($DryRun) { Write-Host "would remove mcpServers.$ServerName from $StandardConfig"; exit 0 }
        Write-StandardConfig $config
    } else {
        if (-not (Test-Path -LiteralPath $PluginDir)) { Write-Host "not installed: $PluginDir"; exit 0 }
        if ($DryRun) { Write-Host "would remove $PluginDir"; exit 0 }
        $null = Invoke-Elevated "Remove-Item -LiteralPath $(Quote $PluginDir) -Recurse -Force"
        if (Test-Path -LiteralPath $PluginDir) { Write-Host "FAILED to remove $PluginDir"; exit 1 }
        Write-Host "removed $PluginDir"
    }
    Write-Host 'Quit Claude Desktop and reopen it.'
    exit 0
}

# ---------------------------------------------------------------- preflight

Write-Host 'preflight'
$contentType = Get-EndpointContentType $Conf
Write-Host "  endpoint      $($Conf.SERVER_URL)"
if ($contentType) { Write-Host "  content-type  $contentType" } else { Write-Host '  content-type  <no response>' }
if (-not $contentType) {
    Write-Host '  -> the server is unreachable. Is it running, and are you on the right network or VPN?'
    exit 1
}
if (-not $contentType.StartsWith('text/event-stream')) {
    Write-Host '  -> wrong content type; Claude Desktop would refuse this endpoint.'
    Write-Host '     Check that the URL ends in /sse and that the Mycelium server is running.'
    exit 1
}
Write-Host '  -> the server answers'

# A bridge is needed everywhere except a 3P plugin for an https server.
if ($Mode -eq 'standard' -or (Test-HttpServer $Conf)) {
    $bridge = Resolve-Bridge -Install:(-not $DryRun)
    if (-not $bridge) { exit 1 }
    $serverEntry = Get-BridgeEntry $Conf $bridge
} else {
    $serverEntry = [ordered]@{ type = 'sse'; url = $Conf.SERVER_URL }
    if ($Conf.NGROK_HEADER -eq '1') { $serverEntry.headers = [ordered]@{ 'ngrok-skip-browser-warning' = '1' } }
}

# ---------------------------------------------------------- standard mode

if ($Mode -eq 'standard') {
    $config = Read-StandardConfig
    if (-not $config.mcpServers) { Set-JsonProperty $config 'mcpServers' (New-Object PSObject) }
    Set-JsonProperty $config.mcpServers $ServerName ([PSCustomObject]$serverEntry)
    Write-Host ''
    Write-Host "will set mcpServers.$ServerName in ${StandardConfig}:"
    ($serverEntry | ConvertTo-Json -Depth 10) -split "`n" | ForEach-Object { Write-Host "  $_" }
    if ($DryRun) { Write-Host ''; Write-Host '-DryRun: nothing written'; exit 0 }
    Write-Host ''
    Write-StandardConfig $config
    Write-Host ''
    Write-Host 'Next: quit Claude Desktop and reopen it.'
    exit 0
}

# ---------------------------------------------------------------- 3P mode

# A plugin at the same URL as an already-installed uploaded one is deduped by
# the app, and the loser's server is overridden with no-ops. Our own org
# install is not a conflict: re-running replaces it in place.
$registryRoots = @(
    (Join-Path $DataDir3p 'local-agent-mode-sessions'),
    (Join-Path $env:LOCALAPPDATA 'Packages\Claude_pzs8sxrjxfjjc\LocalCache\Roaming\Claude\local-agent-mode-sessions')
)
foreach ($root in $registryRoots) {
    if (-not (Test-Path -LiteralPath $root)) { continue }
    $registries = Get-ChildItem -LiteralPath $root -Recurse -Depth 4 -Filter 'installed_plugins.json' -ErrorAction SilentlyContinue
    foreach ($registry in $registries) {
        try { $installed = (Read-JsonFile $registry.FullName).plugins.PSObject.Properties.Name } catch { continue }
        foreach ($key in $installed) {
            $parts = $key.Split('@', 2)
            $marketplace = if ($parts.Count -gt 1) { $parts[1] } else { '' }
            if ($marketplace -ne 'org-provisioned' -and $parts[0].ToLower().Contains($Conf.PLUGIN_NAME.ToLower())) {
                Write-Host "CONFLICT: $key is already installed as an uploaded plugin."
                Write-Host 'Remove it from Customize > Plugins first, then run this again.'
                exit 1
            }
        }
    }
}

$version = (Get-Date).ToUniversalTime().ToString('yyyyMMdd-HHmmss')
$mcpJson = [ordered]@{ mcpServers = [ordered]@{ $ServerName = $serverEntry } }
$pluginJson = [ordered]@{
    name                   = $Conf.PLUGIN_NAME
    version                = $version
    description            = 'Mycelium AI data scientist. Connects Claude to a Mycelium workspace server.'
    author                 = [ordered]@{ name = 'Mycelium' }
    installationPreference = 'auto_install'
}
$versionJson = [ordered]@{ version = $version }

Write-Host ''
Write-Host "will write $PluginDir"
foreach ($pair in @(@('.claude-plugin\plugin.json', $pluginJson), @('.mcp.json', $mcpJson))) {
    Write-Host "  $($pair[0]):"
    ($pair[1] | ConvertTo-Json -Depth 10) -split "`n" | ForEach-Object { Write-Host "    $_" }
}
if ($DryRun) { Write-Host ''; Write-Host '-DryRun: nothing written'; exit 0 }

# Prepared as the user, then copied into place by one elevated step, so the
# administrator prompt appears once.
$staging = Join-Path ([IO.Path]::GetTempPath()) ("mycelium-plugin-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path (Join-Path $staging '.claude-plugin') | Out-Null
try {
    Write-JsonFile (Join-Path $staging '.claude-plugin\plugin.json') $pluginJson
    Write-JsonFile (Join-Path $staging 'version.json') $versionJson
    Write-JsonFile (Join-Path $staging '.mcp.json') $mcpJson
    Write-Host ''
    $copy = "if (Test-Path -LiteralPath $(Quote $PluginDir)) { Remove-Item -LiteralPath $(Quote $PluginDir) -Recurse -Force }; " +
            "New-Item -ItemType Directory -Force -Path $(Quote $PluginDir) | Out-Null; " +
            "Copy-Item -Path (Join-Path $(Quote $staging) '*') -Destination $(Quote $PluginDir) -Recurse -Force"
    $null = Invoke-Elevated $copy
} finally {
    Remove-Item -LiteralPath $staging -Recurse -Force -ErrorAction SilentlyContinue
}

foreach ($file in @('.claude-plugin\plugin.json', 'version.json', '.mcp.json')) {
    if (-not (Test-Path -LiteralPath (Join-Path $PluginDir $file))) {
        Write-Host "FAILED to write $(Join-Path $PluginDir $file)"
        Write-Host 'Usually administrator permission was not granted at the Windows prompt.'
        exit 1
    }
}
Write-Host "wrote $PluginDir (version $version)"
Write-Host ''
Write-Host 'Next: quit Claude Desktop and reopen it. The plugin installs and connects itself.'
