# Purpose: one guided installer that connects a researcher's Claude Desktop on
# Windows to the Mycelium server named in client.conf.
#
# Strategy: the Windows twin of macos/install.sh. The server's owner decided,
# when building this package, whether researchers use an AI gateway; that sets
# Claude Desktop's mode and so how it connects. With a gateway (third-party
# mode) the researcher types only their API key, and the server becomes an
# organization plugin with every tool pre-allowed; without one (a claude.ai
# account) it becomes a bridge entry in the user's Claude config, and tool
# permissions are set once by hand. The scripts beside
# this one -- gateway.ps1, connect.ps1, permissions.ps1 -- do the writing; this
# file gathers input up front, runs each one with its output captured to a log,
# restarts Desktop, and checks that the server actually connected.
#
# Entry point: double-click Install.cmd, or run this file with -DryRun to run
# every step in its own dry-run mode and change nothing.
#
# Scope: Windows. Windows asks for administrator permission once, only in
# third-party mode, for the plugin under C:\Program Files. Quits and reopens
# Claude Desktop only after asking.
#
# The file is plain ASCII on purpose: Windows PowerShell 5.1 misreads UTF-8
# without a byte-order mark, so every symbol is built from its character code.

param([switch]$DryRun)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')

$Conf = Read-ClientConf
$ServerName = $Conf.SERVER_NAME
$ConnectTimeoutSec = 120
$script:StageCurrent = 0
$StageTotal = 3

$LogDir = Join-Path $env:LOCALAPPDATA 'Mycelium\Logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir "install-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
New-Item -ItemType File -Force -Path $Log | Out-Null

# ------------------------------------------------------------------ UI pieces

[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false
$Check = [char]0x2713; $Cross = [char]0x2717; $Dot = [char]0x00B7; $Bar = [char]0x2502
$Corner = @{ TL = [char]0x256D; TR = [char]0x256E; BL = [char]0x2570; BR = [char]0x256F; H = [char]0x2500 }
# Braille spinner in Windows Terminal; the legacy console's font may lack it.
if ($env:WT_SESSION) {
    $Frames = @(0x280B, 0x2819, 0x2839, 0x2838, 0x283C, 0x2834, 0x2826, 0x2827, 0x2807, 0x280F) | ForEach-Object { [string][char]$_ }
} else {
    $Frames = @('|', '/', '-', '\')
}

function Show-Banner {
    $lines = @('Mycelium Installer', 'Connects Claude Desktop to your Mycelium server')
    if ($DryRun) { $lines += 'dry run: nothing will be changed' }
    $width = 54
    $rule = [string]$Corner.H * $width
    Write-Host ($Corner.TL + $rule + $Corner.TR) -ForegroundColor Cyan
    Write-Host ($Bar + (' ' * $width) + $Bar) -ForegroundColor Cyan
    foreach ($line in $lines) {
        Write-Host $Bar -ForegroundColor Cyan -NoNewline
        $color = if ($line -eq $lines[0]) { 'Cyan' } else { 'DarkGray' }
        Write-Host ('  ' + $line.PadRight($width - 2)) -ForegroundColor $color -NoNewline
        Write-Host $Bar -ForegroundColor Cyan
    }
    Write-Host ($Bar + (' ' * $width) + $Bar) -ForegroundColor Cyan
    Write-Host ($Corner.BL + $rule + $Corner.BR) -ForegroundColor Cyan
    Write-Host ''
}

function Show-Section([string]$Title) { Write-Host ''; Write-Host $Title -ForegroundColor Cyan }
function Show-Stage([string]$Title) {
    $script:StageCurrent++
    Show-Section "[$script:StageCurrent/$StageTotal] $Title"
}
function Show-KeyValue([string]$Key, [string]$Value) {
    Write-Host ('  ' + $Key.PadRight(18)) -ForegroundColor DarkGray -NoNewline
    Write-Host " $Value"
}
function Show-Info([string]$Text)    { Write-Host "  $Dot " -ForegroundColor DarkGray -NoNewline; Write-Host $Text }
function Show-Success([string]$Text) { Write-Host "  $Check " -ForegroundColor Green -NoNewline; Write-Host $Text }
function Show-Warn([string]$Text)    { Write-Host '  ! ' -ForegroundColor Yellow -NoNewline; Write-Host $Text }
function Show-Error([string]$Text)   { Write-Host "  $Cross " -ForegroundColor Red -NoNewline; Write-Host $Text }
function Show-Panel([string[]]$Lines) {
    Write-Host ''
    foreach ($line in $Lines) { Write-Host "  $Bar " -ForegroundColor DarkGray -NoNewline; Write-Host $line }
}

function Confirm-Yes([string]$Question) {
    Write-Host '  ? ' -ForegroundColor Cyan -NoNewline
    Write-Host "$Question " -NoNewline
    Write-Host '[Y/n] ' -ForegroundColor DarkGray -NoNewline
    $answer = Read-Host
    return -not ($answer -match '^[nN]')
}

function Confirm-No([string]$Question) {
    Write-Host '  ? ' -ForegroundColor Cyan -NoNewline
    Write-Host "$Question " -NoNewline
    Write-Host '[y/N] ' -ForegroundColor DarkGray -NoNewline
    $answer = Read-Host
    return ($answer -match '^[yY]')
}

function Read-Answer([string]$Question, [string]$Hint) {
    Write-Host '  ? ' -ForegroundColor Cyan -NoNewline
    Write-Host "$Question " -NoNewline
    Write-Host "$Hint " -ForegroundColor DarkGray -NoNewline
    return Read-Host
}

# Runs one of the scripts with all of its output appended to the log. On
# failure, shows the last lines this step logged.
function Invoke-Step([string]$Title, [string]$Script, [hashtable]$Arguments) {
    $start = @(Get-Content -LiteralPath $Log).Count
    Add-Content -LiteralPath $Log -Value "== $Title"
    $global:LASTEXITCODE = 0
    try {
        & (Join-Path $PSScriptRoot $Script) @Arguments *>&1 | Out-File -LiteralPath $Log -Append -Encoding utf8 -Width 500
    } catch {
        # A script that throws instead of exiting is a failed step, not a crash.
        Add-Content -LiteralPath $Log -Value "error: $($_.Exception.Message)"
        $global:LASTEXITCODE = 1
    }
    if ($LASTEXITCODE -eq 0) { return $true }
    Show-Error $Title
    Get-Content -LiteralPath $Log | Select-Object -Skip $start | Select-Object -Last 12 | ForEach-Object {
        Write-Host "      $Bar " -ForegroundColor DarkGray -NoNewline; Write-Host $_
    }
    return $false
}

function Stop-Install {
    Write-Host ''
    Show-Error "Install stopped at step [$script:StageCurrent/$StageTotal]. Later steps were not run."
    Show-Panel @("Full log: $Log", "Send that file to your Mycelium server's owner if you need help.")
    exit 1
}

# --------------------------------------------------------- state inspection

# Starts Claude Desktop: a packaged install through its app id, otherwise the
# executable it was last running from.
function Start-Claude([string]$ExecutablePath) {
    $package = Get-ClaudePackage
    if ($package) {
        $appId = ($package | Get-AppxPackageManifest).Package.Applications.Application.Id | Select-Object -First 1
        Start-Process "shell:AppsFolder\$($package.PackageFamilyName)!$appId"
    } elseif ($ExecutablePath) {
        Start-Process -FilePath $ExecutablePath
    }
}

# The gateway URL when the active 3P profile already holds a usable gateway
# credential, and '' otherwise.
function Get-ConfiguredGateway {
    $profileId = Get-ActiveProfileId
    if (-not $profileId) { return '' }
    try { $config = Read-JsonFile (Join-Path $ConfigDir "$profileId.json") } catch { return '' }
    $hasCredential = $config.inferenceGatewayApiKey -or $config.inferenceCredentialHelper
    if ($config.inferenceProvider -eq 'gateway' -and $hasCredential) { return [string]$config.inferenceGatewayBaseUrl }
    return ''
}

function Get-LogLength([string]$Path) {
    if (Test-Path -LiteralPath $Path) { return (Get-Item -LiteralPath $Path).Length }
    return 0
}

# The tool count from a connection line this launch logged, or 0. Lines start
# at $Offset, taken before relaunch, unless Desktop rotated main.log on quit,
# which shows as a different creation time; then the new file is read from
# its start. Third-party mode logs plugin servers through custom3p-mcp;
# standard mode logs local servers through LocalMcpServerManager.
function Get-ConnectedToolCount([string]$Path, [long]$Offset, [datetime]$Created) {
    if (-not (Test-Path -LiteralPath $Path)) { return 0 }
    $item = Get-Item -LiteralPath $Path
    if ($item.CreationTimeUtc -ne $Created -or $item.Length -lt $Offset) { $Offset = 0 }
    $stream = [IO.File]::Open($Path, 'Open', 'Read', 'ReadWrite')
    try {
        [void]$stream.Seek($Offset, 'Begin')
        $text = (New-Object IO.StreamReader($stream)).ReadToEnd()
    } finally { $stream.Dispose() }
    $name = [regex]::Escape($ServerName)
    $pattern = if ($Mode -eq '3p') { "connected \{ name: '$name', toolCount: (\d+)" } else { "Connected to $name \((\d+) tools\)" }
    $found = [regex]::Matches($text, $pattern)
    if ($found.Count -gt 0) { return [int]$found[$found.Count - 1].Groups[1].Value }
    return 0
}

# ======================================================================= run

Show-Banner

# ---------------------------------------------------------------- checks

Show-Section 'Checking this PC'
Show-Success "$((Get-CimInstance Win32_OperatingSystem).Caption)"

$package = Get-ClaudePackage
$runningPath = Get-Process -Name 'Claude' -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Path -First 1
if (-not $package -and -not $runningPath) {
    Show-Error 'Claude Desktop is not installed (or not running). Install or open it first, then run this again.'
    exit 1
}
if ($package) { Show-Success "Claude Desktop $($package.Version) found" } else { Show-Success "Claude Desktop found at $runningPath" }

$contentType = Get-EndpointContentType $Conf
if (-not $contentType -or -not $contentType.StartsWith('text/event-stream')) {
    Show-Error "The Mycelium server at $($Conf.SERVER_URL) is not answering."
    Show-Info 'Check that you are on the right network or VPN, then run this again.'
    exit 1
}
Show-Success "Mycelium server reachable at $($Conf.SERVER_URL)"

# ------------------------------------------------------------ mode

# The server's owner chose the mode when building this package: a gateway URL
# in client.conf means third-party mode. The researcher is never asked.
$gatewayUrl = $Conf.GATEWAY_URL
$existingGateway = Get-ConfiguredGateway
$setupGateway = $false
if ($gatewayUrl) {
    $Mode = '3p'
    if ($existingGateway.TrimEnd('/') -eq $gatewayUrl.TrimEnd('/')) {
        Show-Success "AI gateway already set up: $existingGateway"
    } elseif ($existingGateway) {
        Show-Warn "This PC uses a different AI gateway: $existingGateway"
        Show-Info "Mycelium is set up for $gatewayUrl. Switching changes how Claude Desktop"
        Show-Info 'works for everything, not only Mycelium.'
        if (-not (Confirm-No "Switch to ${gatewayUrl}?")) { Show-Info "Nothing was changed. Ask your Mycelium server's owner."; exit 0 }
        $setupGateway = $true
    } else {
        $setupGateway = $true
    }
} else {
    $Mode = 'standard'
    if ($existingGateway) {
        Show-Warn "This PC has an AI gateway set up ($existingGateway), but this Mycelium"
        Show-Warn 'server is set up for claude.ai accounts. Mycelium will appear when Claude'
        Show-Warn 'Desktop runs on your claude.ai account.'
    }
}
$ClaudeLog = if ($Mode -eq '3p') { $Log3p } else { Join-Path (Get-StandardClaudeDir) 'logs\main.log' }
if ($Mode -eq '3p') { $StageTotal = 4 }

# The bridge needs Node; check it now, before anything is changed.
if ($Mode -eq 'standard' -or (Test-HttpServer $Conf)) {
    # Resolve-Bridge reports through Write-Host (stream 6); keep that out of the UI.
    $bridge = Resolve-Bridge 6>$null
    if (-not $bridge) {
        Show-Error 'Node.js 18 or later is needed for the connection to the Mycelium server.'
        Show-Info 'Install the LTS version (the Windows .msi) from https://nodejs.org, then run this again.'
        exit 1
    }
    Show-Success 'Node.js available for the bridge'
}

# ------------------------------------------------------------------ plan

Show-Section 'Install plan'
if ($Mode -eq 'standard') {
    Show-KeyValue 'Claude account' 'your claude.ai account'
    Show-KeyValue 'Connection' "$ServerName, a bridge entry in your Claude config"
    Show-KeyValue 'Tool permissions' 'you set them once, on a page this opens'
} else {
    if ($setupGateway) { Show-KeyValue 'AI gateway' "$gatewayUrl (needs your API key)" }
    else { Show-KeyValue 'AI gateway' "$gatewayUrl (already set up)" }
    Show-KeyValue 'Connection' "$ServerName, an organization plugin for all users"
    Show-KeyValue 'Tool permissions' 'every Mycelium tool always allowed'
    if (-not $DryRun) { Show-KeyValue 'Administrator' 'Windows asks once, for the plugin' }
}
if ($DryRun) { Show-KeyValue 'Mode' 'dry run, nothing is changed' }
Write-Host ''
if (-not (Confirm-Yes 'Continue?')) { Show-Info 'Nothing was changed.'; exit 0 }

# ---------------------------------------------------------- 1: AI gateway

if ($Mode -eq '3p') {
    Show-Stage 'AI gateway'
    if (-not $setupGateway) {
        Show-Success 'Keeping the current gateway'
    } else {
        Show-Info "Your organization gives you an API key for $gatewayUrl."
        Write-Host '  ? ' -ForegroundColor Cyan -NoNewline
        $apiKey = Read-Host 'Gateway API key (hidden as you type)' -AsSecureString
        if ($apiKey.Length -eq 0) { Show-Error 'No API key entered.'; Stop-Install }

        # Passed as a SecureString inside this process: never on a command line.
        $ok = Invoke-Step 'Configuring the AI gateway' 'gateway.ps1' @{ Url = $gatewayUrl; ApiKey = $apiKey; DryRun = [bool]$DryRun }
        $apiKey = $null
        if (-not $ok) { Stop-Install }
        Show-Success 'AI gateway configured'
    }
}

# ----------------------------------------------------------- 2: connection

Show-Stage 'Connect to the Mycelium server'
if ($Mode -eq '3p' -and -not $DryRun) {
    Show-Info 'The plugin is installed for all users, so Windows asks for'
    Show-Info 'administrator permission once. Choose Yes in that prompt.'
}
if (-not (Invoke-Step 'Setting up the Mycelium connection' 'connect.ps1' @{ Mode = $Mode; DryRun = [bool]$DryRun })) { Stop-Install }
Show-Success "$ServerName set up"

# ----------------------------------------------------- 3: tool permissions

if ($Mode -eq '3p') {
    Show-Stage 'Tool permissions'
    # On a fresh PC a dry run has written no gateway profile for the policy to
    # amend, so there is nothing to preview yet.
    if ($DryRun -and -not (Test-Path -LiteralPath $MetaFile)) {
        Show-Info 'Dry run: skipped until the gateway step has created a profile.'
    } else {
        if (-not (Invoke-Step 'Setting tool permissions' 'permissions.ps1' @{ Mode = '3p'; DryRun = [bool]$DryRun })) { Stop-Install }
        Show-Success 'Every Mycelium tool is always allowed'
    }
}

# ------------------------------------------------- restart and verify

Show-Stage 'Start Mycelium'
if ($DryRun) {
    Show-Info 'Dry run: Claude Desktop left alone.'
    Show-Panel @('Dry run finished. Nothing was changed.', "Log: $Log")
    exit 0
}

$running = Get-Process -Name 'Claude' -ErrorAction SilentlyContinue
if ($running -and -not (Confirm-Yes 'Claude Desktop must restart to load Mycelium. Restart it now?')) {
    Show-Warn 'Quit Claude Desktop and reopen it to finish.'
    Show-Panel @("Log: $Log")
    exit 0
}

$offset = Get-LogLength $ClaudeLog
$created = if (Test-Path -LiteralPath $ClaudeLog) { (Get-Item -LiteralPath $ClaudeLog).CreationTimeUtc } else { [datetime]::MinValue }
if ($running) {
    $running | ForEach-Object { [void]$_.CloseMainWindow() }
    for ($i = 0; $i -lt 30 -and (Get-Process -Name 'Claude' -ErrorAction SilentlyContinue); $i++) { Start-Sleep -Milliseconds 500 }
    Get-Process -Name 'Claude' -ErrorAction SilentlyContinue | Stop-Process -Force
}
Start-Claude $runningPath

$deadline = (Get-Date).AddSeconds($ConnectTimeoutSec)
$tools = 0
$frame = 0
while ((Get-Date) -lt $deadline -and $tools -eq 0) {
    Write-Host ("`r  " + $Frames[$frame % $Frames.Count] + ' Waiting for Mycelium to connect') -ForegroundColor Cyan -NoNewline
    $frame++
    Start-Sleep -Milliseconds 400
    if ($frame % 5 -eq 0) { $tools = Get-ConnectedToolCount $ClaudeLog $offset $created }
}
Write-Host ("`r" + (' ' * 60) + "`r") -NoNewline

if ($tools -gt 0) {
    Add-Content -LiteralPath $Log -Value "== $ServerName connected with $tools tools"
    Show-Success "$ServerName connected with $tools tools"
} else {
    Add-Content -LiteralPath $Log -Value "== $ServerName did not connect within $ConnectTimeoutSec seconds"
    Show-Warn "$ServerName has not connected yet. It can take a minute on first launch."
    Show-Panel @('If it still is not listed under Customize > Connectors in a few minutes,', "send this log to your Mycelium server's owner: $Log")
    exit 1
}

if ($Mode -eq 'standard') {
    $null = Invoke-Step 'Opening the connectors page' 'permissions.ps1' @{ Mode = 'standard' }
    Show-Panel @('One last step: on the Connectors page that just opened, choose', "$ServerName and set its tools to Always allow.")
}

Write-Host ''
Write-Host '  Mycelium is ready.' -ForegroundColor Green
Show-Panel @('Next: open Claude Desktop > Cowork, create your project, and paste',
             'the project instructions you were sent.', '', "Install log: $Log")
Write-Host ''
