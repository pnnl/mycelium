# Purpose: the settings, paths and helpers the Windows client scripts share.
#
# Strategy: every script dot-sources this file. It reads the server details
# from client.conf at the package root (written by
# scripts/build_client_installer.py) and names the folders Claude Desktop uses
# in each mode. Third-party (3P) mode, the one with an AI gateway, keeps its
# data in %LOCALAPPDATA%\Claude-3p and reads organization plugins from
# C:\Program Files\Claude\org-plugins. Standard mode (a claude.ai account)
# reads claude_desktop_config.json from %APPDATA%\Claude, except in the
# packaged (MSIX) app, which reads it from its own LocalCache folder and
# silently ignores the documented one.
#
# Entry points: Read-ClientConf, Assert-DefaultDataFolder, Get-StandardClaudeDir,
# Resolve-Bridge, Get-BridgeEntry, Get-EndpointContentType, Read-JsonFile,
# Write-JsonFile.

$PackageRoot = Split-Path -Parent $PSScriptRoot
$ClientConf  = Join-Path $PackageRoot 'client.conf'
$DataDir3p   = Join-Path $env:LOCALAPPDATA 'Claude-3p'
$ConfigDir   = Join-Path $DataDir3p 'configLibrary'
$MetaFile    = Join-Path $ConfigDir '_meta.json'
$Log3p       = Join-Path $DataDir3p 'logs\main.log'
$OrgPlugins  = 'C:\Program Files\Claude\org-plugins'

# PowerShell 5.1 defaults to older TLS versions; every endpoint here needs 1.2.
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

# Reads KEY=VALUE lines into a hashtable without executing anything.
function Read-ClientConf {
    if (-not (Test-Path -LiteralPath $ClientConf)) {
        Write-Host "client.conf not found at $ClientConf"
        Write-Host 'This folder must come from scripts/build_client_installer.py.'
        exit 1
    }
    $conf = @{ NGROK_HEADER = '0'; GATEWAY_URL = '' }
    foreach ($line in Get-Content -LiteralPath $ClientConf) {
        if ($line -match '^([A-Z_]+)=(.*)$') { $conf[$Matches[1]] = $Matches[2] }
    }
    foreach ($key in 'SERVER_NAME', 'SERVER_URL', 'PLUGIN_NAME', 'TOOLS') {
        if (-not $conf[$key]) { Write-Host "client.conf has no $key"; exit 1 }
    }
    return $conf
}

# Claude Desktop honours CLAUDE_USER_DATA_DIR, which moves its data away from
# the folders these scripts write. That setup is out of scope: stop, rather
# than write config the app will never read.
function Assert-DefaultDataFolder {
    $custom = $env:CLAUDE_USER_DATA_DIR
    if (-not $custom) { $custom = [Environment]::GetEnvironmentVariable('CLAUDE_USER_DATA_DIR', 'User') }
    if (-not $custom) { $custom = [Environment]::GetEnvironmentVariable('CLAUDE_USER_DATA_DIR', 'Machine') }
    if ($custom) {
        Write-Host 'Claude Desktop is set to use a custom data folder:'
        Write-Host "  CLAUDE_USER_DATA_DIR=$custom"
        Write-Host 'This installer supports only the default location. Nothing was changed.'
        exit 1
    }
}

function Get-ClaudePackage { Get-AppxPackage -Name '*Claude*' -ErrorAction SilentlyContinue | Select-Object -First 1 }

# The folder standard-mode Claude Desktop reads its config and writes its logs in.
function Get-StandardClaudeDir {
    $package = Get-ClaudePackage
    if ($package) {
        $packaged = Join-Path $env:LOCALAPPDATA "Packages\$($package.PackageFamilyName)\LocalCache\Roaming\Claude"
        if (Test-Path -LiteralPath $packaged) { return $packaged }
    }
    return (Join-Path $env:APPDATA 'Claude')
}

function Read-JsonFile([string]$Path) {
    Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
}

# Writes UTF-8 without a byte-order mark: Windows PowerShell 5.1 adds one by
# default, and Claude Desktop's JSON parser rejects a file that starts with it.
function Write-JsonFile([string]$Path, $Object) {
    $json = $Object | ConvertTo-Json -Depth 20
    [IO.File]::WriteAllText($Path, $json + "`n", (New-Object Text.UTF8Encoding $false))
}

function Set-JsonProperty($Object, [string]$Name, $Value) {
    $Object | Add-Member -NotePropertyName $Name -NotePropertyValue $Value -Force
}

# The active profile id named by _meta.json, or '' when there is none.
function Get-ActiveProfileId {
    if (-not (Test-Path -LiteralPath $MetaFile)) { return '' }
    try { $meta = Read-JsonFile $MetaFile } catch { return '' }
    if ($meta.appliedId) { return [string]$meta.appliedId }
    if ($meta.entries -and $meta.entries[0].id) { return [string]$meta.entries[0].id }
    return ''
}

function Test-HttpServer($Conf) { return $Conf.SERVER_URL.StartsWith('http://') }

# Finds Node 18 or later and the mcp-remote bridge. Claude Desktop does not
# inherit a shell's PATH changes, so every path is absolute. With -Install it
# installs mcp-remote globally when missing; if that fails it falls back to
# npx, which fetches the bridge at each start. npm is called as npm.cmd,
# because npm.ps1 can be blocked by the script execution policy.
function Resolve-Bridge([switch]$Install) {
    $node = Get-Command node.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $node) {
        Write-Host 'Node.js is not installed. Install the LTS version (the Windows .msi) from https://nodejs.org,'
        Write-Host 'then run this again.'
        return $null
    }
    $version = (& $node.Source --version).TrimStart('v')
    if ([int]($version.Split('.')[0]) -lt 18) {
        Write-Host "Node.js $version is too old; the bridge needs 18 or later."
        return $null
    }
    $nodeDir = Split-Path -Parent $node.Source
    Write-Host "node:       $($node.Source) ($version)"

    $npm = Join-Path $nodeDir 'npm.cmd'
    $prefix = (& $npm prefix -g 2>$null | Select-Object -First 1)
    $global = if ($prefix) { Join-Path $prefix 'mcp-remote.cmd' } else { '' }
    if ($global -and -not (Test-Path -LiteralPath $global) -and $Install) {
        Write-Host 'installing mcp-remote (npm install -g mcp-remote)'
        & $npm install -g mcp-remote *> $null
        if ($LASTEXITCODE -ne 0) { Write-Host '  global install failed; using npx instead' }
    }
    if ($global -and (Test-Path -LiteralPath $global)) {
        Write-Host "bridge:     $global"
        return @{ Command = $global; Prefix = @(); Path = "$nodeDir;C:\Windows\System32" }
    }
    $npx = Join-Path $nodeDir 'npx.cmd'
    Write-Host "bridge:     $npx -y mcp-remote (fetched at each start)"
    return @{ Command = $npx; Prefix = @('-y', 'mcp-remote'); Path = "$nodeDir;C:\Windows\System32" }
}

# The stdio server entry that runs the bridge for this server.
function Get-BridgeEntry($Conf, $Bridge) {
    $arguments = @($Bridge.Prefix) + @($Conf.SERVER_URL, '--transport', 'sse-only')
    if (Test-HttpServer $Conf) { $arguments += '--allow-http' }
    if ($Conf.NGROK_HEADER -eq '1') { $arguments += @('--header', 'ngrok-skip-browser-warning: 1') }
    return [ordered]@{ command = $Bridge.Command; args = $arguments; env = [ordered]@{ PATH = $Bridge.Path } }
}

# The content type the server answers with on its SSE endpoint, the way Claude
# Desktop's client sees it; '' when unreachable. Reads only the headers,
# because the stream never ends.
function Get-EndpointContentType($Conf) {
    $request = [Net.HttpWebRequest]::Create($Conf.SERVER_URL)
    $request.Accept = 'text/event-stream'
    $request.UserAgent = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    $request.Timeout = 10000
    if ($Conf.NGROK_HEADER -eq '1') { $request.Headers.Add('ngrok-skip-browser-warning', '1') }
    try {
        $response = $request.GetResponse()
        $type = $response.ContentType
        $request.Abort()
        return $type
    } catch [Net.WebException] {
        if ($_.Exception.Response) { return $_.Exception.Response.ContentType }
        return ''
    }
}
