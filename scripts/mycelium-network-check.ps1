<#
.SYNOPSIS
  Checks whether this Windows computer can host a Mycelium server that other
  computers reach, either directly on port 8766 or through an ngrok tunnel.

.DESCRIPTION
  Run it in two places.

  1. On the computer that would run the server (as Administrator if possible,
     so the firewall log can be read):
       powershell -ExecutionPolicy Bypass -File .\mycelium-network-check.ps1
     It prints system, network, firewall and ngrok details, then waits for a
     connection on port 8766.

  2. While it waits, on a second computer on the same network or VPN:
       Windows:  powershell -ExecutionPolicy Bypass -File .\mycelium-network-check.ps1 -Mode client -Address <address>
       Mac:      curl -m 5 http://<address>:8766/
     Use an address that step 1 printed. Client mode also checks whether that
     computer can open ngrok links.

  3. A connection that gets through ends the wait on its own. If the second
     computer timed out or could not connect, press Enter on the server
     computer: it then checks its firewall log and reports why.

  Options for the server computer:
    -NoListener        skip the incoming-connection test (no second computer needed)
    -NoNgrok           skip the ngrok checks
    -ListenMinutes N   how long to wait for the second computer (default 10)
    -Port N            port to test (default 8766)
    -AddTemporaryRule  (Administrator) add an inbound firewall rule for the port
                       during the test and remove it at the end. This tells
                       "no rule yet" apart from "blocked by policy or the network".

  The script installs nothing and changes nothing unless -AddTemporaryRule is
  given. A report is saved to the Desktop. It contains this computer's name,
  network addresses and firewall settings, and no passwords or keys.
#>
param(
    [ValidateSet('server', 'client')] [string]$Mode = 'server',
    [string]$Address,
    [int]$Port = 8766,
    [int]$ListenMinutes = 10,
    [switch]$NoListener,
    [switch]$NoNgrok,
    [switch]$AddTemporaryRule
)

$ErrorActionPreference = 'Continue'
$env:WSL_UTF8 = '1'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$RuleName = "Mycelium network check $Port (temporary)"
$WslFirewallId = '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}'

$desktop = [Environment]::GetFolderPath('Desktop')
if (-not $desktop -or -not (Test-Path $desktop)) { $desktop = $env:TEMP }
$ReportPath = Join-Path $desktop ("mycelium-network-check-{0}-{1}-{2}.txt" -f $Mode, $env:COMPUTERNAME, (Get-Date -Format 'yyyyMMdd-HHmm'))

# ---------------------------------------------------------------------------
# Output helpers: everything shown on screen also goes to the report file.

function Write-Report([string]$Text = '', [string]$Color) {
    if ($Color) { Write-Host $Text -ForegroundColor $Color } else { Write-Host $Text }
    # Antivirus or indexing can hold the file for a moment, so retry briefly.
    for ($attempt = 1; $attempt -le 5; $attempt++) {
        try {
            [IO.File]::AppendAllText($ReportPath, $Text + [Environment]::NewLine)
            return
        } catch {
            Start-Sleep -Milliseconds 200
        }
    }
}

function Write-Section([string]$Title) {
    Write-Report ''
    Write-Report "== $Title ==" 'Cyan'
}

function Write-Table($Rows) {
    foreach ($line in (($Rows | Out-String -Width 200) -split "`r?`n")) {
        if ($line.Trim()) { Write-Report "  $line" }
    }
}

function Get-ShortText([string]$Text, [int]$Length = 160) {
    $flat = ($Text -replace '\s+', ' ').Trim()
    if ($flat.Length -gt $Length) { return $flat.Substring(0, $Length) + '...' }
    return $flat
}

function Test-IsAdmin {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    return ([Security.Principal.WindowsPrincipal]$identity).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

# ---------------------------------------------------------------------------
# System, network and firewall (read-only)

function Show-System {
    Write-Section 'System'
    $os = Get-CimInstance Win32_OperatingSystem
    $cs = Get-CimInstance Win32_ComputerSystem
    Write-Report "Computer:        $env:COMPUTERNAME"
    Write-Report "Windows:         $($os.Caption), build $($os.BuildNumber)"
    $entraJoined = [bool]((dsregcmd /status 2>$null) -match 'AzureAdJoined\s*:\s*YES')
    Write-Report "Domain-joined:   $($cs.PartOfDomain)"
    Write-Report "Entra ID-joined: $entraJoined  (either one True usually means IT manages this computer)"
    Write-Report "Administrator:   $(Test-IsAdmin)"
    if ([int]$os.BuildNumber -ge 22621) {
        Write-Report 'WSL mirrored networking: supported by this build'
    } else {
        Write-Report 'WSL mirrored networking: not supported (needs Windows 11 22H2, build 22621+)'
    }

    # Never run wsl.exe unless WSL is installed: on a computer without it, the
    # built-in wsl.exe offers to install WSL and, after a 60-second prompt,
    # installs it on its own. Modern WSL lives in Program Files\WSL; installed
    # distributions are listed in the user's Lxss registry key.
    Write-Report 'WSL:'
    $wslExe = Join-Path $env:ProgramFiles 'WSL\wsl.exe'
    if (Test-Path -LiteralPath $wslExe) {
        $wslText = ((& $wslExe --version 2>&1) -join "`n") -replace "`0", ''
        foreach ($line in ($wslText -split "`n")) { if ($line.Trim()) { Write-Report "  $($line.Trim())" } }
    } else {
        Write-Report '  not installed'
    }
    $distributions = @(Get-ChildItem 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss' -ErrorAction SilentlyContinue |
        ForEach-Object { (Get-ItemProperty -LiteralPath $_.PSPath).DistributionName } | Where-Object { $_ })
    if ($distributions.Count -gt 0) {
        Write-Report "  distributions: $($distributions -join ', ')"
    } else {
        Write-Report '  distributions: none'
    }

    $node = Get-Command node -ErrorAction SilentlyContinue
    if ($node) {
        Write-Report "Node.js:         $(node --version)  (the bridge needs 18 or later)"
    } else {
        Write-Report 'Node.js:         not installed (needed only on researchers'' computers, for the bridge)'
    }
}

function Get-UsableAddresses {
    # Leaves out loopback, link-local and WSL/Hyper-V virtual adapters, which
    # other computers can never reach.
    return @(Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' -and $_.InterfaceAlias -notlike 'vEthernet*' })
}

function Show-Network($Addresses) {
    Write-Section 'Network addresses'
    $vpnPattern = 'VPN|AnyConnect|Cisco|GlobalProtect|PANGP|Pulse|Ivanti|Fortinet|WireGuard|TAP|Zscaler'
    $categories = @{}
    Get-NetConnectionProfile -ErrorAction SilentlyContinue | ForEach-Object { $categories[$_.InterfaceIndex] = $_.NetworkCategory }
    foreach ($a in $Addresses) {
        $adapter = Get-NetAdapter -InterfaceIndex $a.InterfaceIndex -ErrorAction SilentlyContinue
        $description = if ($adapter) { $adapter.InterfaceDescription } else { '' }
        $vpn = if ("$($a.InterfaceAlias) $description" -match $vpnPattern) { '  [looks like a VPN]' } else { '' }
        Write-Report ("{0,-16} {1} ({2}), network type: {3}{4}" -f $a.IPAddress, $a.InterfaceAlias, $description, $categories[$a.InterfaceIndex], $vpn)
    }
    Write-Report ''
    Write-Report 'The second computer should try the address on the network you plan to use (the VPN one, for a VPN setup).'
}

function Show-Proxy {
    Write-Section 'Proxy settings'
    $winhttp = (((netsh winhttp show proxy) -join ' ') -replace '\s+', ' ').Trim()
    Write-Report "WinHTTP:         $winhttp"
    $inet = Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings' -ErrorAction SilentlyContinue
    Write-Report "User proxy:      enabled=$($inet.ProxyEnable) server=$($inet.ProxyServer) auto-config=$($inet.AutoConfigURL)"
    Write-Report "HTTPS_PROXY:     $env:HTTPS_PROXY"
    Write-Report 'The ngrok agent does not use the Windows proxy on its own; behind a proxy it needs proxy_url in its config.'
}

function Get-ActiveProfileNames {
    $names = foreach ($connection in Get-NetConnectionProfile -ErrorAction SilentlyContinue) {
        switch ([string]$connection.NetworkCategory) {
            'DomainAuthenticated' { 'Domain' }
            'Private' { 'Private' }
            default { 'Public' }
        }
    }
    return @($names | Select-Object -Unique)
}

function Show-Firewall($ActiveProfiles) {
    Write-Section 'Windows firewall (effective settings, including IT policy)'
    $fw = Get-NetFirewallProfile -PolicyStore ActiveStore -ErrorAction SilentlyContinue
    if (-not $fw) {
        Write-Report 'Could not read the firewall settings.'
        return $null
    }
    Write-Report "Profiles used by the current networks: $($ActiveProfiles -join ', ')"
    Write-Table ($fw | Format-Table Name, Enabled, DefaultInboundAction, AllowLocalFirewallRules, LogBlocked -AutoSize)

    if (Get-Command Get-NetFirewallHyperVProfile -ErrorAction SilentlyContinue) {
        Write-Report 'WSL (Hyper-V) firewall, effective settings:'
        $hv = Get-NetFirewallHyperVProfile -PolicyStore ActiveStore -Name $WslFirewallId -ErrorAction SilentlyContinue
        if ($hv) {
            Write-Table ($hv | Format-Table Profile, Enabled, DefaultInboundAction, AllowLocalFirewallRules -AutoSize)
        } else {
            Write-Report '  not set up (WSL may not be installed yet)'
        }
    }
    Write-Report 'AllowLocalFirewallRules False means rules added on this computer are ignored; only IT''s rules count.'
    return $fw
}

function Test-PolicyIgnoresLocalRules($Fw, $ActiveProfiles) {
    $ignoring = $Fw | Where-Object { $ActiveProfiles -contains $_.Name -and [string]$_.AllowLocalFirewallRules -eq 'False' }
    return [bool]$ignoring
}

# ---------------------------------------------------------------------------
# ngrok: the server makes an outgoing connection to ngrok, so no incoming port
# is needed; researchers' computers must then be able to open ngrok links.

function Test-Tcp([string]$HostName, [int]$TcpPort) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $attempt = $client.BeginConnect($HostName, $TcpPort, $null, $null)
        if (-not $attempt.AsyncWaitHandle.WaitOne(5000)) { return 'timed out' }
        $client.EndConnect($attempt)
        return 'ok'
    } catch {
        return 'failed'
    } finally {
        $client.Close()
    }
}

function Get-TlsIssuer([string]$HostName) {
    # Accepts any certificate so that an inspecting proxy's substitute
    # certificate is reported instead of failing the handshake.
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $attempt = $client.BeginConnect($HostName, 443, $null, $null)
        if (-not $attempt.AsyncWaitHandle.WaitOne(5000)) { return $null }
        $client.EndConnect($attempt)
        $acceptAll = [System.Net.Security.RemoteCertificateValidationCallback] { param($s, $c, $ch, $e) $true }
        $ssl = New-Object System.Net.Security.SslStream($client.GetStream(), $false, $acceptAll)
        $ssl.AuthenticateAsClient($HostName)
        $issuer = $ssl.RemoteCertificate.Issuer
        $ssl.Close()
        return $issuer
    } catch {
        return $null
    } finally {
        $client.Close()
    }
}

function Get-Http([string]$Url) {
    try {
        $response = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 15 -MaximumRedirection 0
        return [pscustomobject]@{ Status = [int]$response.StatusCode; Headers = ($response.Headers.Keys -join ','); Body = [string]$response.Content; Error = '' }
    } catch {
        $webResponse = $_.Exception.Response
        if ($webResponse) {
            $reader = New-Object System.IO.StreamReader($webResponse.GetResponseStream())
            return [pscustomobject]@{ Status = [int]$webResponse.StatusCode; Headers = ($webResponse.Headers.AllKeys -join ','); Body = $reader.ReadToEnd(); Error = '' }
        }
        return [pscustomobject]@{ Status = 0; Headers = ''; Body = ''; Error = $_.Exception.Message }
    }
}

function Test-NgrokAgent {
    Write-Section 'ngrok agent (needed on the server computer)'
    $agentReachable = $true
    foreach ($hostName in @('connect.ngrok-agent.com', 'connect.us.ngrok-agent.com', 'bin.equinox.io', 'ngrok.com')) {
        $dns = 'ok'
        try { Resolve-DnsName $hostName -ErrorAction Stop | Out-Null } catch { $dns = 'failed' }
        $tcp = Test-Tcp $hostName 443
        Write-Report ("{0,-28} DNS {1,-7} TCP 443 {2}" -f $hostName, $dns, $tcp)
        if ($hostName -like 'connect*' -and $tcp -ne 'ok') { $agentReachable = $false }
    }
    Write-Report '(bin.equinox.io is where pyngrok downloads the ngrok program the first time.)'

    # The agent endpoint presents a certificate from ngrok's own CA, which the
    # agent pins; any other issuer means a proxy replaced it.
    $issuer = Get-TlsIssuer 'connect.ngrok-agent.com'
    $inspected = $false
    if ($issuer) {
        Write-Report "TLS certificate for connect.ngrok-agent.com issued by: $issuer"
        if ($issuer -match 'ngrok') {
            Write-Report 'Issued by ngrok itself, as expected: the connection is not being inspected.'
        } else {
            $inspected = $true
            Write-Report 'Not issued by ngrok: the network inspects TLS, and the ngrok agent will usually refuse this.' 'Yellow'
        }
    } else {
        Write-Report 'Could not complete a TLS handshake with connect.ngrok-agent.com.'
        $agentReachable = $false
    }

    $ngrokExe = Get-Command ngrok -ErrorAction SilentlyContinue
    if ($ngrokExe) {
        Write-Report "ngrok is installed ($($ngrokExe.Source)); 'ngrok diagnose' says:"
        foreach ($line in (& $ngrokExe.Source diagnose 2>&1)) { Write-Report "  $line" }
    }

    if (-not $agentReachable) { return 'unreachable' }
    if ($inspected) { return 'inspected' }
    return 'ok'
}

function Test-NgrokLinks {
    Write-Section 'Opening ngrok links (needed on researchers'' computers)'
    Write-Report 'Tries a made-up ngrok address. ngrok answers "endpoint offline" if the link gets'
    Write-Report 'through; no answer or a block page means this network filters ngrok links.'
    $probeName = "mycelium-check-$([guid]::NewGuid().ToString('N').Substring(0, 10))"
    $linkWorks = $false
    foreach ($domain in @('ngrok-free.app', 'ngrok-free.dev', 'ngrok.app', 'ngrok.io')) {
        $result = Get-Http "https://$probeName.$domain/"
        if ($result.Status -eq 0) {
            Write-Report ("{0,-16} no answer: {1}" -f $domain, (Get-ShortText $result.Error))
        } elseif (($result.Body -match 'ngrok') -or ($result.Headers -match 'ngrok')) {
            $linkWorks = $true
            Write-Report ("{0,-16} HTTP {1}, answered by ngrok (gets through)" -f $domain, $result.Status)
        } else {
            Write-Report ("{0,-16} HTTP {1}, not from ngrok (likely a block page): {2}" -f $domain, $result.Status, (Get-ShortText $result.Body))
        }
    }
    return $linkWorks
}

# ---------------------------------------------------------------------------
# Incoming connection test

function Test-PortInUse {
    $listening = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($listening) {
        Write-Report "Port $Port is already in use on this computer. Stop that program or pass -Port <another port>." 'Yellow'
        return $true
    }
    return $false
}

function Add-TemporaryRule {
    if (-not (Test-IsAdmin)) {
        Write-Report '-AddTemporaryRule needs an Administrator PowerShell. Continuing without it.' 'Yellow'
        return $false
    }
    New-NetFirewallRule -DisplayName $RuleName -Direction Inbound -Protocol TCP -LocalPort $Port -Action Allow -Profile Any | Out-Null
    Write-Report "Added temporary firewall rule '$RuleName'; it is removed when the test ends."
    return $true
}

function Remove-TemporaryRule {
    Remove-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue
    Write-Report "Removed temporary firewall rule '$RuleName'."
}

function Send-Reply($Client) {
    # A client such as Test-NetConnection hangs up right after connecting, so
    # a failed reply is expected and must not stop the test.
    $body = "Mycelium network check: reached $env:COMPUTERNAME on port $Port`n"
    $bodyBytes = [Text.Encoding]::UTF8.GetBytes($body)
    $header = "HTTP/1.1 200 OK`r`nContent-Type: text/plain`r`nContent-Length: $($bodyBytes.Length)`r`nConnection: close`r`n`r`n"
    $headerBytes = [Text.Encoding]::ASCII.GetBytes($header)
    try {
        $stream = $Client.GetStream()
        $stream.ReadTimeout = 2000
        try { $null = $stream.Read((New-Object byte[] 4096), 0, 4096) } catch { }
        $stream.Write($headerBytes, 0, $headerBytes.Length)
        $stream.Write($bodyBytes, 0, $bodyBytes.Length)
    } catch {
    } finally {
        $Client.Close()
    }
}

function Test-EnterPressed {
    # Reading keys fails in hosts without a console (such as the ISE); the
    # test then simply runs until a connection arrives or time runs out.
    try {
        while ([Console]::KeyAvailable) {
            if ([Console]::ReadKey($true).Key -eq 'Enter') { return $true }
        }
    } catch { }
    return $false
}

function Wait-ForConnection($Addresses) {
    Write-Section "Listening on port $Port for up to $ListenMinutes minutes"
    Write-Report 'Now, on the second computer, run the line for the address you want to test.'
    Write-Report ''
    Write-Report '  If the second computer is a Mac (in Terminal):'
    foreach ($a in $Addresses) {
        Write-Report "    curl -m 5 http://$($a.IPAddress):$Port/"
    }
    Write-Report ''
    Write-Report '  If the second computer is Windows (in PowerShell, in the folder with this script):'
    foreach ($a in $Addresses) {
        Write-Report "    powershell -ExecutionPolicy Bypass -File .\mycelium-network-check.ps1 -Mode client -Address $($a.IPAddress)"
    }
    Write-Report ''
    Write-Report 'If Windows asks whether to allow PowerShell through the firewall, click Cancel.'
    Write-Report ''
    Write-Report 'A connection that gets through is detected here automatically.'
    Write-Report 'If the second computer timed out or could not connect, press ENTER here to check' 'Yellow'
    Write-Report 'the firewall log and see why. (Ctrl+C quits without a result.)' 'Yellow'

    # A connection from any of this computer's own addresses proves nothing
    # about other computers, so it does not count.
    $ownAddresses = @('127.0.0.1', '::1') + @(Get-NetIPAddress -ErrorAction SilentlyContinue | ForEach-Object { $_.IPAddress })
    $listener = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Any, $Port)
    $listener.Start()
    $deadline = (Get-Date).AddMinutes($ListenMinutes)
    $remoteSeen = $null
    try {
        while ((Get-Date) -lt $deadline -and -not $remoteSeen) {
            if (Test-EnterPressed) {
                Write-Report 'Enter pressed: stopped listening.'
                break
            }
            if (-not $listener.Pending()) { Start-Sleep -Milliseconds 250; continue }
            $client = $listener.AcceptTcpClient()
            $from = $client.Client.RemoteEndPoint.Address.ToString()
            Send-Reply $client
            if ($ownAddresses -contains $from) {
                Write-Report "Connection from this computer ($from); that does not count. Waiting for another computer."
            } else {
                Write-Report "Connection received from $from at $(Get-Date -Format 'HH:mm:ss')" 'Green'
                $remoteSeen = $from
            }
        }
    } finally {
        $listener.Stop()
    }
    return $remoteSeen
}

function Get-DroppedConnections($Fw, [datetime]$Since) {
    # Firewall log columns: date time action protocol src-ip dst-ip src-port
    # dst-port ... path pid. Only incoming drops to the port since the test
    # started count, so older entries cannot be mistaken for this test.
    $logs = $Fw | Where-Object { [string]$_.LogBlocked -eq 'True' } |
        ForEach-Object { [Environment]::ExpandEnvironmentVariables([string]$_.LogFileName) } | Select-Object -Unique
    if (-not $logs) { return $null }
    $drops = @()
    foreach ($log in $logs) {
        try {
            $hits = Select-String -Path $log -Pattern " $Port " -SimpleMatch -ErrorAction Stop
        } catch {
            return $null
        }
        foreach ($match in $hits) {
            $fields = $match.Line -split ' '
            if ($fields.Count -lt 8 -or $fields[2] -ne 'DROP' -or $fields[7] -ne "$Port" -or $match.Line -notmatch 'RECEIVE') { continue }
            $when = [datetime]::MinValue
            if ([datetime]::TryParse("$($fields[0]) $($fields[1])", [ref]$when) -and $when -ge $Since) { $drops += $match.Line }
        }
    }
    return ,$drops
}

function Show-FirewallLog($Fw, [datetime]$Since) {
    Write-Section "Firewall log: blocked incoming connections to port $Port during the test"
    # Windows writes the firewall log with a short delay.
    Write-Report 'Waiting 10 seconds for the firewall log to catch up...'
    Start-Sleep -Seconds 10
    $drops = Get-DroppedConnections $Fw $Since
    if ($null -eq $drops) {
        Write-Report 'The log could not be read (it needs an Administrator PowerShell) or blocked connections are not logged.'
        return 'unknown'
    }
    if ($drops.Count -eq 0) {
        Write-Report 'None. Blocked incoming connections are logged on this computer, and none arrived for this port.'
        return 'none'
    }
    foreach ($line in $drops) { Write-Report $line }
    return 'dropped'
}

# ---------------------------------------------------------------------------
# Verdicts

function Show-IncomingVerdict($RemoteSeen, $LogResult, $RuleAdded, $PolicyIgnoresLocal) {
    Write-Report ''
    if ($RemoteSeen) {
        Write-Report "INCOMING: PASS. $RemoteSeen reached this computer on port $Port." 'Green'
        if ($RuleAdded) {
            Write-Report '  It worked with the temporary rule, so the server needs the same rule permanently.'
        } else {
            Write-Report '  The current firewall settings already allow it.'
        }
        Write-Report '  If the server will run inside WSL, the WSL (Hyper-V) firewall above also has to allow it.'
        return
    }

    Write-Report "INCOMING: FAIL. No other computer reached this one on port $Port." 'Red'
    switch ($LogResult) {
        'dropped' {
            Write-Report '  This computer''s firewall blocked the connection (see the log lines above).'
            if ($PolicyIgnoresLocal) {
                Write-Report "  IT policy ignores local rules here, so ask IT for an inbound exception for TCP port $Port."
            } elseif (-not $RuleAdded) {
                Write-Report '  Run again from an Administrator PowerShell with -AddTemporaryRule to check whether a rule fixes it.'
            } else {
                Write-Report '  It was blocked even with the temporary rule; ask IT what else blocks inbound connections.'
            }
        }
        'none' {
            Write-Report '  The request never arrived: the network or VPN dropped it before it reached this computer.'
            Write-Report '  Changing this computer''s firewall will not help. Try another network, or ask IT whether'
            Write-Report '  computers on this network or VPN may connect to each other.'
        }
        default {
            Write-Report '  The log could not show which part blocked it.'
            Write-Report '  Run again from an Administrator PowerShell for a clearer answer.'
        }
    }
    Write-Report '  Also check that the second computer used an address listed above and was on the same network or VPN.'
}

function Show-NgrokVerdict($AgentResult, $LinksWork) {
    Write-Report ''
    switch ($AgentResult) {
        'ok' { Write-Report 'NGROK AGENT: PASS. This computer reaches ngrok''s servers with no TLS inspection; a tunnel should work.' 'Green' }
        'inspected' { Write-Report 'NGROK AGENT: WARN. ngrok''s servers are reachable but TLS is inspected; a tunnel will probably fail.' 'Yellow' }
        default { Write-Report 'NGROK AGENT: FAIL. This computer cannot reach ngrok''s agent servers; a tunnel from here will not work.' 'Red' }
    }
    if ($LinksWork) {
        Write-Report 'NGROK LINKS: PASS. People on this network can open ngrok URLs.' 'Green'
    } else {
        Write-Report 'NGROK LINKS: FAIL. ngrok URLs appear blocked from this network.' 'Red'
    }
    Write-Report '  This checks the network only. A real tunnel also needs an ngrok account, and IT may'
    Write-Report '  forbid ngrok even where it works, so check the rules before relying on it.'
}

# ---------------------------------------------------------------------------
# Modes

function Invoke-Client {
    if (-not $Address) {
        Write-Report 'Pass the server''s address: -Mode client -Address <address>' 'Yellow'
        return
    }
    Write-Section "Connecting to $Address on port $Port"
    $result = Test-NetConnection -ComputerName $Address -Port $Port -WarningAction SilentlyContinue
    Write-Report "From address:    $($result.SourceAddress.IPAddress)"
    if ($result.TcpTestSucceeded) {
        Write-Report 'PASS: connected.' 'Green'
        try {
            $reply = Invoke-WebRequest -Uri "http://${Address}:$Port/" -UseBasicParsing -TimeoutSec 5
            Write-Report "Reply: $($reply.Content.Trim())"
        } catch { }
    } else {
        Write-Report 'FAIL: could not connect. Now press ENTER on the server computer; it checks its firewall log and says why.' 'Red'
    }

    if (-not $NoNgrok) {
        $linksWork = Test-NgrokLinks
        Write-Report ''
        if ($linksWork) {
            Write-Report 'NGROK LINKS: PASS. This computer can open ngrok URLs.' 'Green'
        } else {
            Write-Report 'NGROK LINKS: FAIL. ngrok URLs appear blocked from this computer''s network.' 'Red'
        }
    }
}

function Invoke-Server {
    Show-System
    $addresses = Get-UsableAddresses
    Show-Network $addresses
    Show-Proxy
    $activeProfiles = Get-ActiveProfileNames
    $fw = Show-Firewall $activeProfiles
    $policyIgnoresLocal = Test-PolicyIgnoresLocalRules $fw $activeProfiles

    $agentResult = $null
    $linksWork = $false
    if (-not $NoNgrok) {
        $agentResult = Test-NgrokAgent
        $linksWork = Test-NgrokLinks
    }

    $incomingTested = $false
    if (-not $NoListener -and -not (Test-PortInUse)) {
        $incomingTested = $true
        $ruleAdded = $false
        $startTime = Get-Date
        try {
            if ($AddTemporaryRule) { $ruleAdded = Add-TemporaryRule }
            $remoteSeen = Wait-ForConnection $addresses
        } finally {
            if ($ruleAdded) { Remove-TemporaryRule }
        }
        $logResult = if ($remoteSeen) { 'n/a' } else { Show-FirewallLog $fw $startTime }
    }

    Write-Section 'Result'
    if ($policyIgnoresLocal) {
        Write-Report 'FIREWALL: IT policy ignores firewall rules added on this computer; opening a port needs IT.' 'Yellow'
    } else {
        Write-Report 'FIREWALL: rules added on this computer take effect; an administrator here can open a port.'
    }
    if ($incomingTested) {
        Show-IncomingVerdict $remoteSeen $logResult $ruleAdded $policyIgnoresLocal
    } else {
        Write-Report ''
        if ($NoListener) {
            Write-Report 'INCOMING: not tested in this run, because -NoListener was used.'
        } else {
            Write-Report "INCOMING: not tested in this run, because another program is using port $Port."
        }
        Write-Report '  This says nothing about whether other computers can connect. To test it, run again'
        Write-Report '  without -NoListener while someone on a second computer runs the command it prints.'
    }
    if ($NoNgrok) {
        Write-Report ''
        Write-Report 'NGROK: not tested in this run, because -NoNgrok was used.'
    } else {
        Show-NgrokVerdict $agentResult $linksWork
    }
}

Write-Report "Mycelium network check ($Mode mode), $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
try {
    if ($Mode -eq 'client') { Invoke-Client } else { Invoke-Server }
} finally {
    Write-Report ''
    Write-Report "Report saved to $ReportPath. Please send it back."
}
