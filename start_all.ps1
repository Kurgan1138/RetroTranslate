<#
.SYNOPSIS
Starts the Retrotranslate backend hub, Electron overlay, and BizHawk.
#>
param(
    [string]$Rom = ""
)

$Repo = Split-Path -Parent $MyInvocation.MyCommand.Path

# 0. Clean up any lingering Retrotranslate hub/overlay from a previous run
& "$Repo\stop_all.ps1" | Out-Null

# 1. Start Python FastAPI/WebSocket hub
Start-Process -FilePath "python" -ArgumentList "backend/run_hub.py" `
    -WorkingDirectory $Repo `
    -RedirectStandardOutput "$Repo\backend_out.log" `
    -RedirectStandardError "$Repo\backend_err.log" `
    -WindowStyle Hidden

Start-Sleep -Seconds 2

# 2. Start Electron transparent overlay
Start-Process -FilePath "npm.cmd" -ArgumentList "start", "--prefix", "overlay" `
    -WorkingDirectory $Repo `
    -WindowStyle Hidden

# 3. Launch BizHawk (with GUI!) connected to the bridge
$EmuArgs = @(
    "--lua=$Repo\bridge\bizhawk_bridge.lua",
    "--socket_ip=127.0.0.1",
    "--socket_port=8766"
)
if ($Rom -ne "") {
    $EmuArgs += $Rom
}

Start-Process -FilePath "$Repo\bizhawk\EmuHawk.exe" -ArgumentList $EmuArgs `
    -WorkingDirectory "$Repo\bizhawk"

Write-Output "Retrotranslate started. Click 'Quit' on the overlay (or Ctrl+Shift+Q, or .\stop_all.ps1) to exit."
