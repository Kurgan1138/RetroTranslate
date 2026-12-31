<#
.SYNOPSIS
Starts the Retrotranslate backend hub, Electron overlay, and optionally BizHawk.

.PARAMETER Rom
Optional path to a ROM/disk image to load in BizHawk (spaces are quoted automatically).

.PARAMETER EmuHawk
Optional path to EmuHawk.exe (defaults to .\bizhawk\EmuHawk.exe).

.PARAMETER Wait
Wait for EmuHawk.exe to exit, then run stop_all.ps1 to clean up hub and overlay.

.PARAMETER NoEmulator
Start only the backend hub and Electron overlay (useful when a frontend launches BizHawk).
#>
param(
    [string]$Rom = "",
    [string]$EmuHawk = "",
    [switch]$Wait,
    [switch]$NoEmulator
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

if ($NoEmulator) {
    Write-Output "Retrotranslate backend and overlay started."
    exit 0
}

# 3. Launch BizHawk (with GUI!) connected to the bridge
$EmuPath = if ($EmuHawk -ne "") { $EmuHawk } else { "$Repo\bizhawk\EmuHawk.exe" }
$EmuDir = Split-Path -Parent $EmuPath
$EmuArgs = @(
    "--lua=`"$Repo\bridge\bizhawk_bridge.lua`"",
    "--socket_ip=127.0.0.1",
    "--socket_port=8766"
)
if ($Rom -ne "") {
    $TrimmedRom = $Rom.Trim('"')
    $EmuArgs += "`"$TrimmedRom`""
}

if ($Wait) {
    $Proc = Start-Process -FilePath $EmuPath -ArgumentList $EmuArgs `
        -WorkingDirectory $EmuDir -PassThru
    Write-Output "Retrotranslate started (PID $($Proc.Id)). Waiting for BizHawk to exit..."
    $Proc.WaitForExit()
    & "$Repo\stop_all.ps1" | Out-Null
    Write-Output "BizHawk exited; Retrotranslate stopped."
} else {
    Start-Process -FilePath $EmuPath -ArgumentList $EmuArgs `
        -WorkingDirectory $EmuDir
    Write-Output "Retrotranslate started. Click 'Quit' on the overlay (or Ctrl+Shift+Q, or .\stop_all.ps1) to exit."
}
