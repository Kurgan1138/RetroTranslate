<#
.SYNOPSIS
Cleanly shuts down Retrotranslate (backend hub, Electron overlay, and optionally EmuHawk).
#>
param(
    [switch]$IncludeBizHawk
)

# 1. Ask the FastAPI hub to shut down gracefully (also notifies connected overlays).
try {
    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8765/shutdown" -TimeoutSec 2 | Out-Null
    Write-Output "Sent graceful shutdown to hub (127.0.0.1:8765)."
    Start-Sleep -Milliseconds 500
} catch {
    # Hub wasn't listening; continue cleanup.
}

# 2. Clean up any remaining Retrotranslate hub / Electron overlay processes.
Get-CimInstance Win32_Process | Where-Object {
    ($_.Name -match '^python' -and $_.CommandLine -match 'run_hub\.py|backend\.app\.main') -or
    ($_.Name -match '^electron' -and $_.CommandLine -match 'Retrotranslate\\overlay|overlay')
} | ForEach-Object {
    Write-Output "Stopping $($_.Name) (PID $($_.ProcessId))"
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}

if ($IncludeBizHawk) {
    Get-Process -Name EmuHawk -ErrorAction SilentlyContinue | ForEach-Object {
        Write-Output "Stopping EmuHawk (PID $($_.Id))"
        $_.CloseMainWindow() | Out-Null
        if (-not $_.WaitForExit(3000)) {
            $_ | Stop-Process -Force -ErrorAction SilentlyContinue
        }
    }
}

Write-Output "Retrotranslate cleanup complete."
