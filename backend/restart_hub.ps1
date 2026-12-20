# Restart the Retrotranslate hub (kills whatever owns port 8765).
$Repo = Split-Path -Parent $PSScriptRoot
$conns = Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue
foreach ($c in $conns) {
    Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 2
Start-Process -FilePath python -ArgumentList 'backend/run_hub.py' `
    -WorkingDirectory $Repo `
    -RedirectStandardOutput "$Repo\backend_out.log" `
    -RedirectStandardError "$Repo\backend_err.log" `
    -WindowStyle Hidden
Start-Sleep -Seconds 4
Write-Output 'hub restarted'