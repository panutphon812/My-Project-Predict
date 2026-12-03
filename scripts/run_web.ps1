# เปิดเว็บ StockSight แล้วเปิดเบราว์เซอร์ให้อัตโนมัติ (เรียกจาก เปิดเว็บ.bat)
param([switch]$NoBrowser)   # -NoBrowser ใช้ทดสอบ: เปิดเว็บแต่ไม่เปิดเบราว์เซอร์

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$url = "http://localhost:8000"
$health = "http://127.0.0.1:8000/healthz"   # ใช้ IPv4 ตรง ๆ (localhost อาจไปทาง IPv6 ซึ่งเว็บไม่ได้ฟัง)

if (-not (Test-Path $py)) {
    Write-Host "[X] ไม่พบ .venv กรุณาติดตั้งตาม README ก่อน" -ForegroundColor Red
    Read-Host "กด Enter เพื่อปิด"; exit 1
}
if (-not (Test-Path (Join-Path $root "models\lightgbm.joblib"))) {
    Write-Host "[X] ไม่พบโมเดล models\lightgbm.joblib กรุณารันสคริปต์ 01-04 ตาม README ก่อน" -ForegroundColor Red
    Read-Host "กด Enter เพื่อปิด"; exit 1
}
try {
    Invoke-WebRequest $health -UseBasicParsing -TimeoutSec 2 | Out-Null
    Write-Host "เว็บเปิดอยู่แล้ว กำลังเปิดเบราว์เซอร์..."
    Start-Process $url
    exit 0
} catch {}

Write-Host "กำลังเปิด StockSight ที่ $url" -ForegroundColor Cyan
Write-Host "ปิดหน้าต่างนี้ = ปิดเว็บ"
if (-not $NoBrowser) { Start-Job -ScriptBlock {
    param($u, $h)
    for ($i = 0; $i -lt 60; $i++) {
        try { Invoke-WebRequest $h -UseBasicParsing -TimeoutSec 2 | Out-Null; Start-Process $u; return } catch { Start-Sleep 1 }
    }
} -ArgumentList $url, $health | Out-Null }
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 8000
Read-Host "เว็บหยุดทำงานแล้ว กด Enter เพื่อปิด"
