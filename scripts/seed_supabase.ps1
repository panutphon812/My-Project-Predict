# ใส่ข้อมูลเดโมลง Supabase ครั้งแรก (ต้องรันบนเครื่องที่มี data/processed/sales_CA_1.parquet)
# วิธีใช้: .\scripts\seed_supabase.ps1  แล้ววาง connection string (Session pooler) เมื่อถูกถาม
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$url = Read-Host "วาง DATABASE_URL ของ Supabase (Session pooler)"
$env:DATABASE_URL = $url
& (Join-Path $root ".venv\Scripts\python.exe") -c "from app.seed import seed_demo; from app.db import session; from app import services as s; print(seed_demo()); exec('with session() as c: s.run_forecast(c)'); print('seed + forecast OK')"
Remove-Item Env:DATABASE_URL
