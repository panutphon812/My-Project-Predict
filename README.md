# พยากรณ์ยอดขายและสนับสนุนการวางแผนจัดซื้อ (M5, ร้านเดียว 14 สินค้า)

โค้ดของปริญญานิพนธ์ "การพัฒนาเว็บแอปพลิเคชันสำหรับพยากรณ์ยอดขายและสนับสนุนการวางแผนจัดซื้อสินค้าสำหรับร้านค้าปลีก"
ขอบเขตเต็มอยู่ใน `เล่มโปรเจค/`

## โครงสร้าง

```
Dataset/m5-forecasting-accuracy/   ข้อมูล M5 ต้นฉบับ (ห้ามแก้)
src/forecast/
  config.py      ค่าตั้งต้นทั้งหมด: ร้าน, เกณฑ์เลือกสินค้า, วันแบ่งชุด, horizon=14
  data.py        โหลด M5 -> ตารางยาว + ตรวจคุณภาพข้อมูล
  selection.py   เลือกสินค้า 14 หลัก + 7 กันไว้ จากข้อมูลช่วงฝึกเท่านั้น
  splits.py      rolling origin ของชุดตรวจสอบ/ทดสอบ
  features.py    ตัวแปรย้อนหลัง + ปฏิทินวันเป้าหมาย (direct multi-horizon, ไม่ใช้รหัสสินค้า)
  datasets.py    ประกอบตารางฝึก/ตรวจสอบ/ทดสอบ พร้อมกติกากันข้อมูลรั่ว
  baselines.py   วิธีพื้นฐาน: seasonal naive, ค่าเฉลี่ย 28 วัน, ค่าเฉลี่ยวันเดียวกัน 4 สัปดาห์
  metrics.py     MAE, RMSE, MASE (ตัดสินค้าที่ตัวหารเป็นศูนย์และรายงานจำนวน), WAPE, bias
scripts/
  01_prepare_data.py          เตรียมข้อมูล + เลือกสินค้า + บันทึกการแบ่งชุด
  02_baselines_validation.py  วิธีพื้นฐาน + LightGBM เบื้องต้น บนชุดตรวจสอบ
  03_tune_validation.py       ทดลองชุดตัวแปร + ปรับค่าการฝึก LightGBM/Ridge แล้วตรึงค่า
  04_freeze_and_save.py       ฝึกโมเดลที่ตรึงใหม่ด้วยข้อมูลถึงสิ้นชุดตรวจสอบ แล้วบันทึกลง models/
  05_error_analysis.py        วิเคราะห์ข้อผิดพลาดบนชุดตรวจสอบ + กราฟ (outputs/05_error_analysis/)
  06_test_evaluation.py       ประเมินบนชุดทดสอบ + สินค้ากันไว้ (เปิดแล้ว 2026-12-03 ห้ามปรับโมเดลอีก)
  07_purchase_validation.py   สร้างสถานการณ์จัดซื้อ 3 แบบ + เลือกค่าเผื่อ k บนช่วงตรวจสอบ แล้วตรึง
  08_purchase_test.py         เปรียบเทียบแผนจัดซื้อบนช่วงทดสอบ (LightGBM/Ridge + MILP, สั่งทุก 7 วัน, พยากรณ์สมบูรณ์)
src/purchase/                 scenario (ข้อมูลจำลอง), simulator (สต็อกรายวัน), policies (MILP + รอบ 7 วัน), experiment
docs/                         ร่างเอกสารบทที่ 3 และบทที่ 4
src/forecast/models.py        LightGBM และ Ridge (อินเทอร์เฟซเดียวกัน)
src/forecast/predict.py       ตรวจไฟล์อัปโหลด + ทำนาย 14 วันด้วยโมเดลที่บันทึกไว้ (ไม่ฝึกใหม่)
app/                          เว็บแอป StockSight (FastAPI + SQLite + Chart.js) ดูหลักการออกแบบใน docs/design/
  main.py        หน้าเว็บและเส้นทาง (หน้าหลัก, พยากรณ์, จัดการสินค้า, วางแผนจัดซื้อ, รายงาน, ตั้งค่า, อัปโหลด)
  services.py    พยากรณ์ด้วยโมเดลที่บันทึกไว้, สถานะสต็อก, วางแผน MILP 14 วัน, จำลองย้อนหลังเทียบสั่งทุก 7 วัน, ส่งออก CSV
  db.py, seed.py ฐานข้อมูล data/app/stocksight.db + ข้อมูลตัวอย่าง (M5 CA_1 14 สินค้า + ผู้จำหน่ายจำลอง)
tests/                        ทดสอบการกันข้อมูลรั่ว, seasonal naive, การแบ่งชุด, MASE, การตรวจไฟล์, การทำนาย
data/processed/ outputs/ models/   ไฟล์ที่สคริปต์สร้าง (สร้างใหม่ได้ทั้งหมด)
```

## วิธีรัน (PowerShell)

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\01_prepare_data.py
.venv\Scripts\python.exe scripts\02_baselines_validation.py
.venv\Scripts\python.exe scripts\03_tune_validation.py
.venv\Scripts\python.exe scripts\04_freeze_and_save.py
.venv\Scripts\python.exe -m pytest -q tests
```

## เปิดเว็บแอป

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

แล้วเปิด http://localhost:8000 (ครั้งแรกระบบสร้างข้อมูลตัวอย่างให้อัตโนมัติ ต้องรันสคริปต์ 01, 04, 06, 07, 08 มาก่อน)

- ใช้งานได้โดยไม่ต้องต่ออินเทอร์เน็ต (ฟอนต์และ Chart.js อยู่ใน `app/static/vendor/`)
- ข้อมูลตัวอย่างมียอดขายถึง 15 พ.ค. 2016 ส่วน 16–22 พ.ค. ดาวน์โหลดได้ทีละวันจากหน้าอัปโหลด ("ไฟล์สาธิต") เพื่อสาธิตการเพิ่มข้อมูลรายวันพร้อมหักสต็อก

## การแบ่งข้อมูล

| ชุด | วันคำตอบ | จุดเริ่มพยากรณ์ |
|---|---|---|
| ฝึก | ถึง 2015-06-30 | ทุกวันที่มีประวัติ ≥ 56 วันหลังเริ่มขาย |
| ตรวจสอบ | 2015-07-01 ถึง 2015-12-31 | 25 จุด ทุก 7 วัน (2015-06-30 ถึง 2015-12-15) |
| ทดสอบ | 2016-01-01 ถึง 2016-05-22 | 19 จุด ทุก 7 วัน (2015-12-31 ถึง 2016-05-05) **เปิดแล้ว 2026-12-03** |

ชุดทดสอบเปิดหลังตรึงโมเดล (LightGBM เป็นโมเดลหลัก) ห้ามแก้ค่าใน config, 03_tune หรือ models/ อีก
