"""ค่าตั้งต้นของการทดลองทั้งหมด รวมไว้ที่เดียวเพื่อให้ทำซ้ำได้

ทุกวันที่ในไฟล์นี้กำหนดไว้ก่อนเปิดดูผลชุดทดสอบ และห้ามแก้หลังจากประเมินชุดทดสอบแล้ว
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "Dataset" / "m5-forecasting-accuracy"
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


@dataclass(frozen=True)
class ExperimentConfig:
    # ---- ข้อมูล ----
    store_id: str = "CA_1"
    departments: tuple[str, ...] = (
        "FOODS_1", "FOODS_2", "FOODS_3",
        "HOBBIES_1", "HOBBIES_2",
        "HOUSEHOLD_1", "HOUSEHOLD_2",
    )
    main_items_per_dept: int = 2      # 7 หมวดย่อย x 2 = 14 สินค้าหลัก
    heldout_items_per_dept: int = 1   # กันไว้ทดสอบกับรหัสสินค้าใหม่ (ไม่ใช้ฝึกหรือเลือกโมเดล)

    # ---- เกณฑ์คัดเลือกสินค้า (ใช้ข้อมูลช่วงฝึกเท่านั้น) ----
    min_history_days: int = 365 * 3   # ต้องเริ่มมียอดขายก่อน train_end อย่างน้อยเท่านี้
    recent_window_days: int = 365     # ช่วงท้ายของข้อมูลฝึกที่ใช้วัดว่ายังขายอยู่
    max_zero_run_recent: int = 56     # ห้ามมีช่วงขายเป็นศูนย์ติดกันเกินนี้ในช่วงท้าย (กันสินค้าเลิกขาย/ขาดสต็อกนาน)
    min_recent_mean: float = 0.3      # ยอดขายเฉลี่ยต่อวันขั้นต่ำในช่วงท้าย

    # ---- การแบ่งข้อมูลตามเวลา ----
    horizon: int = 14
    train_end: str = "2015-06-30"     # วันสุดท้ายที่ค่าคำตอบ (target) ใช้ฝึกได้
    validation_end: str = "2015-12-31"  # วันสุดท้ายของค่าคำตอบในชุดตรวจสอบ
    test_end: str = "2016-05-22"      # วันสุดท้ายของข้อมูล M5 ที่มีคำตอบ
    origin_step_days: int = 7         # ระยะห่างระหว่างจุดเริ่มพยากรณ์ (rolling origin)

    # ---- ตัวแปรย้อนหลัง ----
    min_lookback_days: int = 56       # ประวัติขั้นต่ำที่ต้องมีก่อนจุดเริ่มพยากรณ์

    seed: int = 812

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


CONFIG = ExperimentConfig()
