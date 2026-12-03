"""วิธีพยากรณ์พื้นฐานสำหรับเป็นจุดอ้างอิง (ไม่มีการฝึก)

- seasonal_naive : ยอดขายวันเดียวกันของสัปดาห์ล่าสุดที่ทราบ ณ จุดเริ่มพยากรณ์ (ตามที่เล่มกำหนด)
- moving_avg_28  : ค่าเฉลี่ยยอดขาย 28 วันล่าสุด ใช้ค่าเดียวกันทั้ง 14 วัน
- weekday_avg_4  : ค่าเฉลี่ยยอดขายวันเดียวกันของสัปดาห์ 4 สัปดาห์ล่าสุด
ทุกวิธีอ่านค่าจากคอลัมน์ในตารางที่ features.build_frame สร้าง จึงใช้ข้อมูลถึงจุดเริ่มพยากรณ์เท่านั้น
"""
from __future__ import annotations

import pandas as pd

BASELINES = {
    "seasonal_naive": "same_wd_1",
    "moving_avg_28": "mean_28",
    "weekday_avg_4": "same_wd_mean4",
}


def predict_baselines(frame: pd.DataFrame) -> pd.DataFrame:
    """คืนตารางยาว: item_id, origin, h, target_date, y_true, method, y_pred"""
    keys = ["item_id", "origin", "h", "target_date", "y_true"]
    parts = []
    for name, col in BASELINES.items():
        p = frame[keys].copy()
        p["method"] = name
        p["y_pred"] = frame[col].to_numpy()
        parts.append(p)
    return pd.concat(parts, ignore_index=True)
