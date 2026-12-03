"""แบ่งข้อมูลตามลำดับเวลาด้วยจุดเริ่มพยากรณ์แบบเลื่อน (rolling origin)

นิยาม: จุดเริ่มพยากรณ์ (origin) t = วันสุดท้ายที่ทราบยอดขาย
ผลพยากรณ์ครอบคลุมวัน t+1 ... t+H (H = 14)

กติกากันข้อมูลรั่ว:
  - ชุดฝึก: ใช้ได้เฉพาะคู่ (origin, h) ที่วันคำตอบ t+h <= train_end
  - ชุดตรวจสอบ: origin >= train_end และ t+H <= validation_end
  - ชุดทดสอบ:   origin >= validation_end และ t+H <= test_end
    origin แรกของแต่ละชุดคือวันสุดท้ายของชุดก่อนหน้า (ทราบยอดแล้ว) ดังนั้นวันคำตอบทุกวัน
    อยู่ในช่วงของชุดตัวเองเท่านั้น ไม่ข้ามไปชุดถัดไป
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import ExperimentConfig


@dataclass(frozen=True)
class Split:
    name: str
    origins: tuple[pd.Timestamp, ...]
    target_start: pd.Timestamp
    target_end: pd.Timestamp


def _origins(first_origin: pd.Timestamp, last_target: pd.Timestamp, cfg: ExperimentConfig) -> tuple[pd.Timestamp, ...]:
    last_origin = last_target - pd.Timedelta(days=cfg.horizon)
    out = []
    t = first_origin
    while t <= last_origin:
        out.append(t)
        t += pd.Timedelta(days=cfg.origin_step_days)
    return tuple(out)


def make_splits(cfg: ExperimentConfig) -> dict[str, Split]:
    train_end = pd.Timestamp(cfg.train_end)
    val_end = pd.Timestamp(cfg.validation_end)
    test_end = pd.Timestamp(cfg.test_end)
    one = pd.Timedelta(days=1)
    val = Split("validation", _origins(train_end, val_end, cfg), train_end + one, val_end)
    test = Split("test", _origins(val_end, test_end, cfg), val_end + one, test_end)
    return {"validation": val, "test": test}


def describe_splits(cfg: ExperimentConfig) -> pd.DataFrame:
    rows = [{"split": "train", "target_start": "(เริ่มข้อมูล)", "target_end": cfg.train_end,
             "n_origins": "ทุกวันที่มีประวัติพอ", "first_origin": "", "last_origin": ""}]
    for s in make_splits(cfg).values():
        rows.append({
            "split": s.name, "target_start": s.target_start.date(), "target_end": s.target_end.date(),
            "n_origins": len(s.origins), "first_origin": s.origins[0].date(), "last_origin": s.origins[-1].date(),
        })
    return pd.DataFrame(rows)
