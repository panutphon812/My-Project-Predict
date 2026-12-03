"""ประกอบตารางฝึก/ตรวจสอบ/ทดสอบจากข้อมูลยาว โดยบังคับกติกากันข้อมูลรั่วไว้ในที่เดียว"""
from __future__ import annotations

import pandas as pd

from .config import ExperimentConfig
from .features import build_frame, to_matrix
from .splits import make_splits


def _first_sale(df: pd.DataFrame) -> pd.Series:
    return df[df["sales"] > 0].groupby("item_id")["date"].min()


def train_frame(df: pd.DataFrame, items: list[str], cfg: ExperimentConfig, step_days: int = 1,
                end_date: str | None = None) -> pd.DataFrame:
    """จุดเริ่มพยากรณ์ทุก step_days วัน เก็บเฉพาะแถวที่วันคำตอบ <= end_date (ค่าเริ่มต้น train_end)
    และตัดช่วงก่อนสินค้าเริ่มวางขาย + min_lookback (ศูนย์ก่อนเปิดขายไม่ใช่ความต้องการจริง)
    end_date = validation_end ใช้ตอนฝึกโมเดลสุดท้ายหลังตรึงค่าการฝึกแล้วเท่านั้น"""
    train_end = pd.Timestamp(end_date or cfg.train_end)
    mat, ids, dates = to_matrix(df[df["date"] <= train_end], items)
    origins = dates[cfg.min_lookback_days - 1 : len(dates) - 1 : step_days]
    fr = build_frame(mat, ids, dates, origins, cfg.horizon, cfg.min_lookback_days, with_target=False)
    # เติมคำตอบแยก เพื่อไม่ตัดจุดเริ่มท้ายช่วงที่บาง h ยังอยู่ใน train
    lookup = df[df["item_id"].isin(items)].set_index(["item_id", "date"])["sales"]
    fr = fr[fr["target_date"] <= train_end].copy()
    fr["y_true"] = lookup.reindex(pd.MultiIndex.from_frame(fr[["item_id", "target_date"]])).to_numpy(dtype=float)
    start_ok = fr["item_id"].map(_first_sale(df)) + pd.Timedelta(days=cfg.min_lookback_days)
    return fr[fr["origin"] >= start_ok].reset_index(drop=True)


def eval_frame(df: pd.DataFrame, items: list[str], cfg: ExperimentConfig, split: str) -> pd.DataFrame:
    """ตารางของชุด validation หรือ test ตามจุดเริ่มพยากรณ์ที่กำหนดใน splits.py
    ใช้ข้อมูลไม่เกินวันสุดท้ายของชุดนั้น เพื่อไม่ให้แตะข้อมูลชุดถัดไป"""
    s = make_splits(cfg)[split]
    mat, ids, dates = to_matrix(df[df["date"] <= s.target_end], items)
    fr = build_frame(mat, ids, dates, s.origins, cfg.horizon, cfg.min_lookback_days, with_target=True)
    assert fr["target_date"].between(s.target_start, s.target_end).all()
    return fr
