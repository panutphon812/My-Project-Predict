"""ตัวชี้วัดความแม่นยำ: MAE, RMSE, MASE

MASE ใช้ตัวหารเป็นค่าเฉลี่ยความคลาดเคลื่อนสัมบูรณ์ของวิธีพื้นฐานตามฤดูกาล (lag 7)
คำนวณจากยอดขายช่วงฝึกของสินค้านั้น (ถึง train_end หรือถึงจุดเริ่มพยากรณ์สำหรับสินค้าใหม่)
ถ้าตัวหารเป็นศูนย์ (ยอดขายคงที่ทั้งช่วง) จะไม่คำนวณ MASE ของสินค้านั้นและรายงานจำนวนที่ถูกตัดออก
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEASON = 7


def mase_scale(history: np.ndarray, season: int = SEASON) -> float:
    history = np.asarray(history, dtype=float)
    if len(history) <= season:
        return float("nan")
    return float(np.mean(np.abs(history[season:] - history[:-season])))


def item_scales(df: pd.DataFrame, end_date: str | pd.Timestamp, start_from_first_sale: bool = True) -> pd.Series:
    """คืน Series item_id -> ตัวหาร MASE จากประวัติถึง end_date"""
    end = pd.Timestamp(end_date)
    out = {}
    for item, g in df[df["date"] <= end].groupby("item_id"):
        s = g.sort_values("date")["sales"].to_numpy()
        if start_from_first_sale and (s > 0).any():
            s = s[np.argmax(s > 0):]
        out[item] = mase_scale(s)
    return pd.Series(out, name="mase_scale")


def summarize(pred: pd.DataFrame, scales: pd.Series, by: list[str] | None = None) -> pd.DataFrame:
    """pred ต้องมีคอลัมน์ item_id, y_true, y_pred (และคอลัมน์ใน by)"""
    p = pred.copy()
    p["err"] = p["y_pred"] - p["y_true"]
    p["abs_err"] = p["err"].abs()
    p["sq_err"] = p["err"] ** 2
    p["scale"] = p["item_id"].map(scales)
    valid = p["scale"].notna() & (p["scale"] > 0)
    p["scaled_abs_err"] = np.where(valid, p["abs_err"] / p["scale"].where(valid, 1.0), np.nan)

    def agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "n": len(g),
            "MAE": g["abs_err"].mean(),
            "RMSE": float(np.sqrt(g["sq_err"].mean())),
            "MASE": g["scaled_abs_err"].mean(),          # เฉลี่ยเฉพาะแถวที่ตัวหาร > 0
            "mase_excluded_rows": int(g["scaled_abs_err"].isna().sum()),
            "bias": g["err"].mean(),
            "WAPE_%": 100 * g["abs_err"].sum() / g["y_true"].sum() if g["y_true"].sum() > 0 else np.nan,
        })

    if not by:
        return agg(p).to_frame().T
    return p.groupby(by, sort=True).apply(agg, include_groups=False).reset_index()
