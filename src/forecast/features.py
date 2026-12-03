"""สร้างตารางพยากรณ์แบบตรง (direct multi-horizon) สำหรับโมเดลร่วมหลายสินค้า

หนึ่งแถว = (สินค้า, จุดเริ่มพยากรณ์ t, ระยะพยากรณ์ h) ค่าคำตอบคือยอดขายวัน t+h
ตัวแปรทุกตัวคำนวณจากยอดขาย <= t เท่านั้น และปฏิทินของวันเป้าหมาย (ทราบล่วงหน้าเสมอ)
ไม่ใช้รหัสสินค้าเป็นตัวแปร เพื่อให้ใช้กับสินค้าใหม่ได้
ไม่ใช้วันเทศกาล/SNAP/ราคา เพราะผู้ใช้ที่อัปโหลดไฟล์ไม่จำเป็นต้องมีข้อมูลเหล่านี้

การคำนวณทำแบบเวกเตอร์ (numpy) ทุกจุดเริ่มพร้อมกัน ค่าเฉลี่ยเคลื่อนที่ใช้ผลรวมสะสม (cumsum)
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

LAGS = tuple(range(1, 15))          # ยอดขายย้อนหลัง 1..14 วันจาก t (lag_1 = วัน t)
WINDOWS = (7, 14, 28, 56)

# กลุ่มตัวแปร ใช้ทดลองชุดตัวแปร (feature set) ในขั้นปรับโมเดล
FEATURE_GROUPS: dict[str, list[str]] = {
    "horizon": ["h"],
    "lags": [f"lag_{k}" for k in LAGS],
    "same_weekday": ["same_wd_1", "same_wd_2", "same_wd_mean4"],
    "rolling": [f"mean_{w}" for w in WINDOWS] + ["std_28", "max_28", "trend_7_28"],
    "intermittency": ["zero_rate_28", "days_since_sale"],
    "calendar": ["target_wd_sin", "target_wd_cos", "target_dom", "target_month_sin", "target_month_cos"]
                + [f"target_wd_{d}" for d in range(7)],
}
FEATURE_COLUMNS: list[str] = [c for cols in FEATURE_GROUPS.values() for c in cols]


def to_matrix(df: pd.DataFrame, items: Iterable[str] | None = None) -> tuple[np.ndarray, list[str], pd.DatetimeIndex]:
    """แปลงตารางยาวเป็นเมทริกซ์ สินค้า x วัน (วันต่อเนื่อง ไม่มีช่องว่าง)"""
    if items is not None:
        df = df[df["item_id"].isin(list(items))]
    wide = df.pivot(index="item_id", columns="date", values="sales").sort_index()
    dates = pd.date_range(wide.columns.min(), wide.columns.max(), freq="D")
    wide = wide.reindex(columns=dates)
    if wide.isna().any().any():
        raise ValueError("ข้อมูลมีวันขาดหาย ต้องเติมหรือแก้ก่อนสร้างตัวแปร")
    return wide.to_numpy(dtype=float), list(wide.index), dates


def _window_sum(cs: np.ndarray, t: np.ndarray, w: int) -> np.ndarray:
    """ผลรวมของวัน t-w+1..t จาก cumsum ที่มีคอลัมน์ 0 นำหน้า -> shape (items, len(t))"""
    return cs[:, t + 1] - cs[:, t + 1 - w]


def build_frame(mat: np.ndarray, items: list[str], dates: pd.DatetimeIndex,
                origins: Iterable[pd.Timestamp], horizon: int, min_lookback: int,
                with_target: bool = True) -> pd.DataFrame:
    """สร้างตาราง (item, origin, h) พร้อมตัวแปร ข้ามจุดเริ่มที่ประวัติไม่พอ
    with_target=True จะตัดจุดเริ่มที่ไม่มีคำตอบครบ 14 วันทิ้ง"""
    n_items, n_days = mat.shape
    pos = pd.Index(dates).get_indexer(pd.DatetimeIndex(list(origins)))
    pos = pos[(pos >= 0) & (pos + 1 >= max(min_lookback, 56))]
    if with_target:
        pos = pos[pos + horizon < n_days]
    if len(pos) == 0:
        return pd.DataFrame(columns=["item_id", "origin", "target_date", *FEATURE_COLUMNS]
                            + (["y_true"] if with_target else []))

    zero = np.zeros((n_items, 1))
    cs = np.hstack([zero, np.cumsum(mat, axis=1)])
    cs2 = np.hstack([zero, np.cumsum(mat ** 2, axis=1)])
    csz = np.hstack([zero, np.cumsum(mat == 0, axis=1)])
    # ตำแหน่งวันล่าสุดที่ขายได้ (<= แต่ละวัน), -1 ถ้ายังไม่เคยขาย
    idx = np.where(mat > 0, np.arange(n_days), -1)
    last_sale = np.maximum.accumulate(idx, axis=1)

    base: dict[str, np.ndarray] = {}
    for k in LAGS:
        base[f"lag_{k}"] = mat[:, pos - k + 1]
    for w in WINDOWS:
        base[f"mean_{w}"] = _window_sum(cs, pos, w) / w
    var28 = _window_sum(cs2, pos, 28) / 28 - base["mean_28"] ** 2
    base["std_28"] = np.sqrt(np.clip(var28, 0, None))
    base["zero_rate_28"] = _window_sum(csz, pos, 28) / 28
    win = np.lib.stride_tricks.sliding_window_view(mat, 28, axis=1)   # win[:, j] = วัน j..j+27
    base["max_28"] = win[:, pos - 27].max(axis=2)
    base["trend_7_28"] = base["mean_7"] - base["mean_28"]
    ls = last_sale[:, pos]
    base["days_since_sale"] = np.where(ls >= 0, pos - ls, pos + 1).astype(float)

    n_o = len(pos)
    item_col = np.repeat(np.asarray(items, dtype=object), n_o)
    origin_dates = dates[pos]
    blocks = []
    for h in range(1, horizon + 1):
        target = origin_dates + pd.Timedelta(days=h)
        b: dict[str, np.ndarray] = {
            "item_id": item_col,
            "origin": np.tile(origin_dates.values, n_items),
            "target_date": np.tile(target.values, n_items),
            "h": np.full(n_items * n_o, h),
        }
        for name, arr in base.items():
            b[name] = arr.ravel()
        k1 = int(np.ceil(h / 7)) * 7                       # ถอยจากวันเป้าหมาย k1 วัน -> ไม่เกิน t
        p1 = pos + h - k1
        b["same_wd_1"] = mat[:, p1].ravel()
        b["same_wd_2"] = mat[:, p1 - 7].ravel()
        b["same_wd_mean4"] = np.mean([mat[:, p1 - 7 * j] for j in range(4)], axis=0).ravel()
        wd = np.tile(target.day_of_week.to_numpy(), n_items)
        month = np.tile(target.month.to_numpy(), n_items)
        b["target_wd_sin"] = np.sin(2 * np.pi * wd / 7)
        b["target_wd_cos"] = np.cos(2 * np.pi * wd / 7)
        b["target_dom"] = np.tile(target.day.to_numpy(), n_items)
        b["target_month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
        b["target_month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
        for d in range(7):
            b[f"target_wd_{d}"] = (wd == d).astype(float)
        if with_target:
            b["y_true"] = mat[:, pos + h].ravel()
        blocks.append(pd.DataFrame(b))
    out = pd.concat(blocks, ignore_index=True)
    cols = ["item_id", "origin", "target_date"] + FEATURE_COLUMNS + (["y_true"] if with_target else [])
    return out[cols].sort_values(["origin", "item_id", "h"], ignore_index=True)
