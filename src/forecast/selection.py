"""คัดเลือกสินค้า 14 รายการหลัก (หมวดย่อยละ 2) และสินค้ากันไว้ (หมวดย่อยละ 1)

ใช้ข้อมูลถึง train_end เท่านั้น ไม่ดูข้อมูลช่วงตรวจสอบหรือทดสอบ
กติกา (กำหนดตายตัว ทำซ้ำได้):
  1. ผ่านเกณฑ์คุณภาพ: เริ่มขายก่อน train_end >= min_history_days วัน,
     ช่วงท้าย recent_window_days วันมียอดเฉลี่ย >= min_recent_mean
     และไม่มีช่วงยอดศูนย์ติดกันเกิน max_zero_run_recent วัน
  2. เรียงผู้ผ่านเกณฑ์ในหมวดย่อยตามสัดส่วนวันยอดเป็นศูนย์ (zero rate) ช่วงท้าย
  3. เลือกสินค้าหลักที่ตำแหน่งควอนไทล์ 0.25 (ขายสม่ำเสมอกว่า) และ 0.75 (ขายเป็นช่วง ๆ กว่า)
     และสินค้ากันไว้ที่ควอนไทล์ 0.5 เพื่อให้รูปแบบยอดขายหลากหลาย
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ExperimentConfig


def _max_zero_run(x: np.ndarray) -> int:
    best = run = 0
    for v in x:
        run = run + 1 if v == 0 else 0
        best = max(best, run)
    return best


def item_profiles(df: pd.DataFrame, cfg: ExperimentConfig) -> pd.DataFrame:
    train_end = pd.Timestamp(cfg.train_end)
    hist = df[df["date"] <= train_end]
    recent_start = train_end - pd.Timedelta(days=cfg.recent_window_days - 1)
    rows = []
    for item, g in hist.groupby("item_id", sort=True):
        sold = g.loc[g["sales"] > 0, "date"]
        first_sale = sold.min() if len(sold) else pd.NaT
        recent = g.loc[g["date"] >= recent_start, "sales"].to_numpy()
        rows.append({
            "item_id": item,
            "dept_id": g["dept_id"].iat[0],
            "cat_id": g["cat_id"].iat[0],
            "first_sale": first_sale,
            "history_days": (train_end - first_sale).days + 1 if pd.notna(first_sale) else 0,
            "recent_mean": float(recent.mean()),
            "recent_std": float(recent.std()),
            "recent_zero_rate": float((recent == 0).mean()),
            "recent_max_zero_run": _max_zero_run(recent),
        })
    prof = pd.DataFrame(rows)
    prof["eligible"] = (
        (prof["history_days"] >= cfg.min_history_days)
        & (prof["recent_mean"] >= cfg.min_recent_mean)
        & (prof["recent_max_zero_run"] <= cfg.max_zero_run_recent)
    )
    return prof


def _pick_at_quantile(cands: pd.DataFrame, q: float, taken: set[str]) -> str:
    order = cands[~cands["item_id"].isin(taken)].reset_index(drop=True)
    idx = int(round(q * (len(order) - 1)))
    return order.loc[idx, "item_id"]


def select_items(df: pd.DataFrame, cfg: ExperimentConfig) -> pd.DataFrame:
    prof = item_profiles(df, cfg)
    chosen = []
    for dept in cfg.departments:
        cands = (prof[(prof["dept_id"] == dept) & prof["eligible"]]
                 .sort_values(["recent_zero_rate", "item_id"]).reset_index(drop=True))
        need = cfg.main_items_per_dept + cfg.heldout_items_per_dept
        if len(cands) < need:
            raise ValueError(f"{dept}: สินค้าผ่านเกณฑ์ {len(cands)} รายการ ไม่พอ {need}")
        taken: set[str] = set()
        plan = [(0.25, "main", "regular"), (0.75, "main", "intermittent"), (0.5, "heldout", "median")]
        for q, role, pattern in plan:
            item = _pick_at_quantile(cands, q, taken)
            taken.add(item)
            row = cands[cands["item_id"] == item].iloc[0].to_dict()
            row.update(role=role, pattern=pattern, eligible_in_dept=len(cands))
            chosen.append(row)
    out = pd.DataFrame(chosen)
    cols = ["item_id", "dept_id", "cat_id", "role", "pattern", "first_sale", "history_days",
            "recent_mean", "recent_std", "recent_zero_rate", "recent_max_zero_run", "eligible_in_dept"]
    return out[cols]
