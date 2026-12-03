"""โหลดข้อมูล M5 และแปลงเป็นตารางยาว (long format): date, item_id, dept_id, cat_id, sales"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .config import RAW_DIR, PROCESSED_DIR

SALES_FILE = "sales_train_evaluation.csv"   # d_1..d_1941 (ครอบคลุมกว่า validation)
CALENDAR_FILE = "calendar.csv"
ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_calendar(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    cal = pd.read_csv(raw_dir / CALENDAR_FILE, usecols=["date", "d"])
    cal["date"] = pd.to_datetime(cal["date"])
    return cal


def load_store_sales(store_id: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """อ่านยอดขายรายวันของร้านเดียว คืนค่าเป็นตารางยาวเรียงตาม item_id, date"""
    header = pd.read_csv(raw_dir / SALES_FILE, nrows=0).columns
    day_cols = [c for c in header if c.startswith("d_")]
    dtypes = {c: "int16" for c in day_cols}
    wide = pd.read_csv(raw_dir / SALES_FILE, dtype=dtypes)
    wide = wide[wide["store_id"] == store_id]
    if wide.empty:
        raise ValueError(f"ไม่พบร้าน {store_id}")

    long = wide.melt(id_vars=ID_COLS, value_vars=day_cols, var_name="d", value_name="sales")
    cal = load_calendar(raw_dir)
    long = long.merge(cal, on="d", how="left", validate="many_to_one")
    if long["date"].isna().any():
        raise ValueError("มีวันในยอดขายที่ไม่พบใน calendar.csv")
    long = long[["date", "item_id", "dept_id", "cat_id", "sales"]]
    long["sales"] = long["sales"].astype("int32")
    return long.sort_values(["item_id", "date"], ignore_index=True)


def check_daily_series(df: pd.DataFrame) -> list[str]:
    """ตรวจคุณภาพข้อมูลยาว: คีย์ซ้ำ ค่าว่าง ค่าติดลบ และวันขาดหาย คืนรายการปัญหา (ว่าง = ผ่าน)"""
    problems: list[str] = []
    if df[["date", "item_id", "sales"]].isna().any().any():
        problems.append("มีค่าว่างใน date/item_id/sales")
    if (df["sales"] < 0).any():
        problems.append(f"มีค่าติดลบ {int((df['sales'] < 0).sum())} แถว")
    dup = df.duplicated(["item_id", "date"]).sum()
    if dup:
        problems.append(f"มีคีย์ (item_id, date) ซ้ำ {int(dup)} แถว")
    for item, g in df.groupby("item_id"):
        expected = (g["date"].max() - g["date"].min()).days + 1
        if len(g) != expected:
            problems.append(f"{item}: วันที่ไม่ต่อเนื่อง ({len(g)}/{expected} วัน)")
    return problems


def processed_store_path(store_id: str) -> Path:
    return PROCESSED_DIR / f"sales_{store_id}.parquet"


def get_store_sales(store_id: str, rebuild: bool = False) -> pd.DataFrame:
    """โหลดจากไฟล์ parquet ที่เตรียมไว้ ถ้ายังไม่มีจะสร้างจาก CSV ต้นฉบับ"""
    path = processed_store_path(store_id)
    if path.exists() and not rebuild:
        return pd.read_parquet(path)
    df = load_store_sales(store_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df
