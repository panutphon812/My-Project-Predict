"""ใช้โมเดลที่บันทึกไว้ทำนายข้อมูลใหม่ (เช่น ไฟล์ CSV ที่ผู้ใช้อัปโหลด) โดยไม่ฝึกใหม่

รูปแบบข้อมูลเข้า: ตารางยาว คอลัมน์ date, item_id, sales (หนึ่งแถวต่อสินค้าต่อวัน)
ผลลัพธ์: พยากรณ์ 14 วันถัดจากวันล่าสุดของแต่ละสินค้า
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import PROJECT_ROOT
from .features import build_frame, to_matrix
from .models import ForecastModel

MODEL_DIR = PROJECT_ROOT / "models"
REQUIRED_COLUMNS = ("date", "item_id", "sales")


def save_model(model: ForecastModel, meta: dict, model_dir: Path = MODEL_DIR) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"{model.kind}.joblib"
    joblib.dump(model, path)
    (model_dir / f"{model.kind}.json").write_text(
        json.dumps({**meta, "spec": model.spec(), "features": model.features}, ensure_ascii=False, indent=2,
                   default=str), encoding="utf-8")
    return path


def load_model(kind: str, model_dir: Path = MODEL_DIR) -> tuple[ForecastModel, dict]:
    model = joblib.load(model_dir / f"{kind}.joblib")
    meta = json.loads((model_dir / f"{kind}.json").read_text(encoding="utf-8"))
    return model, meta


def validate_sales(df: pd.DataFrame, min_history: int) -> list[str]:
    """ตรวจข้อมูลก่อนพยากรณ์ คืนรายการปัญหา (ว่าง = ผ่าน)"""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [f"ไม่มีคอลัมน์ {', '.join(missing)}"]
    errors: list[str] = []
    dates = pd.to_datetime(df["date"], errors="coerce")
    if dates.isna().any():
        errors.append(f"วันที่อ่านไม่ได้หรือว่าง {int(dates.isna().sum())} แถว")
    if df["item_id"].isna().any() or (df["item_id"].astype(str).str.strip() == "").any():
        errors.append("มีรหัสสินค้าว่าง")
    sales = pd.to_numeric(df["sales"], errors="coerce")
    if sales.isna().any():
        errors.append(f"จำนวนขายว่างหรือไม่ใช่ตัวเลข {int(sales.isna().sum())} แถว")
    if (sales < 0).any():
        errors.append(f"จำนวนขายติดลบ {int((sales < 0).sum())} แถว")
    if errors:
        return errors
    tmp = pd.DataFrame({"date": dates, "item_id": df["item_id"].astype(str)})
    dup = tmp.duplicated().sum()
    if dup:
        errors.append(f"ข้อมูลซ้ำ (สินค้า+วันที่) {int(dup)} แถว")
    for item, g in tmp.groupby("item_id"):
        span = (g["date"].max() - g["date"].min()).days + 1
        if span != g["date"].nunique():
            errors.append(f"{item}: วันที่ไม่ต่อเนื่อง ขาด {span - g['date'].nunique()} วัน")
        if span < min_history:
            errors.append(f"{item}: ประวัติ {span} วัน น้อยกว่าขั้นต่ำ {min_history} วัน")
    return errors


def forecast(model: ForecastModel, sales: pd.DataFrame, horizon: int = 14, min_history: int = 56) -> pd.DataFrame:
    """พยากรณ์ horizon วันถัดจากวันล่าสุด (ทุกสินค้าต้องมีวันล่าสุดตรงกัน)"""
    problems = validate_sales(sales, min_history)
    if problems:
        raise ValueError("ข้อมูลไม่ผ่านการตรวจสอบ: " + "; ".join(problems))
    df = sales.assign(date=pd.to_datetime(sales["date"]), item_id=sales["item_id"].astype(str),
                      sales=pd.to_numeric(sales["sales"]))
    last = df.groupby("item_id")["date"].max()
    if last.nunique() != 1:
        raise ValueError("ทุกสินค้าต้องมีข้อมูลถึงวันล่าสุดเดียวกัน")
    origin = last.iloc[0]
    df = df[df["date"] > origin - pd.Timedelta(days=400)]           # ใช้ประวัติล่าสุดพอสำหรับตัวแปร
    mat, ids, dates = to_matrix(df)
    fr = build_frame(mat, ids, dates, [origin], horizon, min_history, with_target=False)
    return pd.DataFrame({
        "item_id": fr["item_id"], "origin": fr["origin"], "h": fr["h"], "date": fr["target_date"],
        "forecast": np.round(model.predict(fr), 3),
    })
