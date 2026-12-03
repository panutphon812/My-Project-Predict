"""ขั้นที่ 1: เตรียมข้อมูลร้านที่เลือก ตรวจคุณภาพ คัดเลือกสินค้า และบันทึกการแบ่งชุดข้อมูล

รัน:  .venv\\Scripts\\python.exe scripts\\01_prepare_data.py
ผลลัพธ์: data/processed/sales_<store>.parquet, outputs/01_data/*
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forecast.config import CONFIG, OUTPUT_DIR, RAW_DIR  # noqa: E402
from forecast.data import CALENDAR_FILE, SALES_FILE, check_daily_series, file_sha256, get_store_sales  # noqa: E402
from forecast.selection import item_profiles, select_items  # noqa: E402
from forecast.splits import describe_splits  # noqa: E402


def main() -> None:
    cfg = CONFIG
    out = OUTPUT_DIR / "01_data"
    out.mkdir(parents=True, exist_ok=True)

    df = get_store_sales(cfg.store_id, rebuild=True)
    problems = check_daily_series(df)
    print(f"ร้าน {cfg.store_id}: {df['item_id'].nunique()} สินค้า, {df['date'].min().date()} ถึง {df['date'].max().date()}")
    print("ตรวจคุณภาพข้อมูล:", "ผ่าน" if not problems else problems)

    prof = item_profiles(df, cfg)
    prof.to_csv(out / "item_profiles_train.csv", index=False, encoding="utf-8-sig")
    eligible = prof.groupby("dept_id")["eligible"].agg(["sum", "count"]).rename(columns={"sum": "eligible", "count": "total"})
    print("\nจำนวนสินค้าผ่านเกณฑ์ต่อหมวดย่อย (ข้อมูลถึง train_end):")
    print(eligible.to_string())

    sel = select_items(df, cfg)
    sel.to_csv(out / "selected_items.csv", index=False, encoding="utf-8-sig")
    print("\nสินค้าที่เลือก:")
    print(sel[["item_id", "role", "pattern", "recent_mean", "recent_zero_rate"]].round(3).to_string(index=False))

    splits = describe_splits(cfg)
    splits.to_csv(out / "splits.csv", index=False, encoding="utf-8-sig")
    print("\nการแบ่งชุดข้อมูล:")
    print(splits.to_string(index=False))

    manifest = {
        "config": json.loads(cfg.to_json()),
        "source_files": {
            SALES_FILE: file_sha256(RAW_DIR / SALES_FILE),
            CALENDAR_FILE: file_sha256(RAW_DIR / CALENDAR_FILE),
        },
        "data_checks": problems or "passed",
        "main_items": sel.loc[sel["role"] == "main", "item_id"].tolist(),
        "heldout_items": sel.loc[sel["role"] == "heldout", "item_id"].tolist(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nบันทึกผลที่ {out}")


if __name__ == "__main__":
    main()
