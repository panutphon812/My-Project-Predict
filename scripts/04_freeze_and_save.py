"""ขั้นที่ 4: ฝึกโมเดลที่ตรึงค่าไว้ใหม่ด้วยข้อมูลถึง validation_end แล้วบันทึกลง models/

ค่าการฝึกมาจาก outputs/03_tuning/frozen_models.json เท่านั้น (ไม่ปรับอะไรเพิ่ม)
ใช้ข้อมูลถึงสิ้นชุดตรวจสอบ ซึ่งยังอยู่ก่อนชุดทดสอบทั้งหมด จึงไม่รั่วไปชุดทดสอบ
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lightgbm  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

from forecast.config import CONFIG, OUTPUT_DIR, RAW_DIR  # noqa: E402
from forecast.data import SALES_FILE, file_sha256, get_store_sales  # noqa: E402
from forecast.datasets import train_frame  # noqa: E402
from forecast.models import ForecastModel  # noqa: E402
from forecast.predict import save_model  # noqa: E402


def main() -> None:
    cfg = CONFIG
    frozen = json.loads((OUTPUT_DIR / "03_tuning" / "frozen_models.json").read_text(encoding="utf-8"))
    sel = pd.read_csv(OUTPUT_DIR / "01_data" / "selected_items.csv")
    items = sel.loc[sel["role"] == "main", "item_id"].tolist()
    df = get_store_sales(cfg.store_id)
    tr = train_frame(df, items, cfg, end_date=cfg.validation_end)
    assert tr["target_date"].max() <= pd.Timestamp(cfg.validation_end)
    print(f"ตารางฝึกสุดท้าย {len(tr):,} แถว, คำตอบถึง {tr['target_date'].max().date()}")

    for kind, info in frozen["models"].items():
        m = ForecastModel.from_spec(info["spec"])
        t0 = time.perf_counter()
        m.fit(tr)
        meta = {
            "trained_on_targets_until": cfg.validation_end,
            "store": cfg.store_id, "items": items,
            "validation_metrics": info["validation"],
            "deployed": kind == frozen["deployed_model"],
            "fit_seconds": round(time.perf_counter() - t0, 2),
            "data_sha256": file_sha256(RAW_DIR / SALES_FILE),
            "versions": {"lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__, "pandas": pd.__version__},
            "min_history_days": cfg.min_lookback_days, "horizon": cfg.horizon,
        }
        path = save_model(m, meta)
        print(f"บันทึก {kind} -> {path} ({meta['fit_seconds']}s)")


if __name__ == "__main__":
    main()
