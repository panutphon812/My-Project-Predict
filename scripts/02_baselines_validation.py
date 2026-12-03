"""ขั้นที่ 2: ประเมินวิธีพื้นฐานบนชุดตรวจสอบ และทดลองฝึกโมเดล LightGBM เบื้องต้น

ใช้เฉพาะชุดฝึกและชุดตรวจสอบ (ยังไม่เปิดชุดทดสอบ)
รัน:  .venv\\Scripts\\python.exe scripts\\02_baselines_validation.py
ผลลัพธ์: outputs/02_validation/*
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from forecast.baselines import predict_baselines  # noqa: E402
from forecast.config import CONFIG, OUTPUT_DIR  # noqa: E402
from forecast.data import get_store_sales  # noqa: E402
from forecast.datasets import eval_frame, train_frame  # noqa: E402
from forecast.features import FEATURE_COLUMNS  # noqa: E402
from forecast.metrics import item_scales, summarize  # noqa: E402

PRELIM_PARAMS = {
    "objective": "tweedie", "tweedie_variance_power": 1.2,
    "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 100,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
    "n_estimators": 400, "verbose": -1,
}


def main() -> None:
    cfg = CONFIG
    out = OUTPUT_DIR / "02_validation"
    out.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(OUTPUT_DIR / "01_data" / "selected_items.csv")
    main_items = sel.loc[sel["role"] == "main", "item_id"].tolist()
    item_info = sel.set_index("item_id")[["dept_id", "cat_id", "pattern"]]

    df = get_store_sales(cfg.store_id)
    scales = item_scales(df[df["item_id"].isin(main_items)], cfg.train_end)

    t0 = time.perf_counter()
    tr = train_frame(df, main_items, cfg)
    va = eval_frame(df, main_items, cfg, "validation")
    print(f"ตารางฝึก {len(tr):,} แถว (คำตอบถึง {tr['target_date'].max().date()}), "
          f"ตรวจสอบ {len(va):,} แถว ({va['target_date'].min().date()} ถึง {va['target_date'].max().date()}) "
          f"[{time.perf_counter() - t0:.1f}s]")
    assert tr["target_date"].max() <= pd.Timestamp(cfg.train_end)

    preds = [predict_baselines(va)]

    t0 = time.perf_counter()
    model = lgb.LGBMRegressor(random_state=cfg.seed, **PRELIM_PARAMS)
    model.fit(tr[FEATURE_COLUMNS], tr["y_true"])
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    p = va[["item_id", "origin", "h", "target_date", "y_true"]].copy()
    p["method"] = "lightgbm_prelim"
    p["y_pred"] = np.clip(model.predict(va[FEATURE_COLUMNS]), 0, None)
    pred_s = time.perf_counter() - t0
    preds.append(p)
    print(f"LightGBM เบื้องต้น: ฝึก {fit_s:.1f}s, ทำนาย {pred_s:.2f}s")

    pred = pd.concat(preds, ignore_index=True).join(item_info, on="item_id")
    pred.to_csv(out / "validation_predictions.csv", index=False)

    overall = summarize(pred, scales, by=["method"]).sort_values("MAE")
    by_item = summarize(pred, scales, by=["method", "item_id"])
    by_dept = summarize(pred, scales, by=["method", "cat_id", "dept_id"])
    by_h = summarize(pred, scales, by=["method", "h"])
    overall.to_csv(out / "metrics_overall.csv", index=False)
    by_item.to_csv(out / "metrics_by_item.csv", index=False)
    by_dept.to_csv(out / "metrics_by_dept.csv", index=False)
    by_h.to_csv(out / "metrics_by_horizon.csv", index=False)

    imp = pd.Series(model.booster_.feature_importance("gain"), index=FEATURE_COLUMNS).sort_values(ascending=False)
    imp.rename("gain").to_csv(out / "lightgbm_prelim_importance.csv")

    print("\nผลรวมชุดตรวจสอบ (14 สินค้า x 25 จุดเริ่ม x 14 วัน):")
    print(overall.round(3).to_string(index=False))
    print("\nMAE ตามระยะพยากรณ์:")
    print(by_h.pivot(index="h", columns="method", values="MAE").round(3).to_string())
    print("\nMAE ตามหมวดย่อย:")
    print(by_dept.pivot(index="dept_id", columns="method", values="MAE").round(3).to_string())
    print("\nตัวแปรสำคัญ 8 อันดับแรก:", ", ".join(imp.index[:8]))

    (out / "run_info.json").write_text(json.dumps({
        "train_rows": len(tr), "validation_rows": len(va),
        "lightgbm_prelim_params": PRELIM_PARAMS, "fit_seconds": fit_s, "predict_seconds": pred_s,
        "note": "ผลเบื้องต้นเพื่อตรวจกระบวนการ ยังไม่ปรับค่าการฝึก และยังไม่ใช้ชุดทดสอบ",
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
