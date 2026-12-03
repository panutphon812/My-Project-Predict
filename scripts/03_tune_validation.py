"""ขั้นที่ 3: ทดลองชุดตัวแปรและปรับค่าการฝึกของ LightGBM และ Ridge ด้วยชุดฝึก + ชุดตรวจสอบ

ขั้น A: ทดลองชุดตัวแปร x ช่วงประวัติที่ใช้ฝึก ด้วยค่าการฝึกตั้งต้น
ขั้น B: ค้นหาค่าการฝึกแบบกริดบนชุดตัวแปรที่ดีที่สุดของแต่ละโมเดล
เกณฑ์เลือก: MASE เฉลี่ยบนชุดตรวจสอบ (เทียบข้ามสินค้าได้) ถ้าเท่ากันดู MAE
ผลลัพธ์: outputs/03_tuning/  (ยังไม่แตะชุดทดสอบ)
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from forecast.baselines import predict_baselines  # noqa: E402
from forecast.config import CONFIG, OUTPUT_DIR  # noqa: E402
from forecast.data import get_store_sales  # noqa: E402
from forecast.datasets import eval_frame, train_frame  # noqa: E402
from forecast.metrics import item_scales, summarize  # noqa: E402
from forecast.models import ForecastModel  # noqa: E402

ALL = ["horizon", "lags", "same_weekday", "rolling", "intermittency", "calendar"]
FEATURE_SETS = {
    "all": ALL,
    "no_lags": [g for g in ALL if g != "lags"],
    "no_calendar": [g for g in ALL if g != "calendar"],
    "no_intermittency": [g for g in ALL if g != "intermittency"],
    "core": ["horizon", "same_weekday", "rolling", "calendar"],
}
WINDOWS = {"all_history": None, "last_730d": 730}
DEFAULTS = {
    "lightgbm": {"objective": "tweedie", "tweedie_variance_power": 1.2, "learning_rate": 0.05,
                 "n_estimators": 400, "num_leaves": 31, "min_data_in_leaf": 100,
                 "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1},
    "ridge": {"alpha": 10.0, "target": "none"},
}


# การตัดสินใจเลือกโมเดลสำหรับเว็บแอป (ตัดสินจากชุดตรวจสอบ ก่อนเปิดชุดทดสอบ)
DEPLOYED_MODEL = "lightgbm"
DEPLOYMENT_REASON = (
    "Ridge (log1p) มี MASE ต่ำกว่า LightGBM เล็กน้อย (0.933 vs 0.948) แต่พยากรณ์ต่ำกว่ายอดจริงเฉลี่ย "
    "ประมาณ 30% (bias -0.36 หน่วย/วัน) ซึ่งเสี่ยงทำให้สินค้าขาดเมื่อใช้วางแผนจัดซื้อ "
    "LightGBM มี bias -0.11 และ RMSE ต่ำกว่า จึงเลือก LightGBM เป็นโมเดลหลักของเว็บแอป "
    "ทั้งสองโมเดลยังถูกประเมินบนชุดทดสอบและในการจำลองจัดซื้อตามขอบเขตเดิม"
)


def lgb_grid() -> list[dict]:
    out = []
    objectives = [{"objective": "tweedie", "tweedie_variance_power": 1.1},
                  {"objective": "tweedie", "tweedie_variance_power": 1.3},
                  {"objective": "poisson"}]
    speeds = [{"learning_rate": 0.05, "n_estimators": 300}, {"learning_rate": 0.02, "n_estimators": 800}]
    for obj, leaves, leaf_min, sp in itertools.product(objectives, [15, 63], [50, 300], speeds):
        out.append({**obj, **sp, "num_leaves": leaves, "min_data_in_leaf": leaf_min,
                    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1})
    return out


def ridge_grid() -> list[dict]:
    return [{"alpha": a, "target": t} for a in (0.1, 1.0, 10.0, 100.0, 1000.0) for t in ("none", "log1p")]


def main() -> None:
    cfg = CONFIG
    out = OUTPUT_DIR / "03_tuning"
    out.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(OUTPUT_DIR / "01_data" / "selected_items.csv")
    items = sel.loc[sel["role"] == "main", "item_id"].tolist()
    df = get_store_sales(cfg.store_id)
    scales = item_scales(df[df["item_id"].isin(items)], cfg.train_end)
    tr = train_frame(df, items, cfg)
    va = eval_frame(df, items, cfg, "validation")
    keys = va[["item_id", "origin", "h", "target_date", "y_true"]]

    rows: list[dict] = []

    def run(stage: str, m: ForecastModel, label: str) -> dict:
        t0 = time.perf_counter()
        m.fit(tr)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        p = keys.assign(y_pred=m.predict(va))
        pred_s = time.perf_counter() - t0
        s = summarize(p, scales).iloc[0]
        row = {"stage": stage, "model": m.kind, "label": label, "spec": json.dumps(m.spec()),
               "MAE": s["MAE"], "RMSE": s["RMSE"], "MASE": s["MASE"], "bias": s["bias"],
               "fit_s": fit_s, "predict_s": pred_s}
        rows.append(row)
        print(f"[{stage}] {m.kind:8s} {label:55s} MASE={s['MASE']:.4f} MAE={s['MAE']:.4f} ({fit_s:.1f}s)")
        return row

    # ---- วิธีพื้นฐาน (อ้างอิง) ----
    base = summarize(predict_baselines(va), scales, by=["method"])
    for _, b in base.iterrows():
        rows.append({"stage": "baseline", "model": b["method"], "label": "", "spec": "",
                     "MAE": b["MAE"], "RMSE": b["RMSE"], "MASE": b["MASE"], "bias": b["bias"]})

    # ---- ขั้น A ----
    best_a = {}
    for kind in ("lightgbm", "ridge"):
        cands = []
        for (fs, groups), (wn, w) in itertools.product(FEATURE_SETS.items(), WINDOWS.items()):
            m = ForecastModel(kind, DEFAULTS[kind], groups, w, cfg.seed)
            cands.append((run("A_features", m, f"features={fs}, window={wn}"), groups, w))
        r, groups, w = min(cands, key=lambda c: (round(c[0]["MASE"], 6), c[0]["MAE"]))
        best_a[kind] = (groups, w)
        print(f"  -> {kind}: เลือก {r['label']}")

    # ---- ขั้น B ----
    frozen = {}
    for kind, grid in (("lightgbm", lgb_grid()), ("ridge", ridge_grid())):
        groups, w = best_a[kind]
        cands = []
        for params in grid:
            m = ForecastModel(kind, params, groups, w, cfg.seed)
            label = ", ".join(f"{k}={v}" for k, v in params.items() if k not in ("feature_fraction", "bagging_fraction", "bagging_freq"))
            cands.append(run("B_params", m, label))
        best = min(cands, key=lambda r: (round(r["MASE"], 6), r["MAE"]))
        frozen[kind] = {"spec": json.loads(best["spec"]),
                        "validation": {k: best[k] for k in ("MAE", "RMSE", "MASE", "bias")}}

    res = pd.DataFrame(rows)
    res.to_csv(out / "tuning_results.csv", index=False, encoding="utf-8-sig")
    best_by_mase = min(frozen, key=lambda k: frozen[k]["validation"]["MASE"])
    deployed = DEPLOYED_MODEL
    result = {
        "selection_metric": "validation MASE (tie: MAE) ใช้เลือกค่าการฝึกภายในแต่ละโมเดล",
        "models": frozen,
        "best_by_mase": best_by_mase,
        "deployed_model": deployed,
        "deployment_reason": DEPLOYMENT_REASON,
        "baselines_validation": base.set_index("method")[["MAE", "RMSE", "MASE"]].to_dict(orient="index"),
        "n_trials": int((res["stage"] != "baseline").sum()),
        "note": "ตรึงแล้ว ห้ามแก้หลังเปิดชุดทดสอบ",
    }
    (out / "frozen_models.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nโมเดลที่ตรึง:")
    for k, v in frozen.items():
        print(f"  {k}: {v['spec']}\n     validation {v['validation']}")
    print(f"โมเดลที่ใช้ในเว็บแอป: {deployed}")


if __name__ == "__main__":
    main()
