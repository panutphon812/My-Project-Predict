"""ขั้นที่ 7: ตั้งค่าการทดลองจัดซื้อจากช่วงตรวจสอบ (ก.ค.-ธ.ค. 2558) แล้วตรึงไว้ก่อนช่วงทดสอบ

- สร้างสถานการณ์จำลอง 3 แบบ (ปกติ / พื้นที่เก็บจำกัด / ค่าขนส่งสูง) และบันทึกเป็น JSON
- เลือกค่าเผื่อ safety_k ของแต่ละวิธีในแต่ละสถานการณ์ ด้วยต้นทุนรวมต่ำสุดบนช่วงตรวจสอบ
  ผลพยากรณ์ช่วงนี้มาจากโมเดลที่ฝึกถึง train_end (ค่าที่ตรึงไว้) จึงไม่ใช้ข้อมูลช่วงทดสอบ
ผลลัพธ์: outputs/07_purchase_validation/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from forecast.config import CONFIG, OUTPUT_DIR  # noqa: E402
from forecast.data import get_store_sales  # noqa: E402
from forecast.datasets import train_frame  # noqa: E402
from forecast.models import ForecastModel  # noqa: E402
from purchase.experiment import (demand_table, history_table, model_forecasts, oracle_forecasts,  # noqa: E402
                                 run_many, with_initial_stock)
from purchase.scenario import check_scenario, default_scenario, research_scenarios  # noqa: E402

PERIOD_START, PERIOD_END = "2015-07-01", "2015-12-31"
K_GRID = {"lightgbm": [0.0, 0.5, 1.0], "ridge": [0.0, 0.5, 1.0], "periodic": [0.0, 0.5, 1.0, 1.5], "oracle": [0.0]}


def main() -> None:
    cfg = CONFIG
    out = OUTPUT_DIR / "07_purchase_validation"
    out.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(OUTPUT_DIR / "01_data" / "selected_items.csv")
    main_sel = sel[sel["role"] == "main"]
    items = main_sel["item_id"].tolist()
    df = get_store_sales(cfg.store_id)

    base = default_scenario(main_sel, df, cfg.train_end, seed=cfg.seed)
    scenarios = research_scenarios(base)
    for sc in scenarios:
        problems = check_scenario(sc)
        assert not problems, problems
        sc.save(out / f"scenario_{sc.name}.json")
    print(f"ความจุปกติ {base.capacity:g} หน่วยพื้นที่, จำกัด {scenarios[1].capacity:g}")

    frozen = json.loads((OUTPUT_DIR / "03_tuning" / "frozen_models.json").read_text(encoding="utf-8"))
    tr = train_frame(df, items, cfg)                                  # คำตอบถึง train_end
    origins = pd.date_range(PERIOD_START, PERIOD_END, freq="D")
    forecasts = {k: model_forecasts(ForecastModel.from_spec(v["spec"]).fit(tr), df, items, origins)
                 for k, v in frozen["models"].items()}
    forecasts["oracle"] = oracle_forecasts(df, items, origins)
    demand = demand_table(df, items, PERIOD_START, PERIOD_END)
    history = history_table(df, items, PERIOD_END)

    jobs = []
    for sc in scenarios:
        sc0 = with_initial_stock(sc, df, cfg.train_end)
        for pol, ks in K_GRID.items():
            jobs += [({"policy": pol, "k": k}, sc0) for k in ks]
    t0 = time.perf_counter()
    results = run_many(jobs, demand, history, forecasts)
    print(f"รัน {len(jobs)} การจำลอง ใช้เวลา {time.perf_counter() - t0:.0f} วินาที")

    grid = pd.DataFrame([r["summary"] for r in results])
    grid.to_csv(out / "validation_grid.csv", index=False, encoding="utf-8-sig")
    best = grid.loc[grid.groupby(["scenario", "policy"])["total_cost"].idxmin()]
    chosen = {f"{r.scenario}|{r.policy}": float(r.k) for r in best.itertuples()}
    (out / "frozen_policy.json").write_text(json.dumps({
        "selection": "safety_k ที่ให้ต้นทุนรวมต่ำสุดบนช่วงตรวจสอบ แยกตามสถานการณ์และวิธี",
        "period": [PERIOD_START, PERIOD_END], "k_grid": K_GRID, "chosen_k": chosen,
        "note": "ตรึงก่อนจำลองช่วงทดสอบ",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    cols = ["scenario", "policy", "k", "total_cost", "cost_purchase", "cost_shipping", "cost_holding",
            "cost_shortage", "short_pct", "avg_stock_units", "order_count", "planner_failures"]
    print(grid[cols].sort_values(["scenario", "policy", "k"]).to_string(index=False))
    print("\nค่า k ที่เลือก:", chosen)


if __name__ == "__main__":
    main()
