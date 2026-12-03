"""ขั้นที่ 8: เปรียบเทียบแผนจัดซื้อบนช่วงทดสอบ (1 ม.ค. - 22 พ.ค. 2559) ด้วยค่าที่ตรึงไว้

วิธีที่เทียบ (ใช้ยอดขาย สต็อกเริ่มต้น ความจุ และผู้จำหน่ายเดียวกันทุกวิธี):
  - LightGBM + MILP  (โมเดลหลักของเว็บแอป)
  - Ridge + MILP
  - สั่งทุก 7 วัน (วิธีพื้นฐาน)
  - พยากรณ์สมบูรณ์ + MILP (ขอบเขตอ้างอิง ใช้ยอดอนาคตจริง ใช้ไม่ได้ในทางปฏิบัติ)
ผลลัพธ์: outputs/08_purchase_test/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from forecast.config import CONFIG, OUTPUT_DIR  # noqa: E402
from forecast.data import get_store_sales  # noqa: E402
from forecast.predict import load_model  # noqa: E402
from purchase.experiment import (demand_table, history_table, model_forecasts, oracle_forecasts,  # noqa: E402
                                 run_many, with_initial_stock)
from purchase.scenario import Scenario  # noqa: E402

plt.rcParams["font.family"] = "Tahoma"
plt.rcParams["axes.unicode_minus"] = False

PERIOD_START, PERIOD_END = "2016-01-01", "2016-05-22"
POLICIES = ["lightgbm", "ridge", "periodic", "oracle"]
LABEL = {"lightgbm": "LightGBM + MILP", "ridge": "Ridge + MILP", "periodic": "สั่งทุก 7 วัน",
         "oracle": "พยากรณ์สมบูรณ์ (อ้างอิง)"}
SCEN = ["ปกติ", "พื้นที่เก็บจำกัด", "ค่าขนส่งสูง"]
COST_TH = {"cost_purchase": "ค่าซื้อ", "cost_shipping": "ค่าขนส่ง", "cost_holding": "ค่าเก็บรักษา",
           "cost_shortage": "ค่าเสียโอกาส"}


def md_table(df: pd.DataFrame) -> str:
    def f(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:,.2f}" if abs(v) < 100 else f"{v:,.0f}"
        return str(v)
    return ("| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n" +
            "\n".join("| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)))


def main() -> None:
    cfg = CONFIG
    vdir = OUTPUT_DIR / "07_purchase_validation"
    out = OUTPUT_DIR / "08_purchase_test"
    out.mkdir(parents=True, exist_ok=True)
    chosen = json.loads((vdir / "frozen_policy.json").read_text(encoding="utf-8"))["chosen_k"]
    scenarios = [Scenario.load(vdir / f"scenario_{n}.json") for n in SCEN]
    items = scenarios[0].item_ids
    df = get_store_sales(cfg.store_id)

    origins = pd.date_range(PERIOD_START, PERIOD_END, freq="D")
    forecasts = {k: model_forecasts(load_model(k)[0], df, items, origins) for k in ("lightgbm", "ridge")}
    forecasts["oracle"] = oracle_forecasts(df, items, origins)
    demand = demand_table(df, items, PERIOD_START, PERIOD_END)
    history = history_table(df, items, PERIOD_END)

    jobs = []
    for sc in scenarios:
        sc0 = with_initial_stock(sc, df, cfg.validation_end)
        jobs += [({"policy": p, "k": chosen[f"{sc.name}|{p}"]}, sc0) for p in POLICIES]
    t0 = time.perf_counter()
    results = run_many(jobs, demand, history, forecasts)
    print(f"รัน {len(jobs)} การจำลอง {len(demand)} วัน ใช้เวลา {time.perf_counter() - t0:.0f} วินาที")

    summ = pd.DataFrame([r["summary"] for r in results])
    summ.to_csv(out / "test_summary.csv", index=False, encoding="utf-8-sig")
    pd.concat([r["daily"] for r in results]).to_csv(out / "test_daily.csv", index=False, encoding="utf-8-sig")
    pd.concat([r["orders"] for r in results]).to_csv(out / "test_orders.csv", index=False, encoding="utf-8-sig")

    # ---------- กราฟต้นทุน ----------
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
    for ax, name in zip(axes, SCEN):
        s = summ[summ["scenario"] == name].set_index("policy").loc[POLICIES]
        bottom = np.zeros(len(s))
        for (col, th), c in zip(COST_TH.items(), colors):
            ax.bar(range(len(s)), s[col] / 1000, bottom=bottom, color=c, label=th)
            bottom += s[col].to_numpy() / 1000
        ax.set_xticks(range(len(s)), [LABEL[p].replace(" + ", "\n+ ").replace(" (", "\n(") for p in POLICIES],
                      fontsize=7)
        ax.set_title(f"สถานการณ์{name}")
    axes[0].set_ylabel("ต้นทุนรวม (พันบาท)"); axes[0].legend(fontsize=8)
    fig.suptitle(f"องค์ประกอบต้นทุนรวม ช่วงทดสอบ {PERIOD_START} ถึง {PERIOD_END}")
    fig.tight_layout(); fig.savefig(out / "fig_cost_breakdown.png", dpi=150); plt.close(fig)

    # ---------- กราฟสต็อกรวมรายวัน (สถานการณ์ปกติ) ----------
    daily = pd.concat([r["daily"] for r in results])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
    for ax, name in zip(axes, SCEN):
        d = daily[daily["scenario"] == name]
        for p, c in zip(POLICIES, ["#1f77b4", "#ff7f0e", "#2ca02c", "#7f7f7f"]):
            s = d[d["policy"] == p].groupby("date")["end_space"].sum()
            ax.plot(s.index, s.values, lw=1, color=c, label=LABEL[p])
        ax.axhline(100, color="k", ls="--", lw=0.8)
        ax.set(title=f"สถานการณ์{name}", ylabel="พื้นที่ที่ใช้ปลายวัน (% ความจุ)")
        ax.tick_params(axis="x", rotation=30, labelsize=7)
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "fig_space_used.png", dpi=150); plt.close(fig)

    # ---------- สรุป ----------
    rows = []
    for name in SCEN:
        s = summ[summ["scenario"] == name].set_index("policy")
        base = s.loc["periodic", "total_cost"]
        for p in POLICIES:
            r = s.loc[p]
            rows.append({"สถานการณ์": name, "วิธี": LABEL[p], "k": r["k"], "ต้นทุนรวม": r["total_cost"],
                         "เทียบรอบ 7 วัน (%)": 100 * (r["total_cost"] / base - 1),
                         "ค่าซื้อ": r["cost_purchase"], "ค่าขนส่ง": r["cost_shipping"],
                         "ค่าเก็บ": r["cost_holding"], "ค่าเสียโอกาส": r["cost_shortage"],
                         "หน่วยขาด": int(r["short_units"]), "ขาด (%)": r["short_pct"],
                         "สต็อกเฉลี่ย (หน่วย)": r["avg_stock_units"], "จำนวนคำสั่งซื้อ": int(r["order_count"]),
                         "สต็อกปลายช่วง": int(r["end_stock_units"]), "ระหว่างขนส่งปลายช่วง": int(r["end_inbound_units"]),
                         "พื้นที่สูงสุด (%)": r["max_space_used_pct"], "เวลาวางแผน (วินาที)": r["decide_seconds"]})
    table = pd.DataFrame(rows)
    table.to_csv(out / "test_table_th.csv", index=False, encoding="utf-8-sig")
    main_cols = ["สถานการณ์", "วิธี", "k", "ต้นทุนรวม", "เทียบรอบ 7 วัน (%)", "หน่วยขาด", "ขาด (%)",
                 "สต็อกเฉลี่ย (หน่วย)", "จำนวนคำสั่งซื้อ"]
    cost_cols = ["สถานการณ์", "วิธี", "ค่าซื้อ", "ค่าขนส่ง", "ค่าเก็บ", "ค่าเสียโอกาส", "ต้นทุนรวม"]
    end_cols = ["สถานการณ์", "วิธี", "สต็อกปลายช่วง", "ระหว่างขนส่งปลายช่วง", "พื้นที่สูงสุด (%)", "เวลาวางแผน (วินาที)"]
    report = f"""# ผลเปรียบเทียบแผนจัดซื้อ ช่วงทดสอบ

ช่วง {PERIOD_START} ถึง {PERIOD_END} ({len(demand)} วัน), 14 สินค้า, ผู้จำหน่ายจำลอง 3 แห่ง
ยอดขายจริงรวม {int(demand.to_numpy().sum()):,} หน่วย ใช้เป็นความต้องการ ทุกวิธีทราบยอดจริงเมื่อจบวันเท่านั้น
ค่า k (ค่าเผื่อ) ตรึงจากช่วงตรวจสอบ ก.ค.-ธ.ค. 2558

## ภาพรวม
{md_table(table[main_cols])}

## องค์ประกอบต้นทุน (บาท)
{md_table(table[cost_cols])}

## สถานะปลายช่วงและการตรวจเงื่อนไข
{md_table(table[end_cols])}
"""
    (out / "summary.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
