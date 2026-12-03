"""ขั้นที่ 5: วิเคราะห์ข้อผิดพลาดบนชุดตรวจสอบ (ก่อนเปิดชุดทดสอบ)

ฝึกโมเดลตามค่าที่ตรึงไว้ด้วยชุดฝึก (ถึง train_end) เหมือนตอนปรับค่า แล้ววิเคราะห์ผลบนชุดตรวจสอบ
แยกตามสินค้า หมวด ระยะพยากรณ์ วันในสัปดาห์ และวันเทศกาล พร้อมกราฟ
ผลลัพธ์: outputs/05_error_analysis/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from forecast.baselines import predict_baselines  # noqa: E402
from forecast.config import CONFIG, OUTPUT_DIR, RAW_DIR  # noqa: E402
from forecast.data import get_store_sales  # noqa: E402
from forecast.datasets import eval_frame, train_frame  # noqa: E402
from forecast.metrics import item_scales, summarize  # noqa: E402
from forecast.models import ForecastModel  # noqa: E402

plt.rcParams["font.family"] = "Tahoma"
plt.rcParams["axes.unicode_minus"] = False

LABELS = {"lightgbm": "LightGBM", "ridge": "Ridge", "moving_avg_28": "ค่าเฉลี่ย 28 วัน",
          "weekday_avg_4": "เฉลี่ยวันเดียวกัน 4 สัปดาห์", "seasonal_naive": "วันเดียวกันสัปดาห์ก่อน"}
COLORS = {"lightgbm": "#1f77b4", "ridge": "#ff7f0e", "moving_avg_28": "#2ca02c",
          "weekday_avg_4": "#9467bd", "seasonal_naive": "#7f7f7f"}
WEEKDAY_TH = ["จันทร์", "อังคาร", "พุธ", "พฤหัส", "ศุกร์", "เสาร์", "อาทิตย์"]


def md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    def fmt(v) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "-"
        if isinstance(v, (bool, np.bool_)):
            return "ใช่" if v else "ไม่"
        if isinstance(v, (int, np.integer)) or (isinstance(v, (float, np.floating)) and float(v).is_integer()
                                                 and abs(v) >= 1 and floatfmt != ".2f"):
            return str(int(v))
        if isinstance(v, (float, np.floating)):
            return format(v, floatfmt)
        return str(v)

    for row in df.itertuples(index=False):
        cells = [fmt(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    cfg = CONFIG
    out = OUTPUT_DIR / "05_error_analysis"
    out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((OUTPUT_DIR / "03_tuning" / "frozen_models.json").read_text(encoding="utf-8"))
    sel = pd.read_csv(OUTPUT_DIR / "01_data" / "selected_items.csv")
    items = sel.loc[sel["role"] == "main", "item_id"].tolist()
    info = sel.set_index("item_id")[["dept_id", "cat_id", "pattern", "recent_mean", "recent_zero_rate"]]

    df = get_store_sales(cfg.store_id)
    scales = item_scales(df[df["item_id"].isin(items)], cfg.train_end)
    tr = train_frame(df, items, cfg)
    va = eval_frame(df, items, cfg, "validation")
    keys = va[["item_id", "origin", "h", "target_date", "y_true"]]

    parts = [predict_baselines(va)]
    models = {}
    for kind, m_info in frozen["models"].items():
        m = ForecastModel.from_spec(m_info["spec"]).fit(tr)
        models[kind] = m
        parts.append(keys.assign(method=kind, y_pred=m.predict(va)))
    pred = pd.concat(parts, ignore_index=True).join(info, on="item_id")
    pred["weekday"] = pred["target_date"].dt.day_of_week
    cal = pd.read_csv(RAW_DIR / "calendar.csv", usecols=["date", "event_name_1"], parse_dates=["date"])
    pred = pred.merge(cal.rename(columns={"date": "target_date"}), on="target_date", how="left")
    pred.to_csv(out / "validation_predictions.csv", index=False)
    methods = ["lightgbm", "ridge", "moving_avg_28", "weekday_avg_4", "seasonal_naive"]

    # ---------- ตาราง ----------
    overall = summarize(pred, scales, by=["method"]).set_index("method").loc[methods].reset_index()
    by_item = summarize(pred, scales, by=["method", "item_id"])
    by_dept = summarize(pred, scales, by=["method", "dept_id"])
    by_h = summarize(pred, scales, by=["method", "h"])
    by_wd = summarize(pred, scales, by=["method", "weekday"])
    by_pattern = summarize(pred, scales, by=["method", "pattern"])
    pred["is_event"] = pred["event_name_1"].notna()
    by_event = summarize(pred, scales, by=["method", "is_event"])
    for name, t in [("overall", overall), ("by_item", by_item), ("by_dept", by_dept), ("by_horizon", by_h),
                    ("by_weekday", by_wd), ("by_pattern", by_pattern), ("by_event", by_event)]:
        t.to_csv(out / f"metrics_{name}.csv", index=False, encoding="utf-8-sig")

    def pivot(t: pd.DataFrame, idx: str, val: str) -> pd.DataFrame:
        p = t.pivot(index=idx, columns="method", values=val)[methods]
        return p.rename(columns=LABELS)

    item_tbl = pivot(by_item, "item_id", "MASE").join(info[["pattern", "recent_mean", "recent_zero_rate"]])
    item_tbl["LightGBM ดีกว่าค่าเฉลี่ย 28 วัน"] = item_tbl["LightGBM"] < item_tbl["ค่าเฉลี่ย 28 วัน"]
    item_tbl = item_tbl.reset_index()

    # วันที่ผิดพลาดมากที่สุดของ LightGBM (รวมทุกสินค้า)
    lg = pred[pred["method"] == "lightgbm"].copy()
    lg["abs_err"] = (lg["y_pred"] - lg["y_true"]).abs()
    worst_days = (lg.groupby("target_date").agg(MAE=("abs_err", "mean"), actual_total=("y_true", "sum"),
                                                 pred_total=("y_pred", "sum"), event=("event_name_1", "first"))
                  .sort_values("MAE", ascending=False).head(8).reset_index())
    worst_days["target_date"] = worst_days["target_date"].dt.date

    imp = pd.Series(models["lightgbm"].estimator.booster_.feature_importance("gain"),
                    index=models["lightgbm"].features)
    imp = (imp / imp.sum() * 100).sort_values(ascending=False)
    imp.rename("gain_%").to_csv(out / "lightgbm_importance.csv", encoding="utf-8-sig")
    ridge_pipe = models["ridge"].estimator.regressor_
    coefs = pd.Series(ridge_pipe[-1].coef_, index=models["ridge"].features).sort_values(key=np.abs, ascending=False)
    coefs.rename("coef_standardized_log1p").to_csv(out / "ridge_coefficients.csv", encoding="utf-8-sig")

    # ---------- กราฟ ----------
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m in methods:
        s = by_h[by_h["method"] == m]
        ax.plot(s["h"], s["MAE"], marker="o", label=LABELS[m], color=COLORS[m])
    ax.set(xlabel="ระยะพยากรณ์ (วันข้างหน้า)", ylabel="MAE (หน่วย/วัน)", title="ความคลาดเคลื่อนตามระยะพยากรณ์ (ชุดตรวจสอบ)")
    ax.set_xticks(range(1, 15)); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_mae_by_horizon.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    dp = pivot(by_dept, "dept_id", "MASE")
    dp.plot.bar(ax=ax, color=[COLORS[m] for m in methods], width=0.8)
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set(xlabel="หมวดย่อย", ylabel="MASE", title="MASE รายหมวดย่อย (ต่ำกว่า 1 = ดีกว่าวิธีวันเดียวกันสัปดาห์ก่อนในช่วงฝึก)")
    ax.legend(fontsize=8); ax.tick_params(axis="x", rotation=0, labelsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_mase_by_dept.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    wd = pivot(by_wd, "weekday", "bias")
    wd.index = WEEKDAY_TH
    wd[["LightGBM", "Ridge", "ค่าเฉลี่ย 28 วัน"]].plot.bar(ax=ax, color=[COLORS[m] for m in ["lightgbm", "ridge", "moving_avg_28"]])
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="วันในสัปดาห์ของวันเป้าหมาย", ylabel="bias (พยากรณ์ - จริง)", title="ความเอนเอียงตามวันในสัปดาห์")
    ax.tick_params(axis="x", rotation=0); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_bias_by_weekday.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in ["lightgbm", "moving_avg_28"]:
        s = by_item[by_item["method"] == m].join(info, on="item_id")
        ax.scatter(s["recent_zero_rate"], s["MASE"], label=LABELS[m], color=COLORS[m])
    ax.set(xlabel="สัดส่วนวันที่ขายไม่ได้ (ปีสุดท้ายของช่วงฝึก)", ylabel="MASE", title="ความยากของสินค้าเทียบกับความถี่การขาย")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(out / "fig_mase_vs_zero_rate.png", dpi=150); plt.close(fig)

    # พยากรณ์ต่อเนื่อง: ใช้จุดเริ่มทุก 14 วัน -> ครอบคลุมทุกวันไม่ซ้ำ
    origins = sorted(pred["origin"].unique())[::2]
    show = [sel[(sel["role"] == "main") & (sel["pattern"] == p)].iloc[0]["item_id"] for p in ("regular", "intermittent")]
    fig, axes = plt.subplots(len(show), 1, figsize=(11, 6.5), sharex=True)
    for ax, item in zip(axes, show):
        s = pred[(pred["item_id"] == item) & pred["origin"].isin(origins)]
        act = s[s["method"] == "lightgbm"].sort_values("target_date")
        ax.plot(act["target_date"], act["y_true"], color="k", lw=1, label="ยอดขายจริง")
        for m in ["lightgbm", "ridge", "moving_avg_28"]:
            q = s[s["method"] == m].sort_values("target_date")
            ax.plot(q["target_date"], q["y_pred"], color=COLORS[m], lw=1.3, label=LABELS[m])
        for o in origins:
            ax.axvline(o, color="grey", lw=0.4, ls=":")
        ax.set(title=f"{item} ({info.loc[item, 'pattern']})", ylabel="หน่วย/วัน")
    axes[0].legend(fontsize=8, ncol=4)
    fig.suptitle("ผลพยากรณ์ 14 วันเทียบยอดจริง (เส้นประ = จุดเริ่มพยากรณ์)")
    fig.tight_layout(); fig.savefig(out / "fig_forecast_examples.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    imp.head(15)[::-1].plot.barh(ax=ax, color=COLORS["lightgbm"])
    ax.set(xlabel="สัดส่วนความสำคัญ (gain, %)", title="ตัวแปรสำคัญของ LightGBM 15 อันดับแรก")
    fig.tight_layout(); fig.savefig(out / "fig_lightgbm_importance.png", dpi=150); plt.close(fig)

    # ---------- สรุป ----------
    ov = overall[["method", "MAE", "RMSE", "MASE", "bias", "WAPE_%"]].copy()
    ov["method"] = ov["method"].map(LABELS)
    mean_y = pred.loc[pred["method"] == "lightgbm", "y_true"].mean()
    hp = pivot(by_h, "h", "MAE").reset_index()
    pat = pivot(by_pattern, "pattern", "MASE").reset_index()
    ev = pivot(by_event, "is_event", "MAE").reset_index().replace({True: "วันเทศกาล", False: "วันปกติ"})
    n_better = int(item_tbl["LightGBM ดีกว่าค่าเฉลี่ย 28 วัน"].sum())
    report = f"""# วิเคราะห์ข้อผิดพลาดบนชุดตรวจสอบ

ช่วงวันคำตอบ {va['target_date'].min().date()} ถึง {va['target_date'].max().date()},
{len(items)} สินค้า x {va['origin'].nunique()} จุดเริ่ม x 14 วัน = {len(va):,} ค่าพยากรณ์ต่อวิธี
ยอดขายจริงเฉลี่ย {mean_y:.3f} หน่วย/วัน โมเดลฝึกด้วยข้อมูลถึง {cfg.train_end} ตามค่าที่ตรึงไว้

## ภาพรวม
{md_table(ov)}

## MAE ตามระยะพยากรณ์
{md_table(hp)}

## MASE ตามรูปแบบสินค้า
{md_table(pat)}

## MASE รายสินค้า
LightGBM ดีกว่าค่าเฉลี่ย 28 วันใน {n_better} จาก {len(item_tbl)} สินค้า

{md_table(item_tbl)}

## วันเทศกาลเทียบวันปกติ (MAE)
{md_table(ev)}

## 8 วันที่ LightGBM ผิดพลาดมากที่สุด (เฉลี่ยทุกสินค้า)
{md_table(worst_days)}

## ตัวแปรสำคัญของ LightGBM (gain %)
{md_table(imp.head(10).round(2).rename('gain_%').reset_index().rename(columns={'index': 'feature'}), '.2f')}

## สัมประสิทธิ์ Ridge ที่มีขนาดใหญ่ที่สุด (ตัวแปรปรับมาตรฐาน, เป้าหมาย log1p)
{md_table(coefs.head(10).round(4).rename('coef').reset_index().rename(columns={'index': 'feature'}), '.4f')}
"""
    (out / "summary.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
