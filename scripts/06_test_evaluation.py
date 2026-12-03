"""ขั้นที่ 6: ประเมินโมเดลที่ตรึงไว้บนชุดทดสอบสุดท้าย และกับสินค้าที่กันไว้ (ไม่ฝึกใหม่)

ใช้โมเดลจาก models/ ตามที่บันทึกในขั้นที่ 4 (ฝึกด้วยข้อมูลถึง validation_end) ห้ามปรับค่าใดๆ หลังรันสคริปต์นี้
บันทึกค่า hash ของโมเดลและไฟล์ตรึงค่า เพื่อยืนยันว่าประเมินด้วยโมเดลที่ตรึงก่อนเปิดชุดทดสอบ
ผลลัพธ์: outputs/06_test/
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from forecast.baselines import predict_baselines  # noqa: E402
from forecast.config import CONFIG, OUTPUT_DIR, RAW_DIR  # noqa: E402
from forecast.data import file_sha256, get_store_sales  # noqa: E402
from forecast.datasets import eval_frame  # noqa: E402
from forecast.metrics import item_scales, summarize  # noqa: E402
from forecast.predict import MODEL_DIR, load_model  # noqa: E402

plt.rcParams["font.family"] = "Tahoma"
plt.rcParams["axes.unicode_minus"] = False

METHODS = ["lightgbm", "ridge", "moving_avg_28", "weekday_avg_4", "seasonal_naive"]
LABELS = {"lightgbm": "LightGBM", "ridge": "Ridge", "moving_avg_28": "ค่าเฉลี่ย 28 วัน",
          "weekday_avg_4": "เฉลี่ยวันเดียวกัน 4 สัปดาห์", "seasonal_naive": "วันเดียวกันสัปดาห์ก่อน"}
COLORS = {"lightgbm": "#1f77b4", "ridge": "#ff7f0e", "moving_avg_28": "#2ca02c",
          "weekday_avg_4": "#9467bd", "seasonal_naive": "#7f7f7f"}


def md_table(df: pd.DataFrame, nd: int = 3) -> str:
    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return "ใช่" if v else "ไม่"
        if isinstance(v, (int, np.integer)):
            return str(v)
        if isinstance(v, (float, np.floating)):
            return "-" if np.isnan(v) else (str(int(v)) if float(v).is_integer() and abs(v) >= 1 else f"{v:.{nd}f}")
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join("| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False))


def predict_all(df: pd.DataFrame, items: list[str], models: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    te = eval_frame(df, items, CONFIG, "test")
    keys = te[["item_id", "origin", "h", "target_date", "y_true"]]
    parts = [predict_baselines(te)] + [keys.assign(method=k, y_pred=m.predict(te)) for k, m in models.items()]
    return te, pd.concat(parts, ignore_index=True)


def pivot(t: pd.DataFrame, idx: str, val: str) -> pd.DataFrame:
    return t.pivot(index=idx, columns="method", values=val)[METHODS].rename(columns=LABELS)


def main() -> None:
    cfg = CONFIG
    out = OUTPUT_DIR / "06_test"
    out.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(OUTPUT_DIR / "01_data" / "selected_items.csv")
    info = sel.set_index("item_id")[["dept_id", "cat_id", "role", "pattern", "recent_mean", "recent_zero_rate"]]
    main_items = sel.loc[sel["role"] == "main", "item_id"].tolist()
    held_items = sel.loc[sel["role"] == "heldout", "item_id"].tolist()
    frozen_path = OUTPUT_DIR / "03_tuning" / "frozen_models.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))

    models, metas = {}, {}
    for kind in ("lightgbm", "ridge"):
        models[kind], metas[kind] = load_model(kind)
        assert models[kind].spec() == frozen["models"][kind]["spec"], f"{kind} ไม่ตรงกับค่าที่ตรึงไว้"
        assert metas[kind]["trained_on_targets_until"] == cfg.validation_end
        assert not set(held_items) & set(metas[kind]["items"]), "สินค้ากันไว้ต้องไม่อยู่ในข้อมูลฝึก"

    df = get_store_sales(cfg.store_id)
    scales = item_scales(df[df["item_id"].isin(main_items + held_items)], cfg.train_end)

    te, pred = predict_all(df, main_items, models)
    te_h, pred_h = predict_all(df, held_items, models)
    assert te["target_date"].min() > pd.Timestamp(cfg.validation_end)
    pred = pred.join(info, on="item_id")
    pred_h = pred_h.join(info, on="item_id")
    pred.to_csv(out / "test_predictions_main.csv", index=False)
    pred_h.to_csv(out / "test_predictions_heldout.csv", index=False)

    # ---------- ตาราง ----------
    overall = summarize(pred, scales, by=["method"]).set_index("method").loc[METHODS].reset_index()
    overall_h = summarize(pred_h, scales, by=["method"]).set_index("method").loc[METHODS].reset_index()
    by_item = summarize(pred, scales, by=["method", "item_id"])
    by_dept = summarize(pred, scales, by=["method", "dept_id"])
    by_cat = summarize(pred, scales, by=["method", "cat_id"])
    by_h = summarize(pred, scales, by=["method", "h"])
    by_item_h = summarize(pred_h, scales, by=["method", "item_id"])
    for name, t in [("overall_main", overall), ("overall_heldout", overall_h), ("by_item", by_item),
                    ("by_dept", by_dept), ("by_cat", by_cat), ("by_horizon", by_h), ("heldout_by_item", by_item_h)]:
        t.to_csv(out / f"metrics_{name}.csv", index=False, encoding="utf-8-sig")

    # เทียบชุดตรวจสอบ (โมเดลฝึกถึง train_end) กับชุดทดสอบ (โมเดลฝึกถึง validation_end)
    val = frozen["models"]
    val_base = frozen["baselines_validation"]
    cmp_rows = []
    for m in METHODS:
        v = val[m]["validation"] if m in val else val_base[m]
        t = overall.set_index("method").loc[m]
        cmp_rows.append({"วิธี": LABELS[m], "MAE ตรวจสอบ": v["MAE"], "MAE ทดสอบ": t["MAE"],
                         "MASE ตรวจสอบ": v["MASE"], "MASE ทดสอบ": t["MASE"]})
    cmp = pd.DataFrame(cmp_rows)

    # ทดสอบนัยสำคัญแบบ paired: ส่วนต่าง |err| ของ LightGBM กับค่าเฉลี่ย 28 วัน รายจุดเริ่ม (bootstrap)
    def paired(a: str, b: str, p: pd.DataFrame) -> dict:
        x = p[p["method"] == a].set_index(["item_id", "origin", "h"])
        y = p[p["method"] == b].set_index(["item_id", "origin", "h"]).loc[x.index]
        d = (x["y_pred"] - x["y_true"]).abs() - (y["y_pred"] - y["y_true"]).abs()
        per_origin = d.groupby(level="origin").mean().to_numpy()
        rng = np.random.default_rng(cfg.seed)
        boots = rng.choice(per_origin, size=(5000, len(per_origin)), replace=True).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return {"เทียบ": f"{LABELS[a]} − {LABELS[b]}", "ส่วนต่าง MAE": d.mean(), "CI95 ล่าง": lo, "CI95 บน": hi,
                "สรุป": "วิธีแรกดีกว่า" if hi < 0 else ("วิธีหลังดีกว่า" if lo > 0 else "ไม่ต่างอย่างมีนัยสำคัญ")}
    sig = pd.DataFrame([paired("lightgbm", "moving_avg_28", pred), paired("ridge", "moving_avg_28", pred),
                        paired("lightgbm", "seasonal_naive", pred), paired("lightgbm", "ridge", pred)])
    sig.to_csv(out / "paired_bootstrap.csv", index=False, encoding="utf-8-sig")

    # ---------- กราฟ ----------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, (title, t) in zip(axes, [("สินค้าหลัก 14 รายการ", by_h),
                                     ("สินค้ากันไว้ 7 รายการ", summarize(pred_h, scales, by=["method", "h"]))]):
        for m in METHODS:
            s = t[t["method"] == m]
            ax.plot(s["h"], s["MAE"], marker="o", ms=3, label=LABELS[m], color=COLORS[m])
        ax.set(title=title, xlabel="ระยะพยากรณ์ (วัน)"); ax.set_xticks(range(1, 15)); ax.grid(alpha=0.3)
    axes[0].set_ylabel("MAE (หน่วย/วัน)"); axes[0].legend(fontsize=8)
    fig.suptitle("ความคลาดเคลื่อนตามระยะพยากรณ์ บนชุดทดสอบ")
    fig.tight_layout(); fig.savefig(out / "fig_test_mae_by_horizon.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    pivot(by_dept, "dept_id", "MASE").plot.bar(ax=ax, color=[COLORS[m] for m in METHODS], width=0.8)
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set(xlabel="หมวดย่อย", ylabel="MASE", title="MASE รายหมวดย่อย บนชุดทดสอบ")
    ax.legend(fontsize=8); ax.tick_params(axis="x", rotation=0, labelsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_test_mase_by_dept.png", dpi=150); plt.close(fig)

    origins = sorted(pred["origin"].unique())[::2]
    show = main_items[:1] + [held_items[2]]
    fig, axes = plt.subplots(len(show), 1, figsize=(11, 6.5), sharex=True)
    for ax, item in zip(axes, show):
        p = pred if item in main_items else pred_h
        s = p[(p["item_id"] == item) & p["origin"].isin(origins)]
        act = s[s["method"] == "lightgbm"].sort_values("target_date")
        ax.plot(act["target_date"], act["y_true"], color="k", lw=1, label="ยอดขายจริง")
        for m in ["lightgbm", "ridge", "moving_avg_28"]:
            q = s[s["method"] == m].sort_values("target_date")
            ax.plot(q["target_date"], q["y_pred"], color=COLORS[m], lw=1.3, label=LABELS[m])
        role = "สินค้าหลัก" if item in main_items else "สินค้ากันไว้ (โมเดลไม่เคยเห็น)"
        ax.set(title=f"{item} - {role}", ylabel="หน่วย/วัน")
    axes[0].legend(fontsize=8, ncol=4)
    fig.suptitle("ผลพยากรณ์ 14 วันเทียบยอดจริง บนชุดทดสอบ")
    fig.tight_layout(); fig.savefig(out / "fig_test_forecast_examples.png", dpi=150); plt.close(fig)

    # ---------- บันทึกและสรุป ----------
    prev = out / "run_info.json"
    first_opened = (json.loads(prev.read_text(encoding="utf-8"))["opened_at"] if prev.exists()
                    else datetime.now().isoformat(timespec="seconds"))   # เก็บเวลาที่เปิดชุดทดสอบครั้งแรก
    run_info = {
        "opened_at": first_opened,
        "frozen_models_sha256": file_sha256(frozen_path),
        "model_sha256": {k: file_sha256(MODEL_DIR / f"{k}.joblib") for k in models},
        "test_targets": [str(te["target_date"].min().date()), str(te["target_date"].max().date())],
        "test_origins": int(te["origin"].nunique()),
        "rows_main": len(te), "rows_heldout": len(te_h),
        "note": "เปิดชุดทดสอบครั้งแรกหลังตรึงโมเดล ห้ามปรับโมเดลจากผลนี้",
    }
    (out / "run_info.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")

    def ov_table(t: pd.DataFrame) -> pd.DataFrame:
        o = t[["method", "MAE", "RMSE", "MASE", "bias", "WAPE_%"]].copy()
        o["method"] = o["method"].map(LABELS)
        return o

    item_tbl = pivot(by_item, "item_id", "MASE").join(info[["pattern"]]).reset_index()
    cat_tbl = pivot(by_cat, "cat_id", "MAE").reset_index()
    h_tbl = pivot(by_h, "h", "MAE").reset_index()
    held_tbl = pivot(by_item_h, "item_id", "MASE").join(info[["dept_id"]]).reset_index()
    n_win = int((item_tbl["LightGBM"] < item_tbl["ค่าเฉลี่ย 28 วัน"]).sum())
    report = f"""# ผลประเมินบนชุดทดสอบ

วันคำตอบ {run_info['test_targets'][0]} ถึง {run_info['test_targets'][1]}, {run_info['test_origins']} จุดเริ่มพยากรณ์ x 14 วัน
โมเดลฝึกด้วยข้อมูลถึง {cfg.validation_end} ไม่มีการปรับใดๆ หลังเปิดชุดทดสอบ

## สินค้าหลัก 14 รายการ ({len(te):,} ค่าพยากรณ์ต่อวิธี, ยอดจริงเฉลี่ย {te['y_true'].mean():.3f} หน่วย/วัน)
{md_table(ov_table(overall))}

## เทียบชุดตรวจสอบกับชุดทดสอบ
{md_table(cmp)}

## ทดสอบความแตกต่างแบบจับคู่ (bootstrap รายจุดเริ่มพยากรณ์, 5,000 รอบ)
ส่วนต่าง MAE ติดลบ = วิธีแรกดีกว่า; ถ้า CI95 ไม่คร่อม 0 ถือว่าแตกต่างอย่างมีนัยสำคัญ
{md_table(sig)}

## MAE รายหมวดหลัก
{md_table(cat_tbl)}

## MAE ตามระยะพยากรณ์
{md_table(h_tbl)}

## MASE รายสินค้า
LightGBM ดีกว่าค่าเฉลี่ย 28 วันใน {n_win} จาก {len(item_tbl)} สินค้า
{md_table(item_tbl)}

## สินค้ากันไว้ 7 รายการ (โมเดลไม่เคยเห็น ไม่ฝึกใหม่, {len(te_h):,} ค่าพยากรณ์ต่อวิธี)
{md_table(ov_table(overall_h))}

{md_table(held_tbl)}
"""
    (out / "summary.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
