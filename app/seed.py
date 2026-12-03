"""ข้อมูลตัวอย่างสำหรับสาธิต: ยอดขายจริงของ 14 สินค้าหลัก ร้าน CA_1 (M5) ถึง 2016-05-15
(เก็บ 16-22 พ.ค. ไว้ให้ดาวน์โหลดเป็นไฟล์ "วันถัดไป" เพื่อสาธิตการเพิ่มข้อมูลรายวัน)
และค่าจำลองจัดซื้อ (ผู้จำหน่าย 3 แห่ง ราคา ขั้นต่ำ ความจุ) จากสถานการณ์ "ปกติ" ที่ตรึงไว้ในการทดลอง

สต็อกปัจจุบันตั้งตามกติกาเดียวกับการทดลอง: ยอดขายเฉลี่ย 365 วันล่าสุด x 7 วัน
"""
from __future__ import annotations

import math
import sys

import pandas as pd

from .db import PROJECT_ROOT, session, set_setting

sys.path.insert(0, str(PROJECT_ROOT / "src"))
from purchase.scenario import Scenario  # noqa: E402

SALES_FILE = PROJECT_ROOT / "data" / "processed" / "sales_CA_1.parquet"
SELECTED_FILE = PROJECT_ROOT / "outputs" / "01_data" / "selected_items.csv"
SCENARIO_FILE = PROJECT_ROOT / "outputs" / "07_purchase_validation" / "scenario_ปกติ.json"
HISTORY_START = "2014-06-01"     # เก็บประวัติพอสำหรับตัวแปรย้อนหลัง (โมเดลใช้ไม่เกิน ~400 วัน)
INITIAL_STOCK_DAYS = 7
DEMO_HOLDBACK_DAYS = 7           # เก็บยอดขายจริง 7 วันสุดท้ายไว้ให้สาธิตการอัปโหลดเพิ่มทีละวัน


SNAPSHOT_TABLES = ("settings", "products", "suppliers", "offers", "sales")   # ลำดับนี้เคารพ foreign key


def restore_snapshot(db_path=None) -> dict:
    """คืนค่าข้อมูลเดโมจากตารางสำเนา demo_* ในฐานข้อมูล (ใช้บนเซิร์ฟเวอร์ที่ไม่มีไฟล์ M5 ต้นฉบับ)"""
    with session(db_path) as conn:
        for t in ("plan_lines", "forecasts", "inbound", "offers", "suppliers", "sales", "products", "settings"):
            conn.execute(f"DELETE FROM {t}")
        for t in SNAPSHOT_TABLES:
            conn.execute(f"INSERT INTO {t} SELECT * FROM demo_{t}")
        r = conn.execute("SELECT COUNT(DISTINCT item_id) AS i, COUNT(*) AS n, MAX(date) AS d FROM sales").fetchone()
    return {"items": r["i"], "rows": r["n"], "last_date": r["d"]}


def seed_demo(db_path=None) -> dict:
    if not SALES_FILE.exists():   # เซิร์ฟเวอร์ออนไลน์ไม่มีไฟล์ข้อมูลดิบ ใช้สำเนาเดโมในฐานข้อมูลแทน
        return restore_snapshot(db_path)
    selected = pd.read_csv(SELECTED_FILE)
    main = selected[selected["role"] == "main"]
    items = main["item_id"].tolist()
    sales = pd.read_parquet(SALES_FILE, columns=["date", "item_id", "sales"])
    sales = sales[sales["item_id"].isin(items) & (sales["date"] >= HISTORY_START)]
    sales = sales[sales["date"] <= sales["date"].max() - pd.Timedelta(days=DEMO_HOLDBACK_DAYS)]
    end = sales["date"].max()
    recent = sales[sales["date"] > end - pd.Timedelta(days=365)]
    mean = recent.groupby("item_id")["sales"].mean()
    sc = Scenario.load(SCENARIO_FILE)
    cat = main.set_index("item_id")["cat_id"]

    with session(db_path) as conn:
        for t in ("plan_lines", "forecasts", "inbound", "offers", "suppliers", "sales", "products", "settings"):
            conn.execute(f"DELETE FROM {t}")
        for p in sc.products:
            conn.execute(
                "INSERT INTO products(item_id, name, category, space, holding_cost, shortage_cost, stock) "
                "VALUES(?,?,?,?,?,?,?)",
                (p.item_id, "", cat[p.item_id], p.space, p.holding_cost, p.shortage_cost,
                 int(math.ceil(mean[p.item_id] * INITIAL_STOCK_DAYS))))
        for s in sc.suppliers:
            conn.execute("INSERT INTO suppliers VALUES(?,?,?,?,?)",
                         (s.supplier_id, s.name, s.lead_days, s.shipping_cost, s.distance_km))
            conn.executemany("INSERT INTO offers VALUES(?,?,?,?)",
                             [(s.supplier_id, o.item_id, o.price, o.min_qty) for o in s.offers])
        conn.executemany("INSERT INTO sales VALUES(?,?,?)",
                         [(d.strftime("%Y-%m-%d"), i, int(q)) for d, i, q in
                          sales[["date", "item_id", "sales"]].itertuples(index=False)])
        set_setting(conn, "capacity", sc.capacity)
        set_setting(conn, "safety_k", 0.0)
        set_setting(conn, "store_name", "ร้านตัวอย่าง CA_1 (ข้อมูล M5)")
        set_setting(conn, "data_version", 1)
    return {"items": len(items), "rows": len(sales), "last_date": str(end.date())}


if __name__ == "__main__":
    print(seed_demo())
