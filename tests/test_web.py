"""ทดสอบเว็บแอป: ทุกหน้าเปิดได้, ตรวจไฟล์อัปโหลด, วางแผน + ยืนยันคำสั่งซื้อ, ตรวจเงื่อนไขขัดกัน
ใช้ฐานข้อมูลชั่วคราว (ไม่แตะ data/app/stocksight.db)
"""
import io
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_tmp = tempfile.mkdtemp()
os.environ["STOCKSIGHT_DB"] = str(Path(_tmp) / "test.db")
sys.path.insert(0, str(ROOT))

pytest.importorskip("fastapi")
if not (ROOT / "models" / "lightgbm.joblib").exists() or not (ROOT / "data" / "processed" / "sales_CA_1.parquet").exists():
    pytest.skip("ต้องรันสคริปต์ 01 และ 04 ก่อน", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from app import services as svc  # noqa: E402
from app.db import session  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def fresh(client):
    client.post("/settings/reset")
    return client


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def small_sales(n_days=80, items=("A_1", "B_2")) -> pd.DataFrame:
    dates = pd.date_range("2016-01-01", periods=n_days)
    return pd.DataFrame([{"date": d.strftime("%Y-%m-%d"), "item_id": i, "sales": (k + j) % 4}
                         for j, i in enumerate(items) for k, d in enumerate(dates)])


def test_all_pages_open(fresh):
    for url in ["/", "/?item=FOODS_1_067", "/forecast", "/inventory", "/planning", "/reports", "/settings", "/upload"]:
        r = fresh.get(url)
        assert r.status_code == 200, url
        assert "StockSight" in r.text
    assert fresh.get("/forecast/export.csv").text.count("\n") == 14 * 14 + 1


def test_upload_rejects_bad_file_and_keeps_data(fresh):
    bad = small_sales()
    bad.loc[3, "sales"] = -1
    bad = pd.concat([bad, bad.iloc[[5]]])                        # แถวซ้ำ
    r = fresh.post("/upload", files={"file": ("bad.csv", io.BytesIO(csv_bytes(bad)), "text/csv")}, data={"mode": "replace"})
    assert "ไม่ผ่านการตรวจสอบ" in r.text and "ติดลบ" in r.text
    with session() as c:
        assert c.execute("SELECT COUNT(DISTINCT item_id) FROM sales").fetchone()[0] == 14

    short = small_sales(n_days=30)
    r = fresh.post("/upload", files={"file": ("short.csv", io.BytesIO(csv_bytes(short)), "text/csv")}, data={"mode": "replace"})
    assert "น้อยกว่าขั้นต่ำ 56 วัน" in r.text

    gap = small_sales().drop(index=10)
    r = fresh.post("/upload", files={"file": ("gap.csv", io.BytesIO(csv_bytes(gap)), "text/csv")}, data={"mode": "replace"})
    assert "ไม่ต่อเนื่อง" in r.text

    missing = small_sales().drop(columns=["sales"])
    r = fresh.post("/upload", files={"file": ("m.csv", io.BytesIO(csv_bytes(missing)), "text/csv")}, data={"mode": "replace"})
    assert "ไม่มีคอลัมน์ sales" in r.text


def test_upload_valid_file_forecasts_new_items(fresh):
    r = fresh.post("/upload", files={"file": ("ok.csv", io.BytesIO(csv_bytes(small_sales())), "text/csv")}, data={"mode": "replace"})
    assert "สำเร็จ" in r.text
    with session() as c:
        fc = svc.forecast_df(c)
        assert set(fc["item_id"]) == {"A_1", "B_2"} and len(fc) == 28
        assert (fc["forecast"] >= 0).all()
        assert fc["date"].min() == pd.Timestamp("2016-03-21")       # วันถัดจากวันล่าสุด (80 วันจาก 1 ม.ค.)
        pi = svc.build_plan_input(c)
        assert any("ไม่มีผู้จำหน่าย" in w for w in pi.warnings)    # สินค้าใหม่ยังไม่มีราคา จึงแจ้งเตือน


def test_plan_confirm_moves_today_orders_to_inbound(fresh):
    with session() as c:
        c.execute("UPDATE products SET stock = 0")                   # ของหมดทุกตัว ต้องสั่งวันนี้
    r = fresh.post("/planning/run", data={"safety_k": "0"}, follow_redirects=True)
    assert "เรียบร้อย" in r.text
    with session() as c:
        lines = svc.plan_lines(c)
        today_lines = [ln for ln in lines if ln["t"] == 0]
        assert today_lines
        offers = svc.offers(c)
        for ln in lines:                                             # จำนวนไม่ต่ำกว่าขั้นต่ำ และผู้จำหน่ายขายสินค้านั้นจริง
            assert ln["qty"] >= offers[(ln["supplier_id"], ln["item_id"])]["min_qty"]
        meta = svc.plan_meta(c)
        assert max(meta["space_pct"]) <= 100 + 1e-6
        assert set(meta["cost"]) == {"purchase", "shipping", "holding", "shortage", "total"}
    csv = fresh.get("/planning/export.csv").content.decode("utf-8-sig")
    assert csv.splitlines()[0].startswith("วันสั่ง,วันรับของ") and len(csv.splitlines()) == len(lines) + 1
    fresh.post("/planning/confirm")
    with session() as c:
        assert c.execute("SELECT COUNT(*) FROM inbound").fetchone()[0] == len(today_lines)
        assert svc.plan_meta(c) is None                              # แผนเดิมถูกล้างหลังยืนยัน


def test_moq_capacity_conflict_is_reported(fresh):
    fresh.post("/settings/general", data={"capacity": "2", "store_name": "x"})
    r = fresh.post("/planning/run", data={"safety_k": "0"}, follow_redirects=True)
    assert "คำนวณแผนไม่ได้" in r.text and "เกินความจุ" in r.text


def test_inventory_rejects_negative_stock(fresh):
    with session() as c:
        before = c.execute("SELECT stock FROM products WHERE item_id='FOODS_1_067'").fetchone()[0]
        prods = svc.products(c)
    form = {}
    for p in prods:
        i = p["item_id"]
        form.update({f"name_{i}": "", f"stock_{i}": str(p["stock"]), f"space_{i}": str(p["space"]),
                     f"holding_cost_{i}": str(p["holding_cost"]), f"shortage_cost_{i}": str(p["shortage_cost"])})
    form["stock_FOODS_1_067"] = "-3"
    r = fresh.post("/inventory/products", data=form, follow_redirects=True)
    assert "บันทึกไม่สำเร็จ" in r.text
    with session() as c:
        assert c.execute("SELECT stock FROM products WHERE item_id='FOODS_1_067'").fetchone()[0] == before


def test_replay_simulation_compares_with_periodic(fresh):
    assert svc.start_simulation(14, 0.0, wait=True)
    assert svc.simulation_status()["state"] == "done"
    with session() as c:
        res = svc.simulation_result(c)
    assert not res["stale"] and res["days"] == 14
    assert [r["policy"] for r in res["results"]] == ["lightgbm", "periodic", "oracle"]
    for r in res["results"]:
        assert abs(r["cum_cost"][-1] - r["total_cost"]) < 0.5          # ต้นทุนสะสมรายวันรวมแล้วเท่าต้นทุนรวม
        assert r["max_space_used_pct"] <= 100 + 1e-6
        assert r["failures"] == 0
        assert r["demand_units"] == res["results"][0]["demand_units"]    # ทุกวิธีเจอความต้องการชุดเดียวกัน
        assert abs(r["net_cost"] - (r["total_cost"] - r["end_value"])) < 0.01
    page = fresh.get("/planning").text
    assert "จำลองเปรียบเทียบย้อนหลัง" in page and "ต้นทุนสุทธิ" in page
    assert fresh.get("/planning/simulate/status").json()["state"] == "done"
    # แก้การตั้งค่าหลังจำลอง -> ผลเดิมต้องถูกทำเครื่องหมายว่าไม่ตรงกับค่าปัจจุบัน
    with session() as c:
        cap = svc.capacity(c)
    fresh.post("/settings/general", data={"capacity": str(cap + 50), "store_name": "x"})
    with session() as c:
        res = svc.simulation_result(c)
    assert res["stale"] and "การตั้งค่า" in res["stale_reason"]
    assert "กรุณากด" in fresh.get("/planning").text


def post_append(client, df, update_stock=True):
    data = {"mode": "append", **({"update_stock": "1"} if update_stock else {})}
    return client.post("/upload", files={"file": ("new.csv", io.BytesIO(csv_bytes(df)), "text/csv")}, data=data)


def test_append_next_day_updates_stock_and_receives_inbound(fresh):
    with session() as c:
        t = svc.today(c)
        stock = {p["item_id"]: p["stock"] for p in svc.products(c)}
        c.execute("INSERT INTO inbound(item_id, supplier_id, qty, order_date, arrival_date) VALUES(?,?,?,?,?)",
                  ("FOODS_1_067", "S1", 9, t.strftime("%Y-%m-%d"), (t + pd.Timedelta(days=1)).strftime("%Y-%m-%d")))
    nxt = pd.read_csv(io.StringIO(fresh.get("/upload/demo-next.csv").content.decode("utf-8-sig")))
    assert len(nxt) == 14 and nxt["date"].nunique() == 1
    assert pd.Timestamp(nxt["date"].iloc[0]) == t + pd.Timedelta(days=1)       # ยอดขายจริงวันถัดไปของ M5
    r = post_append(fresh, nxt)
    assert "เพิ่มข้อมูล" in r.text and "รับสินค้าที่ถึงกำหนด" in r.text
    sold = nxt.set_index("item_id")["sales"]
    with session() as c:
        assert svc.today(c) == t + pd.Timedelta(days=1)
        assert c.execute("SELECT COUNT(*) FROM inbound").fetchone()[0] == 0
        for p in svc.products(c):
            extra = 9 if p["item_id"] == "FOODS_1_067" else 0                    # ของถึงต้นวันก่อนขาย
            assert p["stock"] == max(stock[p["item_id"]] + extra - int(sold[p["item_id"]]), 0)
        assert svc.forecast_df(c)["origin"].iloc[0] == (t + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def test_append_without_stock_update_keeps_stock(fresh):
    with session() as c:
        before = {p["item_id"]: p["stock"] for p in svc.products(c)}
    nxt = pd.read_csv(io.StringIO(fresh.get("/upload/demo-next.csv").content.decode("utf-8-sig")))
    post_append(fresh, nxt, update_stock=False)
    with session() as c:
        assert {p["item_id"]: p["stock"] for p in svc.products(c)} == before


def test_append_rejects_overlap_gap_and_item_mismatch(fresh):
    with session() as c:
        t = svc.today(c)
        items = sorted(svc.sales_df(c)["item_id"].unique())
    def day(offset, its=items):
        d = (t + pd.Timedelta(days=offset)).strftime("%Y-%m-%d")
        return pd.DataFrame({"date": d, "item_id": its, "sales": 1})
    cases = [(day(0), "ซ้ำกับข้อมูลเดิม"), (day(2), "ขาดช่วง"), (day(1, items[:-1]), "ไม่มีข้อมูลของสินค้า"),
             (pd.concat([day(1), day(1, ["NEW_1"])]), "ยังไม่มีประวัติ")]
    for df, msg in cases:
        r = post_append(fresh, df)
        assert "ไม่ผ่านการตรวจสอบ" in r.text and msg in r.text, msg
    with session() as c:
        assert svc.today(c) == t                                                  # ไม่มีอะไรถูกบันทึก


def test_pages_use_no_external_resources(fresh):
    html = fresh.get("/").text
    assert "googleapis" not in html and "cdn.jsdelivr" not in html
    for path in ["/static/vendor/chart.umd.min.js", "/static/vendor/fonts.css", "/static/vendor/fonts/prompt-thai-400.woff2"]:
        assert fresh.get(path).status_code == 200, path


def test_space_warning_uses_planning_quantities_when_k_positive(fresh):
    # เคยเตือนพื้นที่เกิน 120-260% เมื่อ k > 0 เพราะตรวจพื้นที่ด้วยพยากรณ์ล้วน ทั้งที่ตัวแก้ปัญหาวางแผนด้วยพยากรณ์ + ค่าเผื่อ
    fresh.post("/settings/general", data={"capacity": "300", "store_name": "x"})
    for k in ("0", "1", "2"):
        fresh.post("/planning/run", data={"safety_k": k})
        with session() as c:
            meta = svc.plan_meta(c)
        assert meta is not None, k
        assert max(meta["space_pct"]) <= 100 + 1e-6, (k, max(meta["space_pct"]))
        assert not any("ปัดจำนวน" in w for w in meta["warnings"])


@pytest.mark.parametrize("fmt, note", [("%d/%m/%Y", "วัน/เดือน/ปี"), ("buddhist", "พ.ศ."), ("%Y-%m-%d", None)])
def test_upload_accepts_thai_date_formats(fresh, fmt, note):
    df = small_sales()
    d = pd.to_datetime(df["date"])
    df["date"] = d.map(lambda x: f"{x.day:02d}/{x.month:02d}/{x.year + 543}") if fmt == "buddhist" else d.dt.strftime(fmt)
    r = fresh.post("/upload", files={"file": ("th.csv", io.BytesIO(csv_bytes(df)), "text/csv")}, data={"mode": "replace"})
    assert "สำเร็จ" in r.text
    if note:
        assert note in r.text
    with session() as c:
        dates = svc.sales_df(c)["date"]
        assert dates.min() == pd.Timestamp("2016-01-01") and dates.max() == pd.Timestamp("2016-03-20")


def test_upload_bad_date_explains_format(fresh):
    df = small_sales()
    df.loc[0, "date"] = "31/02/2016"
    r = fresh.post("/upload", files={"file": ("bad.csv", io.BytesIO(csv_bytes(df)), "text/csv")}, data={"mode": "replace"})
    assert "ไม่ผ่านการตรวจสอบ" in r.text and "31/02/2016" in r.text and "22/05/2016" in r.text


def test_password_required_when_set(client, monkeypatch):
    """ตั้ง STOCKSIGHT_PASSWORD แล้วต้องใส่รหัสผ่าน ยกเว้น /healthz และ /ping สำหรับตัวปลุกเว็บ"""
    import base64

    import app.main as m
    monkeypatch.setattr(m, "_WEB_PASSWORD", "demo-pass")
    assert client.get("/").status_code == 401
    assert client.get("/healthz").status_code == 200
    assert client.get("/ping").json()["products"] > 0
    bad = base64.b64encode(b"x:wrong").decode()
    assert client.get("/", headers={"Authorization": f"Basic {bad}"}).status_code == 401
    ok = base64.b64encode(b"admin:demo-pass").decode()
    assert client.get("/", headers={"Authorization": f"Basic {ok}"}).status_code == 200


def test_restore_snapshot_without_raw_file(fresh):
    """บนเซิร์ฟเวอร์ที่ไม่มีไฟล์ M5: คืนค่าเดโมจากตาราง demo_* ได้ครบเหมือนเดิม"""
    from app.seed import SNAPSHOT_TABLES, restore_snapshot
    with session() as conn:
        before = conn.execute("SELECT COUNT(*) AS n, SUM(qty) AS s FROM sales").fetchone()
        for t in SNAPSHOT_TABLES:
            conn.execute(f"DROP TABLE IF EXISTS demo_{t}")
            conn.execute(f"CREATE TABLE demo_{t} AS SELECT * FROM {t}")
        conn.execute("DELETE FROM sales WHERE date > (SELECT MIN(date) FROM sales)")
        conn.execute("UPDATE products SET stock = 999")
    info = restore_snapshot()
    with session() as conn:
        after = conn.execute("SELECT COUNT(*) AS n, SUM(qty) AS s FROM sales").fetchone()
        assert conn.execute("SELECT MAX(stock) FROM products").fetchone()[0] < 999
        for t in SNAPSHOT_TABLES:
            conn.execute(f"DROP TABLE demo_{t}")
    assert tuple(after) == tuple(before) and info["rows"] == before["n"]
