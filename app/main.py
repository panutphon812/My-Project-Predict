"""StockSight — เว็บแอปพยากรณ์ยอดขายและวางแผนจัดซื้อ (FastAPI)

รัน:  .venv\\Scripts\\python.exe -m uvicorn app.main:app --port 8000
"""
from __future__ import annotations

import base64
import json
import os
import secrets
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import pandas as pd
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool

from . import services as svc
from .db import PROJECT_ROOT, get_setting, session, set_setting
from .seed import seed_demo

APP_DIR = Path(__file__).resolve().parent
TH_MONTHS = ["ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค."]
TH_DAYS = ["จันทร์", "อังคาร", "พุธ", "พฤหัสบดี", "ศุกร์", "เสาร์", "อาทิตย์"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    with session() as conn:
        empty = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0] == 0
    if empty:
        seed_demo()
    with session() as conn:
        if conn.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0] == 0:
            svc.run_forecast(conn)
    yield


app = FastAPI(title="StockSight", lifespan=lifespan)

# รหัสผ่านเข้าเว็บ (เปิดใช้เมื่อตั้ง env STOCKSIGHT_PASSWORD เช่นบน Render; บนเครื่องไม่ตั้ง = ไม่ต้องใส่รหัส)
_WEB_PASSWORD = os.environ.get("STOCKSIGHT_PASSWORD", "")


@app.middleware("http")
async def require_password(request: Request, call_next):
    if not _WEB_PASSWORD or request.url.path in ("/healthz", "/ping") or request.url.path.startswith("/static/"):
        return await call_next(request)
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("basic "):
        try:
            _, _, pw = base64.b64decode(auth[6:]).decode("utf-8").partition(":")
        except Exception:
            pw = ""
        if secrets.compare_digest(pw.encode(), _WEB_PASSWORD.encode()):
            return await call_next(request)
    return Response("ต้องใส่รหัสผ่านเพื่อเข้า StockSight", status_code=401, media_type="text/plain; charset=utf-8",
                    headers={"WWW-Authenticate": 'Basic realm="StockSight", charset="UTF-8"'})

app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
app.mount("/figures", StaticFiles(directory=PROJECT_ROOT / "outputs", check_dir=False), name="figures")
templates = Jinja2Templates(directory=APP_DIR / "templates")


# ---------- ตัวช่วยแสดงผล ----------
def thai_date(value, with_day: bool = False) -> str:
    if value is None or value == "":
        return "-"
    d = pd.Timestamp(value)
    s = f"{d.day} {TH_MONTHS[d.month - 1]} {d.year}"
    return f"{TH_DAYS[d.day_of_week]} {s}" if with_day else s


def num(value, digits: int = 0) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    return f"{value:,.{digits}f}"


templates.env.filters["thai_date"] = thai_date
templates.env.filters["num"] = num
templates.env.filters["short_date"] = lambda v: f"{pd.Timestamp(v).day} {TH_MONTHS[pd.Timestamp(v).month - 1]}"
templates.env.globals["category_th"] = svc.category_th


def page(request: Request, name: str, ctx: dict, conn) -> HTMLResponse:
    t = svc.today(conn)
    base = {
        "request": request, "active": name, "today": t,
        "store_name": get_setting(conn, "store_name", "ร้านของฉัน"),
        "forecast_at": get_setting(conn, "forecast_at"),
        "msg": request.query_params.get("msg"), "msg_kind": request.query_params.get("kind", "ok"),
    }
    return templates.TemplateResponse(request, f"{name}.html", {**base, **ctx})


def back(path: str, msg: str, kind: str = "ok") -> RedirectResponse:
    return RedirectResponse(f"{path}?msg={quote(msg)}&kind={kind}", status_code=303)


def to_float(v, default=0.0) -> float:
    try:
        return float(str(v).replace(",", "").strip())
    except (TypeError, ValueError):
        return default


# ---------- หน้าหลัก ----------
@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request, item: str | None = None):
    with session() as conn:
        status = svc.stock_status(conn)
        items = [s["item_id"] for s in status]
        item = item if item in items else None
        t = svc.today(conn)
        sales = svc.sales_df(conn, since=(t - pd.Timedelta(days=27)).strftime("%Y-%m-%d")) if t is not None else None
        kpi = {}
        if sales is not None and not sales.empty:
            daily = sales.groupby("date")["sales"].sum()
            kpi["last_day"] = float(daily.get(t, 0))
            kpi["last_day_prev"] = float(daily.get(t - pd.Timedelta(days=7), 0))
            kpi["last14"] = float(daily[daily.index > t - pd.Timedelta(days=14)].sum())
        fc = svc.forecast_df(conn)
        kpi["next14"] = float(fc["forecast"].sum()) if not fc.empty else None
        kpi["critical"] = sum(s["status"] == "critical" for s in status)
        kpi["low"] = sum(s["status"] == "low" for s in status)
        meta = svc.plan_meta(conn)
        lines = svc.plan_lines(conn) if meta and not meta["stale"] else []
        today_lines = [ln for ln in lines if ln["t"] == 0]
        next_order = min((ln["order_date"] for ln in lines), default=None)
        bt = svc.backtest(conn)
        ctx = {
            "status": status, "items": items, "item": item, "kpi": kpi, "meta": meta, "lines": lines,
            "today_lines": today_lines, "next_order": next_order,
            "next_lines": [ln for ln in lines if ln["order_date"] == next_order],
            "chart": svc.chart_series(conn, item, days_back=28), "bt": svc.backtest_metrics(bt, item),
            "research": svc.research_results(),
            "attention": sorted([s for s in status if s["status"] in ("critical", "low")],
                                key=lambda s: (s["status"] != "critical", s["cover_days"] or 0)),
        }
        return page(request, "dashboard", ctx, conn)


# ---------- พยากรณ์ ----------
@app.get("/forecast", response_class=HTMLResponse)
def forecast_page(request: Request, item: str | None = None):
    with session() as conn:
        prods = svc.products(conn)
        items = [p["item_id"] for p in prods]
        item = item if item in items else None
        fc = svc.forecast_df(conn)
        table = []
        if not fc.empty:
            piv = fc.pivot(index="item_id", columns="date", values="forecast")
            dates = list(piv.columns)
            labels = {p["item_id"]: p for p in prods}
            for i, r in piv.iterrows():
                table.append({"item_id": i, "label": labels.get(i, {}).get("label", i),
                              "category_th": labels.get(i, {}).get("category_th", ""),
                              "values": r.tolist(), "total": float(r.sum())})
        else:
            dates = []
        bt = svc.backtest(conn)
        by_item = []
        for i in items:
            m = svc.backtest_metrics(bt, i)
            if m:
                by_item.append({"item_id": i, **m})
        ctx = {"items": items, "item": item, "chart": svc.chart_series(conn, item, days_back=56),
               "table": table, "dates": dates, "bt": svc.backtest_metrics(bt, item), "bt_items": by_item,
               "model": svc.model_info(), "research": svc.research_results()}
        return page(request, "forecast", ctx, conn)


@app.post("/forecast/run")
async def forecast_run():
    def work():
        with session() as conn:
            return svc.run_forecast(conn)
    problems = await run_in_threadpool(work)
    if problems:
        return back("/forecast", "พยากรณ์ไม่สำเร็จ: " + "; ".join(problems[:3]), "error")
    return back("/forecast", "พยากรณ์ 14 วันใหม่เรียบร้อย (ใช้โมเดลที่บันทึกไว้ ไม่ได้ฝึกใหม่)")


@app.get("/forecast/export.csv")
def forecast_export():
    with session() as conn:
        body = svc.forecast_csv(conn)
    return Response(body, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": "attachment; filename=forecast_14d.csv"})


# ---------- จัดการสินค้า ----------
@app.get("/inventory", response_class=HTMLResponse)
def inventory_page(request: Request):
    with session() as conn:
        status = svc.stock_status(conn)
        sups = svc.suppliers(conn)
        names = {s["supplier_id"]: s["name"] for s in sups}
        inb = svc.inbound(conn)
        for o in inb:
            o["supplier_name"] = names.get(o["supplier_id"], o["supplier_id"])
        cap = svc.capacity(conn)
        used = sum(s["space"] * (s["stock"] + s["inbound_qty"]) for s in status)
        ctx = {"status": status, "suppliers": sups, "inbound": inb, "capacity": cap, "space_used": used,
               "offers": svc.offers(conn)}
        return page(request, "inventory", ctx, conn)


@app.post("/inventory/products")
async def inventory_save(request: Request):
    form = await request.form()
    errors = []
    with session() as conn:
        for p in svc.products(conn):
            i = p["item_id"]
            if f"stock_{i}" not in form:
                continue
            vals = {k: to_float(form.get(f"{k}_{i}"), -1) for k in ("stock", "space", "holding_cost", "shortage_cost")}
            if vals["stock"] < 0 or vals["stock"] != int(vals["stock"]):
                errors.append(f"{i}: สต็อกต้องเป็นจำนวนเต็มไม่ติดลบ")
            if vals["space"] <= 0:
                errors.append(f"{i}: พื้นที่ต่อหน่วยต้องมากกว่า 0")
            if vals["holding_cost"] < 0 or vals["shortage_cost"] < 0:
                errors.append(f"{i}: ต้นทุนต้องไม่ติดลบ")
            if errors:
                continue
            conn.execute("UPDATE products SET name=?, stock=?, space=?, holding_cost=?, shortage_cost=? WHERE item_id=?",
                         (str(form.get(f"name_{i}", "")).strip()[:80], int(vals["stock"]), vals["space"],
                          vals["holding_cost"], vals["shortage_cost"], i))
        if errors:
            conn.rollback()
            return back("/inventory", "บันทึกไม่สำเร็จ: " + "; ".join(errors[:4]), "error")
        svc.clear_plan(conn)
    return back("/inventory", "บันทึกข้อมูลสินค้าแล้ว (แผนจัดซื้อเดิมถูกล้าง กรุณาคำนวณใหม่)")


@app.post("/inventory/inbound")
async def inbound_add(request: Request):
    form = await request.form()
    with session() as conn:
        t = svc.today(conn)
        item, sup = str(form.get("item_id", "")), str(form.get("supplier_id", ""))
        qty = to_float(form.get("qty"), 0)
        try:
            arrival = pd.Timestamp(str(form.get("arrival_date")))
        except ValueError:
            return back("/inventory", "วันรับของไม่ถูกต้อง", "error")
        order = pd.Timestamp(str(form.get("order_date") or t))
        if (item, sup) not in svc.offers(conn):
            return back("/inventory", f"ผู้จำหน่าย {sup} ไม่ได้ขาย {item}", "error")
        if qty <= 0 or qty != int(qty):
            return back("/inventory", "จำนวนต้องเป็นจำนวนเต็มมากกว่า 0", "error")
        if t is not None and arrival <= t:
            return back("/inventory", "วันรับของต้องอยู่หลังวันข้อมูลล่าสุด (ถ้าได้รับแล้วให้เพิ่มในสต็อกโดยตรง)", "error")
        if arrival < order:
            return back("/inventory", "วันรับของต้องไม่ก่อนวันสั่ง", "error")
        conn.execute("INSERT INTO inbound(item_id, supplier_id, qty, order_date, arrival_date) VALUES(?,?,?,?,?)",
                     (item, sup, int(qty), order.strftime("%Y-%m-%d"), arrival.strftime("%Y-%m-%d")))
        svc.clear_plan(conn)
    return back("/inventory", f"เพิ่มคำสั่งซื้อระหว่างขนส่ง {item} {int(qty)} หน่วยแล้ว")


@app.post("/inventory/inbound/{oid}/receive")
def inbound_receive(oid: int):
    with session() as conn:
        o = conn.execute("SELECT * FROM inbound WHERE id=?", (oid,)).fetchone()
        if o:
            conn.execute("UPDATE products SET stock = stock + ? WHERE item_id=?", (o["qty"], o["item_id"]))
            conn.execute("DELETE FROM inbound WHERE id=?", (oid,))
            svc.clear_plan(conn)
    return back("/inventory", "รับสินค้าเข้าสต็อกแล้ว" if o else "ไม่พบคำสั่งซื้อ", "ok" if o else "error")


@app.post("/inventory/inbound/{oid}/delete")
def inbound_delete(oid: int):
    with session() as conn:
        conn.execute("DELETE FROM inbound WHERE id=?", (oid,))
        svc.clear_plan(conn)
    return back("/inventory", "ลบคำสั่งซื้อแล้ว")


# ---------- วางแผนจัดซื้อ ----------
@app.get("/planning", response_class=HTMLResponse)
def planning_page(request: Request):
    with session() as conn:
        pi = svc.build_plan_input(conn)
        meta = svc.plan_meta(conn)
        lines = svc.plan_lines(conn)
        t = svc.today(conn)
        by_supplier = {}
        for ln in lines:
            k = (ln["order_date"], ln["supplier_id"])
            by_supplier.setdefault(k, {"order_date": ln["order_date"], "supplier_name": ln["supplier_name"],
                                       "arrival_date": ln["arrival_date"], "qty": 0, "cost": 0.0, "n": 0})
            by_supplier[k]["qty"] += ln["qty"]
            by_supplier[k]["cost"] += ln["line_cost"]
            by_supplier[k]["n"] += 1
        sups = {s["supplier_id"]: s for s in svc.suppliers(conn)}
        for (d, sid), v in by_supplier.items():
            v["shipping"] = sups.get(sid, {}).get("shipping_cost", 0)
        dates = [(t + pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in range(svc.HORIZON + 1)] if t is not None else []
        ctx = {"pi": pi, "meta": meta, "lines": lines, "trips": list(by_supplier.values()),
               "safety_k": float(get_setting(conn, "safety_k", "0")), "capacity": svc.capacity(conn),
               "order_dates": dates, "sim": svc.simulation_result(conn), "sim_job": svc.simulation_status(),
               "sim_days": svc.SIM_DAYS_CHOICES}
        return page(request, "planning", ctx, conn)


@app.post("/planning/simulate")
async def planning_simulate(request: Request):
    form = await request.form()
    days = int(to_float(form.get("days"), 28))
    if days not in svc.SIM_DAYS_CHOICES:
        return back("/planning", "จำนวนวันจำลองไม่ถูกต้อง", "error")
    with session() as conn:
        k = float(get_setting(conn, "safety_k", "0"))
    if not svc.start_simulation(days, k):
        return back("/planning", "มีการจำลองกำลังทำงานอยู่ กรุณารอให้เสร็จก่อน", "error")
    return RedirectResponse("/planning#sim", status_code=303)


@app.get("/planning/simulate/status")
def planning_simulate_status():
    return svc.simulation_status()


@app.post("/planning/run")
async def planning_run(request: Request):
    form = await request.form()
    k = to_float(form.get("safety_k"), 0.0)
    if not 0 <= k <= 3:
        return back("/planning", "ค่าเผื่อ k ต้องอยู่ระหว่าง 0 ถึง 3", "error")

    def work():
        with session() as conn:
            return svc.run_plan(conn, k)
    errors, warnings = await run_in_threadpool(work)
    if errors:
        return back("/planning", "คำนวณแผนไม่ได้: " + "; ".join(errors[:4]), "error")
    return back("/planning", "คำนวณแผนจัดซื้อ 14 วันเรียบร้อย" + (f" (มีคำเตือน {len(warnings)} ข้อ)" if warnings else ""))


@app.post("/planning/confirm")
def planning_confirm():
    with session() as conn:
        meta = svc.plan_meta(conn)
        if not meta or meta["stale"]:
            return back("/planning", "แผนไม่ใช่ของวันล่าสุด กรุณาคำนวณใหม่ก่อนยืนยัน", "error")
        n = svc.confirm_today_orders(conn)
    if n == 0:
        return back("/planning", "แผนนี้ไม่มีรายการที่ต้องสั่งวันนี้", "error")
    return back("/inventory", f"ยืนยันคำสั่งซื้อวันนี้ {n} รายการ บันทึกเป็นสินค้าระหว่างขนส่งแล้ว")


@app.get("/planning/export.csv")
def planning_export():
    with session() as conn:
        body = svc.plan_csv(conn)
        origin = (svc.plan_meta(conn) or {}).get("origin", "plan")
    return Response(body, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f"attachment; filename=purchase_plan_{origin}.csv"})


# ---------- รายงาน ----------
@app.get("/reports", response_class=HTMLResponse)
def reports_page(request: Request):
    with session() as conn:
        return page(request, "reports", {"research": svc.research_results(), "model": svc.model_info()}, conn)


# ---------- การตั้งค่า ----------
@app.get("/settings", response_class=HTMLResponse)
def settings_page(request: Request):
    with session() as conn:
        ctx = {"suppliers": svc.suppliers(conn), "products": svc.products(conn), "offers": svc.offers(conn),
               "capacity": svc.capacity(conn), "store": get_setting(conn, "store_name", "")}
        return page(request, "settings", ctx, conn)


@app.post("/settings/general")
async def settings_general(request: Request):
    form = await request.form()
    cap = to_float(form.get("capacity"), -1)
    if cap <= 0:
        return back("/settings", "ความจุพื้นที่ต้องมากกว่า 0", "error")
    with session() as conn:
        set_setting(conn, "capacity", cap)
        set_setting(conn, "store_name", str(form.get("store_name", "")).strip()[:80] or "ร้านของฉัน")
        svc.clear_plan(conn)
    return back("/settings", "บันทึกข้อมูลร้านและความจุแล้ว")


@app.post("/settings/suppliers")
async def settings_suppliers(request: Request):
    form = await request.form()
    with session() as conn:
        errors = []
        for s in svc.suppliers(conn):
            sid = s["supplier_id"]
            lead, ship = to_float(form.get(f"lead_{sid}"), -1), to_float(form.get(f"ship_{sid}"), -1)
            if not (1 <= lead <= 7 and lead == int(lead)):
                errors.append(f"{sid}: ระยะเวลาส่งต้องเป็นจำนวนเต็ม 1-7 วัน")
            if ship < 0:
                errors.append(f"{sid}: ค่าขนส่งต้องไม่ติดลบ")
            if not errors:
                conn.execute("UPDATE suppliers SET name=?, lead_days=?, shipping_cost=?, distance_km=? WHERE supplier_id=?",
                             (str(form.get(f"name_{sid}", sid)).strip()[:80] or sid, int(lead), ship,
                              max(to_float(form.get(f"dist_{sid}"), 0), 0), sid))
            for p in svc.products(conn):
                i = p["item_id"]
                price, moq = str(form.get(f"price_{sid}_{i}", "")).strip(), str(form.get(f"moq_{sid}_{i}", "")).strip()
                if price == "" and moq == "":
                    conn.execute("DELETE FROM offers WHERE supplier_id=? AND item_id=?", (sid, i))
                    continue
                pv, mv = to_float(price, -1), to_float(moq or "1", -1)
                if pv < 0 or mv < 1 or mv != int(mv):
                    errors.append(f"{sid}/{i}: ราคาต้องไม่ติดลบ และขั้นต่ำเป็นจำนวนเต็ม ≥ 1")
                    continue
                conn.execute("INSERT INTO offers VALUES(?,?,?,?) ON CONFLICT(supplier_id, item_id) "
                             "DO UPDATE SET price=excluded.price, min_qty=excluded.min_qty", (sid, i, pv, int(mv)))
        if errors:
            conn.rollback()
            return back("/settings", "บันทึกไม่สำเร็จ: " + "; ".join(errors[:4]), "error")
        svc.clear_plan(conn)
    return back("/settings", "บันทึกผู้จำหน่ายและราคาแล้ว")


@app.post("/settings/reset")
def settings_reset():
    seed_demo()
    with session() as conn:
        svc.run_forecast(conn)
    return back("/settings", "คืนค่าข้อมูลตัวอย่าง (M5 ร้าน CA_1) เรียบร้อย")


# ---------- อัปโหลด ----------
@app.get("/upload", response_class=HTMLResponse)
def upload_page(request: Request):
    with session() as conn:
        n = conn.execute("SELECT COUNT(*) AS n, COUNT(DISTINCT item_id) AS i, MIN(date) AS a, MAX(date) AS b "
                         "FROM sales").fetchone()
        return page(request, "upload", {"current": dict(n), "errors": [], "result": None, "mode": "append",
                                         "update_stock": True}, conn)


@app.post("/upload", response_class=HTMLResponse)
async def upload_post(request: Request, file: UploadFile = File(...)):
    form = await request.form()
    mode = "replace" if form.get("mode") == "replace" else "append"
    update_stock = form.get("update_stock") == "1"
    raw = await file.read()
    df, errors = await run_in_threadpool(svc.read_upload, raw, svc.MIN_HISTORY if mode == "replace" else 1)
    if df is not None and mode == "append":
        with session() as conn:
            errors = svc.check_append(conn, df)
        if errors:
            df = None
    result = None
    if df is not None:
        def work():
            with session() as c:
                return svc.replace_sales(c, df) if mode == "replace" else svc.append_sales(c, df, update_stock)
        result = await run_in_threadpool(work)
        result["filename"] = file.filename
        result["notes"] = df.attrs.get("notes", [])
    with session() as conn:
        n = conn.execute("SELECT COUNT(*) AS n, COUNT(DISTINCT item_id) AS i, MIN(date) AS a, MAX(date) AS b "
                         "FROM sales").fetchone()
        return page(request, "upload", {"current": dict(n), "errors": errors, "result": result,
                                         "filename": file.filename, "mode": mode,
                                         "update_stock": update_stock}, conn)


@app.get("/upload/demo-next.csv")
def upload_demo_next():
    with session() as conn:
        df = svc.demo_next_day(conn)
    if df is None:
        return back("/upload", "ไม่มียอดขายจริงของวันถัดไปในข้อมูล M5 แล้ว (ข้อมูลตัวอย่างมีถึง 22 พ.ค. 2016)", "error")
    day = df["date"].iloc[0]
    return Response("\ufeff" + df.to_csv(index=False), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f"attachment; filename=sales_{day}.csv"})


@app.get("/upload/sample.csv")
def upload_sample():
    with session() as conn:
        df = svc.sales_df(conn)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return Response("\ufeff" + df[["date", "item_id", "sales"]].to_csv(index=False), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": "attachment; filename=sales_current.csv"})


@app.get("/healthz")
def healthz():
    return {"ok": True, "time": datetime.now().isoformat(timespec="seconds")}


@app.get("/ping")
def ping():
    """ให้ตัวปลุกเว็บเรียกเป็นระยะ: แตะฐานข้อมูลด้วย เพื่อไม่ให้ Supabase แผนฟรีถูกพักเพราะไม่มีการใช้งาน"""
    with session() as conn:
        n = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
    return {"ok": True, "products": n}


templates.env.filters["tojson_safe"] = lambda v: json.dumps(v, ensure_ascii=False)
