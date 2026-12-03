"""ตรรกะของเว็บแอป: พยากรณ์ด้วยโมเดลที่บันทึกไว้ สถานะสต็อก วางแผนจัดซื้อ และอ่านผลการทดลอง

หน้าเว็บเรียกฟังก์ชันในไฟล์นี้เท่านั้น ส่วนโมเดลและตัวแก้ปัญหาจัดซื้อใช้โค้ดเดียวกับการทดลองใน src/
"""
from __future__ import annotations

import io
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd

from .db import PROJECT_ROOT, get_setting, set_setting

sys.path.insert(0, str(PROJECT_ROOT / "src"))
from forecast.predict import forecast as model_forecast  # noqa: E402
from forecast.predict import load_model, validate_sales  # noqa: E402
from purchase.policies import plan_quantity, solve_plan  # noqa: E402
from purchase.scenario import InboundOrder, Offer, Product, Scenario, Supplier, check_scenario  # noqa: E402

HORIZON = 14
MIN_HISTORY = 56
MODEL_KIND = "lightgbm"
OUTPUTS = PROJECT_ROOT / "outputs"
CAT_TH = {"FOODS": "อาหาร", "HOBBIES": "งานอดิเรก", "HOUSEHOLD": "ของใช้ในบ้าน"}
STATUS = {"ok": ("ปกติ", "success"), "low": ("ใกล้หมด", "warning"), "critical": ("วิกฤต", "danger"),
          "none": ("ไม่มีพยากรณ์", "neutral")}


def category_of(item_id: str) -> str:
    head = str(item_id).split("_")[0]
    return head if head in CAT_TH else "OTHER"


def category_th(cat: str) -> str:
    return CAT_TH.get(cat, "อื่น ๆ")


# ---------------------------------------------------------------------------
# อ่านข้อมูล
# ---------------------------------------------------------------------------
def today(conn) -> pd.Timestamp | None:
    d = conn.execute("SELECT MAX(date) AS d FROM sales").fetchone()["d"]
    return pd.Timestamp(d) if d else None


def sales_df(conn, since: str | None = None) -> pd.DataFrame:
    q = "SELECT date, item_id, qty AS sales FROM sales"
    args: tuple = ()
    if since:
        q += " WHERE date >= ?"
        args = (since,)
    df = pd.read_sql_query(q + " ORDER BY item_id, date", conn, params=args)
    df["date"] = pd.to_datetime(df["date"])
    return df


def products(conn) -> list[dict]:
    rows = [dict(r) for r in conn.execute("SELECT * FROM products ORDER BY item_id")]
    for r in rows:
        r["category_th"] = category_th(r["category"])
        r["label"] = r["name"] or r["item_id"]
    return rows


def suppliers(conn) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM suppliers ORDER BY supplier_id")]


def offers(conn) -> dict[tuple[str, str], dict]:
    return {(r["supplier_id"], r["item_id"]): dict(r) for r in conn.execute("SELECT * FROM offers")}


def inbound(conn) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM inbound ORDER BY arrival_date, item_id")]


def capacity(conn) -> float:
    return float(get_setting(conn, "capacity", "0"))


# ---------------------------------------------------------------------------
# พยากรณ์
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def model():
    return load_model(MODEL_KIND)


def run_forecast(conn) -> list[str]:
    """พยากรณ์ 14 วันถัดจากวันล่าสุดของทุกสินค้า บันทึกลงตาราง forecasts คืนรายการปัญหา (ว่าง = สำเร็จ)"""
    sales = sales_df(conn)
    if sales.empty:
        return ["ยังไม่มีข้อมูลยอดขาย กรุณาอัปโหลดไฟล์ CSV"]
    problems = validate_sales(sales, MIN_HISTORY)
    if problems:
        return problems
    last = sales.groupby("item_id")["date"].max()
    if last.nunique() != 1:
        late = ", ".join(last[last != last.max()].index[:5])
        return [f"ทุกสินค้าต้องมีข้อมูลถึงวันล่าสุดเดียวกัน ({last.max().date()}) แต่สินค้าเหล่านี้ไม่ถึง: {late}"]
    m, _ = model()
    fc = model_forecast(m, sales, HORIZON, MIN_HISTORY)
    conn.execute("DELETE FROM forecasts")
    conn.executemany("INSERT INTO forecasts VALUES(?,?,?,?,?)",
                     [(r.item_id, r.origin.strftime("%Y-%m-%d"), int(r.h), r.date.strftime("%Y-%m-%d"),
                       float(r.forecast)) for r in fc.itertuples()])
    set_setting(conn, "forecast_at", datetime.now().strftime("%Y-%m-%d %H:%M"))
    return []


def forecast_df(conn) -> pd.DataFrame:
    df = pd.read_sql_query("SELECT item_id, origin, h, date, qty AS forecast FROM forecasts ORDER BY item_id, h", conn)
    df["date"] = pd.to_datetime(df["date"])
    return df


def forecast_matrix(conn, items: list[str]) -> tuple[np.ndarray, list[str]]:
    """คืน (n, 14) ของพยากรณ์ล่าสุด และรายการสินค้าที่ไม่มีพยากรณ์ที่ตรงกับวันล่าสุด"""
    fc = forecast_df(conn)
    t = today(conn)
    fc = fc[fc["origin"] == (t.strftime("%Y-%m-%d") if t is not None else "")]
    piv = fc.pivot(index="item_id", columns="h", values="forecast") if not fc.empty else pd.DataFrame()
    missing = [i for i in items if i not in piv.index]
    mat = np.array([piv.loc[i].to_numpy() if i in piv.index else np.zeros(HORIZON) for i in items], dtype=float)
    return mat.reshape(len(items), HORIZON), missing


_backtest_cache: dict = {}


def backtest(conn) -> pd.DataFrame:
    """ย้อนพยากรณ์จากวันที่ (ล่าสุด - 14) แล้วเทียบกับยอดขายจริง 14 วันล่าสุด (โมเดลไม่เห็นยอดช่วงนั้น)"""
    t = today(conn)
    key = (str(t), get_setting(conn, "data_version", "0"))
    if key in _backtest_cache:
        return _backtest_cache[key]
    sales = sales_df(conn, since=(t - pd.Timedelta(days=500)).strftime("%Y-%m-%d"))
    origin = t - pd.Timedelta(days=HORIZON)
    hist = sales[sales["date"] <= origin]
    out = pd.DataFrame(columns=["item_id", "date", "h", "forecast", "actual"])
    if not hist.empty and not validate_sales(hist, MIN_HISTORY) and hist.groupby("item_id")["date"].max().nunique() == 1:
        m, _ = model()
        fc = model_forecast(m, hist, HORIZON, MIN_HISTORY)
        out = fc.merge(sales.rename(columns={"sales": "actual"}), on=["item_id", "date"], how="left")
        out = out[["item_id", "date", "h", "forecast", "actual"]]
    _backtest_cache.clear()
    _backtest_cache[key] = out
    return out


def chart_series(conn, item: str | None, days_back: int = 42) -> dict:
    """ข้อมูลกราฟ: ยอดจริงย้อนหลัง, พยากรณ์ย้อนหลัง 14 วัน (ทดสอบ), พยากรณ์ 14 วันข้างหน้า (รวมทุกสินค้าถ้า item=None)"""
    t = today(conn)
    if t is None:
        return {"labels": [], "actual": [], "backtest": [], "forecast": []}
    start = t - pd.Timedelta(days=days_back - 1)
    sales = sales_df(conn, since=start.strftime("%Y-%m-%d"))
    fc, bt = forecast_df(conn), backtest(conn)
    if item:
        sales, fc, bt = sales[sales["item_id"] == item], fc[fc["item_id"] == item], bt[bt["item_id"] == item]
    actual = sales.groupby("date")["sales"].sum()
    fut = fc.groupby("date")["forecast"].sum()
    back = bt.groupby("date")["forecast"].sum()
    dates = pd.date_range(start, t + pd.Timedelta(days=HORIZON))

    def pick(s, d):
        return round(float(s[d]), 2) if d in s.index else None

    fut_line = [pick(fut, d) for d in dates]
    if fut_line and t in actual.index and any(v is not None for v in fut_line):
        fut_line[dates.get_loc(t)] = float(actual[t])         # เชื่อมเส้นพยากรณ์ต่อจากวันล่าสุด
    return {
        "labels": [d.strftime("%Y-%m-%d") for d in dates],
        "actual": [pick(actual, d) for d in dates],
        "backtest": [pick(back, d) for d in dates],
        "forecast": fut_line,
        "today": t.strftime("%Y-%m-%d"),
    }


def backtest_metrics(bt: pd.DataFrame, item: str | None = None) -> dict | None:
    d = bt.dropna(subset=["actual"])
    if item:
        d = d[d["item_id"] == item]
    if d.empty:
        return None
    err = d["forecast"] - d["actual"]
    return {"mae": float(err.abs().mean()), "bias": float(err.mean()), "n": len(d),
            "actual_sum": float(d["actual"].sum()), "forecast_sum": float(d["forecast"].sum())}


# ---------------------------------------------------------------------------
# สถานะสต็อก
# ---------------------------------------------------------------------------
def stock_status(conn) -> list[dict]:
    """ประเมินว่าสต็อก + ของระหว่างขนส่ง พอขายได้กี่วันตามพยากรณ์ (ยังไม่นับคำสั่งซื้อใหม่)

    วิกฤต: ของจะหมดก่อนหรือภายในระยะเวลาส่งที่เร็วที่สุดของสินค้านั้น (สั่งวันนี้ก็มาไม่ทัน)
    ใกล้หมด: ของจะหมดภายใน 7 วัน
    """
    prods = products(conn)
    t = today(conn)
    items = [p["item_id"] for p in prods]
    mat, missing = forecast_matrix(conn, items)
    sups = {s["supplier_id"]: s for s in suppliers(conn)}
    offs = offers(conn)
    inb = inbound(conn)
    rows = []
    for k, p in enumerate(prods):
        i = p["item_id"]
        leads = [sups[s]["lead_days"] for (s, it) in offs if it == i and s in sups]
        min_lead = min(leads) if leads else None
        arr = np.zeros(HORIZON + 1)
        inbound_qty = 0
        for o in inb:
            if o["item_id"] != i:
                continue
            inbound_qty += o["qty"]
            tau = (pd.Timestamp(o["arrival_date"]) - t).days if t is not None else 0
            arr[min(max(tau, 0), HORIZON)] += o["qty"]
        row = {**p, "inbound_qty": inbound_qty, "min_lead": min_lead, "has_offer": bool(leads),
               "forecast_14": None, "forecast_7": None, "cover_days": None, "status": "none"}
        if i not in missing:
            d = mat[k]
            avail, cover = p["stock"] + arr[0], HORIZON
            for tau in range(1, HORIZON + 1):
                avail += arr[tau] - d[tau - 1]
                if avail < -1e-9:
                    cover = tau - 1
                    break
            row.update(forecast_14=float(d.sum()), forecast_7=float(d[:7].sum()), cover_days=cover)
            if min_lead is not None and cover < min_lead:
                row["status"] = "critical"
            elif cover < 7:
                row["status"] = "low"
            else:
                row["status"] = "ok"
        row["status_label"], row["status_color"] = STATUS[row["status"]]
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# วางแผนจัดซื้อ
# ---------------------------------------------------------------------------
@dataclass
class PlanInput:
    scenario: Scenario
    inbound: list[InboundOrder]
    demand: np.ndarray            # พยากรณ์ (ไม่รวมค่าเผื่อ) ใช้ประเมินต้นทุนที่คาดไว้
    warnings: list[str]
    errors: list[str]


def build_plan_input(conn) -> PlanInput:
    t = today(conn)
    warnings, errors = [], []
    if t is None:
        return PlanInput(None, [], np.zeros((0, HORIZON)), [], ["ยังไม่มีข้อมูลยอดขาย"])
    prods = products(conn)
    offs = offers(conn)
    sold = {it for (_, it) in offs}
    mat, missing = forecast_matrix(conn, [p["item_id"] for p in prods])
    keep = []
    for k, p in enumerate(prods):
        if p["item_id"] in missing:
            warnings.append(f"{p['item_id']}: ไม่มีพยากรณ์ล่าสุด จึงไม่อยู่ในแผน")
        elif p["item_id"] not in sold:
            warnings.append(f"{p['item_id']}: ยังไม่มีผู้จำหน่ายขาย (ตั้งค่าที่หน้า 'การตั้งค่า') จึงไม่อยู่ในแผน")
        else:
            keep.append(k)
    items = [prods[k]["item_id"] for k in keep]
    product_objs = tuple(Product(p["item_id"], p["space"], p["holding_cost"], p["shortage_cost"], p["stock"])
                         for p in (prods[k] for k in keep))
    sup_objs = []
    for s in suppliers(conn):
        o = tuple(Offer(i, offs[(s["supplier_id"], i)]["price"], offs[(s["supplier_id"], i)]["min_qty"])
                  for i in items if (s["supplier_id"], i) in offs)
        sup_objs.append(Supplier(s["supplier_id"], s["name"], s["lead_days"], s["shipping_cost"], s["distance_km"], o))
    inb = []
    for o in inbound(conn):
        tau = (pd.Timestamp(o["arrival_date"]) - t).days
        if o["item_id"] not in items:
            continue
        if tau <= 0:
            warnings.append(f"คำสั่งซื้อ {o['item_id']} จำนวน {o['qty']} ถึงกำหนดรับ {o['arrival_date']} แล้ว "
                            f"กรุณากด 'รับเข้าแล้ว' ในหน้าจัดการสินค้า (ยังไม่นับในแผน)")
            continue
        inb.append(InboundOrder(o["item_id"], o["supplier_id"], o["qty"], -1, tau))
    sc = Scenario("หน้าร้าน", capacity(conn), product_objs, tuple(sup_objs), tuple(inb))
    if not items:
        errors.append("ไม่มีสินค้าที่วางแผนได้ (ต้องมีพยากรณ์และมีผู้จำหน่ายอย่างน้อย 1 ราย)")
    else:
        errors += check_scenario(sc)
    return PlanInput(sc, inb, mat[keep].reshape(len(keep), HORIZON), warnings, errors)


def project(sc: Scenario, inb: list[InboundOrder], lines: pd.DataFrame, demand: np.ndarray) -> dict:
    """ประเมินสต็อกรายวันตามแผนเทียบกับพยากรณ์: ต้นทุน 4 ส่วน การขาด และพื้นที่ที่ใช้ ณ ทุกวันสั่ง"""
    items = sc.item_ids
    n = len(items)
    idx = {i: k for k, i in enumerate(items)}
    space = np.array([p.space for p in sc.products])
    I = np.array([p.initial_stock for p in sc.products], dtype=float)
    arr = np.zeros((n, HORIZON + 1))
    pending = []                                   # (item, qty, placed_t, arrival_t)
    for o in inb:
        if o.arrival_day <= HORIZON:
            arr[idx[o.item_id], o.arrival_day] += o.qty
        pending.append((idx[o.item_id], o.qty, -1, o.arrival_day))
    for r in lines.itertuples():
        if r.arrival_t <= HORIZON:
            arr[idx[r.item_id], r.arrival_t] += r.qty
        pending.append((idx[r.item_id], r.qty, r.t, r.arrival_t))
    hold = np.array([p.holding_cost for p in sc.products])
    short = np.array([p.shortage_cost for p in sc.products])
    holding = shortage = short_units = 0.0
    daily = []
    on_hand_end = {0: I.copy()}
    for tau in range(1, HORIZON + 1):
        I = I + arr[:, tau]
        sold = np.minimum(I, demand[:, tau - 1])
        u = demand[:, tau - 1] - sold
        I = I - sold
        on_hand_end[tau] = I.copy()
        holding += float(hold @ I)
        shortage += float(short @ u)
        short_units += float(u.sum())
        daily.append({"tau": tau, "stock_units": float(I.sum()), "short_units": float(u.sum())})
    # พื้นที่ ณ ปลายวันสั่ง t = สต็อก + ของที่สั่งแล้วยังไม่ถึง (ตรงกับเงื่อนไขในตัวแก้ปัญหา)
    space_pct = []
    for t in range(HORIZON):
        used = float(space @ on_hand_end[t]) + sum(space[i] * q for i, q, pt, at in pending if pt <= t < at)
        space_pct.append(100 * used / sc.capacity if sc.capacity else 0.0)
    purchase = float((lines["qty"] * lines["unit_price"]).sum()) if not lines.empty else 0.0
    ship_cost = {s.supplier_id: s.shipping_cost for s in sc.suppliers}
    trips = lines[["supplier_id", "t"]].drop_duplicates() if not lines.empty else lines
    shipping = float(sum(ship_cost[s] for s in trips["supplier_id"])) if not lines.empty else 0.0
    return {
        "cost": {"purchase": purchase, "shipping": shipping, "holding": holding, "shortage": shortage,
                 "total": purchase + shipping + holding + shortage},
        "short_units": short_units, "demand_units": float(demand.sum()),
        "space_pct": space_pct, "daily": daily, "trips": int(len(trips)),
        "end_stock": float(I.sum()),
    }


def run_plan(conn, safety_k: float, time_limit: float = 10.0) -> tuple[list[str], list[str]]:
    """คำนวณแผนจัดซื้อ 14 วัน บันทึกผล คืน (errors, warnings)"""
    pi = build_plan_input(conn)
    if pi.errors:
        return pi.errors, pi.warnings
    sc = pi.scenario
    demand = plan_quantity(pi.demand, safety_k)
    on_hand = {p.item_id: p.initial_stock for p in sc.products}
    started = datetime.now()
    plan = solve_plan(sc, on_hand, pi.inbound, 0, demand, HORIZON, time_limit=time_limit, mip_gap=0.01)
    seconds = (datetime.now() - started).total_seconds()
    if plan is None:
        return ["หาแผนที่ทำตามเงื่อนไขทั้งหมดไม่ได้ (เช่น ความจุไม่พอกับของที่สั่งแล้ว) ลองตรวจความจุและคำสั่งซื้อระหว่างขนส่ง"], pi.warnings
    moq = {(s.supplier_id, o.item_id): o.min_qty for s in sc.suppliers for o in s.offers}
    plan = plan.copy()
    plan["qty"] = [max(int(round(q)), moq[(s, i)]) for q, s, i in zip(plan["qty_exact"], plan["supplier_id"], plan["item_id"])]
    # พื้นที่ต้องตรวจด้วยจำนวนที่ใช้วางแผน (รวมค่าเผื่อ) ชุดเดียวกับตัวแก้ปัญหา ถ้าใช้พยากรณ์ล้วน ของจะดูเหมือนค้าง
    # มากกว่าที่วางแผนไว้ และเตือนพื้นที่เกินทั้งที่แผนไม่ได้เกิน
    space = project(sc, pi.inbound, plan, demand)["space_pct"]
    if max(space, default=0) > 100 + 1e-6:
        # ปัดขึ้นแล้วเกินความจุ -> ปัดลงทุกรายการ (ไม่ต่ำกว่าขั้นต่ำเพราะขั้นต่ำเป็นจำนวนเต็ม) กติกาเดียวกับ round_today_orders
        plan["qty"] = [max(int(math.floor(q + 1e-9)), moq[(s, i)])
                       for q, s, i in zip(plan["qty_exact"], plan["supplier_id"], plan["item_id"])]
        space = project(sc, pi.inbound, plan, demand)["space_pct"]
    proj = project(sc, pi.inbound, plan, pi.demand)       # ต้นทุนและการขาดประเมินจากพยากรณ์
    proj["space_pct"] = space
    warnings = list(pi.warnings)
    if max(proj["space_pct"], default=0) > 100 + 1e-6:
        warnings.append(f"หลังปัดจำนวนเป็นจำนวนเต็ม พื้นที่สูงสุดเป็น {max(proj['space_pct']):.1f}% ของความจุ "
                        "กรุณาลดจำนวนบางรายการก่อนสั่งจริง")
    t0 = today(conn)
    conn.execute("DELETE FROM plan_lines")
    conn.executemany("INSERT INTO plan_lines VALUES(?,?,?,?,?,?,?,?)", [
        (int(r.t), (t0 + pd.Timedelta(days=int(r.t))).strftime("%Y-%m-%d"),
         (t0 + pd.Timedelta(days=int(r.arrival_t))).strftime("%Y-%m-%d"),
         r.item_id, r.supplier_id, int(r.qty), float(r.unit_price), float(r.qty * r.unit_price))
        for r in plan.sort_values(["t", "supplier_id", "item_id"]).itertuples()])
    meta = {"created": datetime.now().strftime("%Y-%m-%d %H:%M"), "origin": t0.strftime("%Y-%m-%d"),
            "safety_k": safety_k, "seconds": round(seconds, 2), "status": plan.attrs.get("status", ""),
            "warnings": warnings, "items": sc.item_ids, **{k: v for k, v in proj.items() if k != "daily"},
            "daily": proj["daily"]}
    set_setting(conn, "plan_meta", json.dumps(meta, ensure_ascii=False))
    set_setting(conn, "safety_k", safety_k)
    return [], warnings


def plan_meta(conn) -> dict | None:
    raw = get_setting(conn, "plan_meta")
    if not raw:
        return None
    meta = json.loads(raw)
    t = today(conn)
    meta["stale"] = t is None or meta.get("origin") != t.strftime("%Y-%m-%d")
    return meta


def plan_lines(conn) -> list[dict]:
    names = {s["supplier_id"]: s["name"] for s in suppliers(conn)}
    labels = {p["item_id"]: p["label"] for p in products(conn)}
    rows = [dict(r) for r in conn.execute("SELECT * FROM plan_lines ORDER BY t, supplier_id, item_id")]
    for r in rows:
        r["supplier_name"] = names.get(r["supplier_id"], r["supplier_id"])
        r["label"] = labels.get(r["item_id"], r["item_id"])
    return rows


def clear_plan(conn) -> None:
    conn.execute("DELETE FROM plan_lines")
    conn.execute("DELETE FROM settings WHERE key = 'plan_meta'")


def confirm_today_orders(conn) -> int:
    """ยืนยันคำสั่งซื้อของวันนี้ (t = 0) ในแผน -> บันทึกเป็นสินค้าระหว่างขนส่ง แล้วล้างแผนเดิม"""
    rows = conn.execute("SELECT * FROM plan_lines WHERE t = 0").fetchall()
    conn.executemany("INSERT INTO inbound(item_id, supplier_id, qty, order_date, arrival_date) VALUES(?,?,?,?,?)",
                     [(r["item_id"], r["supplier_id"], r["qty"], r["order_date"], r["arrival_date"]) for r in rows])
    if rows:
        clear_plan(conn)
    return len(rows)


def plan_csv(conn) -> str:
    rows = plan_lines(conn)
    df = pd.DataFrame(rows, columns=["order_date", "arrival_date", "item_id", "label", "supplier_id", "supplier_name",
                                     "qty", "unit_price", "line_cost"])
    df.columns = ["วันสั่ง", "วันรับของ", "รหัสสินค้า", "ชื่อสินค้า", "รหัสผู้จำหน่าย", "ผู้จำหน่าย", "จำนวน (หน่วย)",
                  "ราคาต่อหน่วย (บาท)", "ค่าสินค้า (บาท)"]
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return "﻿" + buf.getvalue()     # BOM ให้ Excel อ่านภาษาไทยถูก


def forecast_csv(conn) -> str:
    fc = forecast_df(conn)
    fc["date"] = fc["date"].dt.strftime("%Y-%m-%d")
    fc["forecast"] = fc["forecast"].round(2)
    return "﻿" + fc.to_csv(index=False)


# ---------------------------------------------------------------------------
# อัปโหลดยอดขาย
# ---------------------------------------------------------------------------
DATE_HELP = "รองรับ ปี-เดือน-วัน (2016-05-22) หรือ วัน/เดือน/ปี (22/05/2016) ปีเป็น ค.ศ. หรือ พ.ศ. ก็ได้"


def normalize_dates(col: pd.Series) -> tuple[pd.Series, list[str], list[str]]:
    """แปลงวันที่เป็น YYYY-MM-DD คืน (วันที่, ข้อผิดพลาด, หมายเหตุ)

    รูปแบบที่รับ: ปี-เดือน-วัน หรือ ปี/เดือน/วัน และ วัน/เดือน/ปี หรือ วัน-เดือน-ปี (ตัวเลขทั้งหมด อาจมีเวลาต่อท้าย)
    ตัวเลขชุดที่มี 2 ส่วนแรกเป็นวันและเดือนถือเป็น วัน/เดือน/ปี ตามแบบไทยเสมอ ไม่เดาแบบอเมริกัน (เดือน/วัน)
    ปีที่มากกว่า 2400 ถือเป็น พ.ศ. แล้วลบ 543
    """
    txt = col.astype(str).str.strip().str.split(r"[ T]", n=1).str[0]
    ymd = txt.str.extract(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$")
    dmy = txt.str.extract(r"^(\d{1,2})[-/](\d{1,2})[-/](\d{4})$")
    year = ymd[0].fillna(dmy[2])
    month = ymd[1].fillna(dmy[1])
    day = ymd[2].fillna(dmy[0])
    notes = []
    if dmy[0].notna().any():
        notes.append("อ่านวันที่แบบ วัน/เดือน/ปี")
    y = pd.to_numeric(year, errors="coerce")
    if (y > 2400).any():
        notes.append(f"แปลงปี พ.ศ. เป็น ค.ศ. แล้ว {int((y > 2400).sum()):,} แถว")
        y = y.where(y <= 2400, y - 543)
    iso = y.astype("Int64").astype(str) + "-" + month.str.zfill(2) + "-" + day.str.zfill(2)
    dates = pd.to_datetime(iso.where(y.notna()), format="%Y-%m-%d", errors="coerce")
    bad = dates.isna()
    errors = []
    if bad.any():
        examples = ", ".join(f"'{v}'" for v in col[bad].astype(str).unique()[:3])
        errors.append(f"วันที่อ่านไม่ได้ {int(bad.sum()):,} แถว เช่น {examples} — {DATE_HELP}")
    return dates.dt.strftime("%Y-%m-%d"), errors, notes


def read_upload(raw: bytes, min_history: int = MIN_HISTORY) -> tuple[pd.DataFrame | None, list[str]]:
    for enc in ("utf-8-sig", "cp874"):
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=enc, dtype={"item_id": str})
            break
        except UnicodeDecodeError:
            continue
        except Exception as e:  # noqa: BLE001
            return None, [f"อ่านไฟล์ CSV ไม่ได้: {e}"]
    else:
        return None, ["อ่านไฟล์ไม่ได้ (ต้องเป็น CSV แบบ UTF-8)"]
    df.columns = [str(c).strip().lower() for c in df.columns]
    if df.empty:
        return None, ["ไฟล์ไม่มีข้อมูล"]
    notes = []
    if "date" in df.columns:
        df["date"], date_errors, notes = normalize_dates(df["date"])
        if date_errors:
            return None, date_errors
    errors = validate_sales(df, min_history)
    if not errors:
        sales = pd.to_numeric(df["sales"])
        if (sales != np.floor(sales)).any():
            errors.append(f"จำนวนขายต้องเป็นจำนวนเต็ม พบทศนิยม {int((sales != np.floor(sales)).sum())} แถว")
        last = pd.to_datetime(df["date"]).groupby(df["item_id"].astype(str)).max()
        if last.nunique() != 1:
            errors.append("ทุกสินค้าต้องมีข้อมูลถึงวันล่าสุดเดียวกัน: " +
                          ", ".join(f"{i} ถึง {d.date()}" for i, d in last[last != last.max()].head(5).items()))
    if errors:
        return None, errors
    df.attrs["notes"] = notes
    return df, []


def check_append(conn, df: pd.DataFrame) -> list[str]:
    """ไฟล์เพิ่มวันใหม่ต้องเริ่มวันถัดจากวันล่าสุดพอดี ไม่ซ้ำ ไม่เว้นวัน และมีครบทุกสินค้าเดิม (ไม่มีสินค้าใหม่)"""
    t = today(conn)
    if t is None:
        return ["ยังไม่มีข้อมูลเดิม กรุณาใช้โหมด 'แทนที่ข้อมูลทั้งหมด'"]
    dates = pd.to_datetime(df["date"])
    ids = df["item_id"].astype(str).str.strip()
    existing = {r["item_id"] for r in conn.execute("SELECT DISTINCT item_id FROM sales")}
    errors = []
    new_items = sorted(set(ids) - existing)
    if new_items:
        errors.append(f"มีสินค้าที่ยังไม่มีประวัติ {', '.join(new_items[:5])} — สินค้าใหม่ต้องมีประวัติ ≥ {MIN_HISTORY} วัน "
                      "ให้ใช้โหมด 'แทนที่ข้อมูลทั้งหมด'")
    missing = sorted(existing - set(ids))
    if missing:
        errors.append(f"ไม่มีข้อมูลของสินค้า {', '.join(missing[:5])}{' …' if len(missing) > 5 else ''} "
                      "(ทุกสินค้าต้องมีครบทุกวัน วันที่ไม่มีขายให้ใส่ 0)")
    old = dates <= t
    if old.any():
        errors.append(f"มีวันที่ซ้ำกับข้อมูลเดิม (ข้อมูลเดิมถึง {t.date()}) {int(old.sum())} แถว เช่น {dates[old].min().date()}")
    first = dates.groupby(ids).min()
    gap = first[first > t + pd.Timedelta(days=1)]
    if len(gap):
        errors.append(f"ข้อมูลใหม่ต้องเริ่มวันที่ {(t + pd.Timedelta(days=1)).date()} แต่ "
                      + ", ".join(f"{i} เริ่ม {d.date()}" for i, d in gap.head(5).items()) + " (ขาดช่วง)")
    return errors


def append_sales(conn, df: pd.DataFrame, update_stock: bool = True) -> dict:
    """เพิ่มยอดขายวันใหม่ต่อท้าย ถ้า update_stock: เดินสต็อกทีละวัน รับของที่ถึงกำหนดต้นวัน แล้วหักยอดขาย"""
    d = pd.DataFrame({"date": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"),
                      "item_id": df["item_id"].astype(str).str.strip(),
                      "qty": pd.to_numeric(df["sales"]).astype(int)}).sort_values(["date", "item_id"])
    conn.executemany("INSERT INTO sales VALUES(?,?,?)", d.itertuples(index=False, name=None))
    received, oversold = [], {}
    if update_stock:
        stock = {r["item_id"]: r["stock"] for r in conn.execute("SELECT item_id, stock FROM products")}
        for day, g in d.groupby("date"):
            for o in conn.execute("SELECT * FROM inbound WHERE arrival_date <= ? ORDER BY arrival_date", (day,)).fetchall():
                stock[o["item_id"]] = stock.get(o["item_id"], 0) + o["qty"]
                received.append({"item_id": o["item_id"], "qty": o["qty"], "date": day})
                conn.execute("DELETE FROM inbound WHERE id = ?", (o["id"],))
            for r in g.itertuples():
                have = stock.get(r.item_id, 0)
                if r.qty > have:
                    oversold[r.item_id] = oversold.get(r.item_id, 0) + r.qty - have
                stock[r.item_id] = max(have - r.qty, 0)
        conn.executemany("UPDATE products SET stock = ? WHERE item_id = ?", [(v, k) for k, v in stock.items()])
    set_setting(conn, "data_version", int(get_setting(conn, "data_version", "0")) + 1)
    clear_plan(conn)
    problems = run_forecast(conn)
    return {"mode": "append", "rows": len(d), "n_items": d["item_id"].nunique(), "new_items": [],
            "first": d["date"].min(), "last": d["date"].max(), "days": d["date"].nunique(),
            "stock_updated": update_stock, "received": received, "oversold": oversold,
            "sold": int(d["qty"].sum()), "forecast_errors": problems}


def demo_next_day(conn) -> pd.DataFrame | None:
    """ยอดขายจริงของวันถัดไปจาก M5 (สินค้าในระบบ) สำหรับสาธิตการเพิ่มข้อมูลรายวัน คืน None ถ้าไม่มีแล้ว"""
    from .seed import SALES_FILE
    t = today(conn)
    if t is None or not SALES_FILE.exists():
        return None
    items = [r["item_id"] for r in conn.execute("SELECT DISTINCT item_id FROM sales")]
    nxt = t + pd.Timedelta(days=1)
    raw = pd.read_parquet(SALES_FILE, columns=["date", "item_id", "sales"], filters=[("date", "==", nxt)])
    raw = raw[raw["item_id"].isin(items)]
    if len(raw) != len(items):
        return None
    return raw.assign(date=raw["date"].dt.strftime("%Y-%m-%d"))[["date", "item_id", "sales"]].sort_values("item_id")


def replace_sales(conn, df: pd.DataFrame) -> dict:
    """แทนยอดขายทั้งหมดด้วยไฟล์ใหม่ สร้างสินค้าใหม่ที่ยังไม่มี แล้วพยากรณ์ใหม่"""
    d = pd.DataFrame({"date": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"),
                      "item_id": df["item_id"].astype(str).str.strip(),
                      "qty": pd.to_numeric(df["sales"]).astype(int)})
    conn.execute("DELETE FROM sales")
    conn.executemany("INSERT INTO sales VALUES(?,?,?)", d.itertuples(index=False, name=None))
    existing = {r["item_id"] for r in conn.execute("SELECT item_id FROM products")}
    new_items = sorted(set(d["item_id"]) - existing)
    conn.executemany("INSERT INTO products(item_id, category) VALUES(?, ?)",
                     [(i, category_of(i)) for i in new_items])
    set_setting(conn, "data_version", int(get_setting(conn, "data_version", "0")) + 1)
    clear_plan(conn)
    problems = run_forecast(conn)
    return {"mode": "replace", "rows": len(d), "n_items": d["item_id"].nunique(), "new_items": new_items,
            "first": d["date"].min(), "last": d["date"].max(), "forecast_errors": problems}


# ---------------------------------------------------------------------------
# ผลการทดลอง (อ่านจาก outputs/)
# ---------------------------------------------------------------------------
METHOD_TH = {"lightgbm": "LightGBM (ใช้งานจริง)", "ridge": "Ridge", "moving_avg_28": "ค่าเฉลี่ย 28 วัน",
             "weekday_avg_4": "ค่าเฉลี่ยวันเดียวกัน 4 สัปดาห์", "seasonal_naive": "Seasonal naive (ฐาน)"}


def _csv(path) -> pd.DataFrame | None:
    return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else None


@lru_cache(maxsize=1)
def research_results() -> dict:
    d = OUTPUTS / "06_test"
    overall = _csv(d / "metrics_overall_main.csv")
    by_item = _csv(d / "metrics_by_item.csv")
    by_h = _csv(d / "metrics_by_horizon.csv")
    heldout = _csv(d / "metrics_overall_heldout.csv")
    purchase = _csv(OUTPUTS / "08_purchase_test" / "test_table_th.csv")
    adjusted = _csv(OUTPUTS / "08_purchase_test" / "test_adjusted_cost.csv")
    res: dict = {"available": overall is not None}
    if overall is not None:
        res["overall"] = [{**r, "label": METHOD_TH.get(r["method"], r["method"])} for r in overall.to_dict("records")]
        lgbm = overall[overall["method"] == MODEL_KIND].iloc[0]
        res["lgbm"] = {"MAE": float(lgbm["MAE"]), "RMSE": float(lgbm["RMSE"]), "MASE": float(lgbm["MASE"])}
        sn = overall[overall["method"] == "seasonal_naive"]
        if not sn.empty:
            res["lgbm"]["vs_naive_pct"] = 100 * (float(lgbm["MAE"]) / float(sn.iloc[0]["MAE"]) - 1)
    if by_item is not None:
        piv = by_item.pivot(index="item_id", columns="method", values="MASE")
        res["by_item"] = [{"item_id": i, **{m: float(v) for m, v in r.items()}} for i, r in piv.iterrows()]
    if by_h is not None:
        res["by_h"] = {m: g.sort_values("h")["MAE"].round(3).tolist() for m, g in by_h.groupby("method")}
    if heldout is not None:
        res["heldout"] = [{**r, "label": METHOD_TH.get(r["method"], r["method"])} for r in heldout.to_dict("records")]
    if purchase is not None:
        res["purchase"] = purchase.to_dict("records")
        res["purchase_cols"] = purchase.columns.tolist()
    if adjusted is not None:
        res["adjusted"] = adjusted.to_dict("records")
        res["adjusted_cols"] = adjusted.columns.tolist()
    return res


def model_info() -> dict:
    try:
        _, meta = model()
    except FileNotFoundError:
        return {}
    return meta


# ---------------------------------------------------------------------------
# จำลองย้อนหลัง: เทียบแผนจากพยากรณ์ (MILP วางแผนใหม่ทุกวัน) กับการสั่งทุก 7 วัน บนยอดขายจริงช่วงล่าสุด
# ---------------------------------------------------------------------------
import threading  # noqa: E402
from dataclasses import replace as _replace  # noqa: E402

from purchase.experiment import demand_table, history_table, model_forecasts, oracle_forecasts  # noqa: E402
from purchase.policies import ForecastPlanner, PeriodicReview  # noqa: E402
from purchase.scenario import INITIAL_STOCK_DAYS  # noqa: E402
from purchase.simulator import simulate  # noqa: E402

SIM_DAYS_CHOICES = (14, 28, 56)
SIM_POLICIES = [("lightgbm", "LightGBM + MILP (วิธีของระบบ)"), ("periodic", "สั่งทุก 7 วัน (วิธีพื้นฐาน)"),
                ("oracle", "พยากรณ์สมบูรณ์ (ขอบล่างอ้างอิง)")]
_sim_lock = threading.Lock()
_sim_job: dict = {"state": "idle"}


class _Counting:
    """ห่อนโยบายเพื่อนับจำนวนวันที่ตัดสินใจแล้ว (แสดงความคืบหน้าบนหน้าเว็บ)"""

    def __init__(self, policy, job: dict):
        self.policy, self.job, self.name = policy, job, policy.name

    def decide(self, state, sc):
        out = self.policy.decide(state, sc)
        self.job["done"] += 1
        return out


def simulation_inputs(conn, days: int) -> dict:
    """เตรียมข้อมูลจำลอง days วันล่าสุด: สถานการณ์จากการตั้งค่าปัจจุบัน สต็อกเริ่มต้น = ยอดเฉลี่ย 365 วันก่อนเริ่ม x 7"""
    pi = build_plan_input(conn)
    if pi.errors:
        return {"errors": pi.errors}
    t = today(conn)
    start, end = t - pd.Timedelta(days=days - 1), t
    items = pi.scenario.item_ids
    sales = sales_df(conn)
    sales = sales[sales["item_id"].isin(items)]
    first = sales.groupby("item_id")["date"].min()
    late = [i for i in items if first[i] > start - pd.Timedelta(days=MIN_HISTORY)]
    if late:
        return {"errors": [f"ประวัติไม่พอจำลอง {days} วัน (ต้องมียอดขายก่อนวันเริ่มอย่างน้อย {MIN_HISTORY} วัน): "
                           + ", ".join(late[:5])]}
    before = sales[(sales["date"] < start) & (sales["date"] >= start - pd.Timedelta(days=365))]
    mean = before.groupby("item_id")["sales"].mean()
    prods = tuple(_replace(p, initial_stock=int(math.ceil(mean.get(p.item_id, 0) * INITIAL_STOCK_DAYS)))
                  for p in pi.scenario.products)
    sc = _replace(pi.scenario, name="จำลองย้อนหลัง", products=prods, initial_inbound=())
    return {"errors": [], "scenario": sc, "sales": sales, "items": items, "start": start, "end": end,
            "warnings": [w for w in pi.warnings if "คำสั่งซื้อ" not in w]}


def settings_fingerprint(conn) -> str:
    """ลายนิ้วมือของค่าที่การจำลองใช้ (ไม่รวมสต็อกปัจจุบันและชื่อ เพราะการจำลองตั้งสต็อกเริ่มต้นตามกติกาเอง)"""
    import hashlib
    rows = {
        "products": [tuple(r) for r in conn.execute(
            "SELECT item_id, space, holding_cost, shortage_cost FROM products ORDER BY item_id")],
        "suppliers": [tuple(r) for r in conn.execute(
            "SELECT supplier_id, lead_days, shipping_cost FROM suppliers ORDER BY supplier_id")],
        "offers": [tuple(r) for r in conn.execute(
            "SELECT supplier_id, item_id, price, min_qty FROM offers ORDER BY supplier_id, item_id")],
        "capacity": get_setting(conn, "capacity"), "safety_k": get_setting(conn, "safety_k"),
    }
    return hashlib.sha1(json.dumps(rows, default=str).encode()).hexdigest()[:12]


def _run_simulation(days: int, safety_k: float, job: dict, db_path=None) -> None:
    from .db import session as _session
    try:
        with _session(db_path) as conn:
            inp = simulation_inputs(conn, days)
            version = get_setting(conn, "data_version", "0")
            fingerprint = settings_fingerprint(conn)
        if inp["errors"]:
            job.update(state="error", errors=inp["errors"])
            return
        sc, sales, items, start, end = inp["scenario"], inp["sales"], inp["items"], inp["start"], inp["end"]
        origins = pd.date_range(start, end)
        demand = demand_table(sales, items, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        history = history_table(sales, items, end.strftime("%Y-%m-%d"))
        m, _ = model()
        fcs = {"lightgbm": model_forecasts(m, sales, items, origins), "oracle": oracle_forecasts(sales, items, origins)}
        job.update(total=days * 3, done=0)
        results = []
        for kind, label in SIM_POLICIES:
            job["current"] = label
            if kind == "periodic":
                pol = PeriodicReview(history, review_days=7, window=28, safety_k=0.0)
            else:
                fc = fcs[kind]
                pol = ForecastPlanner(kind, lambda d, fc=fc: fc[pd.Timestamp(d)], horizon=HORIZON,
                                      safety_k=safety_k if kind == "lightgbm" else 0.0)
            res = simulate(sc, demand, _Counting(pol, job))
            s = res.summary()
            min_price = {i: min(o.price for s_ in sc.suppliers for o in s_.offers if o.item_id == i) for i in items}
            end_value = sum((res.end_stock[i] + res.end_inbound[i]) * min_price[i] for i in items)
            day_cost = pd.Series(0.0, index=range(days))
            hold = {p.item_id: p.holding_cost for p in sc.products}
            short = {p.item_id: p.shortage_cost for p in sc.products}
            for r in res.daily.itertuples():
                day_cost[r.day] += r.end_stock * hold[r.item_id] + r.short * short[r.item_id]
            if len(res.orders):
                day_cost = day_cost.add(res.orders.groupby("order_day")["line_cost"].sum(), fill_value=0)
                ship = {s_.supplier_id: s_.shipping_cost for s_ in sc.suppliers}
                trips = res.orders[["order_day", "supplier_id"]].drop_duplicates()
                day_cost = day_cost.add(trips.assign(c=trips["supplier_id"].map(ship)).groupby("order_day")["c"].sum(),
                                        fill_value=0)
            results.append({**s, "policy": kind, "label": label, "end_value": round(end_value, 2),
                            "net_cost": round(s["total_cost"] - end_value, 2),
                            "cum_cost": day_cost.cumsum().round(2).tolist(),
                            "failures": getattr(pol, "failures", 0)})
        base = next(r for r in results if r["policy"] == "periodic")
        for r in results:
            r["vs_periodic_pct"] = 100 * (r["total_cost"] / base["total_cost"] - 1) if base["total_cost"] else 0.0
            r["net_vs_periodic_pct"] = 100 * (r["net_cost"] / base["net_cost"] - 1) if base["net_cost"] else 0.0
        out = {"created": datetime.now().strftime("%Y-%m-%d %H:%M"), "start": start.strftime("%Y-%m-%d"),
               "end": end.strftime("%Y-%m-%d"), "days": days, "safety_k": safety_k, "capacity": sc.capacity,
               "n_items": len(items), "data_version": version, "settings": fingerprint, "results": results, "warnings": inp["warnings"],
               "dates": [d.strftime("%Y-%m-%d") for d in origins]}
        with _session(db_path) as conn:
            set_setting(conn, "sim_result", json.dumps(out, ensure_ascii=False))
        job.update(state="done")
    except Exception as e:  # noqa: BLE001  แสดงข้อผิดพลาดบนหน้าเว็บแทนการล้ม
        job.update(state="error", errors=[f"จำลองไม่สำเร็จ: {e}"])


def start_simulation(days: int, safety_k: float, db_path=None, wait: bool = False) -> bool:
    """เริ่มจำลองในเธรดเบื้องหลัง (ครั้งละงานเดียว) คืน False ถ้ามีงานกำลังทำอยู่"""
    with _sim_lock:
        if _sim_job.get("state") == "running":
            return False
        _sim_job.clear()
        _sim_job.update(state="running", done=0, total=days * 3, current="เตรียมข้อมูล", days=days,
                        started=datetime.now().isoformat(timespec="seconds"))
    th = threading.Thread(target=_run_simulation, args=(days, safety_k, _sim_job, db_path), daemon=True)
    th.start()
    if wait:
        th.join()
    return True


def simulation_status() -> dict:
    return dict(_sim_job)


def simulation_result(conn) -> dict | None:
    raw = get_setting(conn, "sim_result")
    if not raw:
        return None
    res = json.loads(raw)
    t = today(conn)
    reasons = []
    if t is None or res["end"] != t.strftime("%Y-%m-%d") or res.get("data_version") != get_setting(conn, "data_version", "0"):
        reasons.append("ข้อมูลยอดขายเปลี่ยน")
    if res.get("settings") != settings_fingerprint(conn):
        reasons.append("การตั้งค่า (ราคา ขั้นต่ำ ผู้จำหน่าย ความจุ ต้นทุนสินค้า หรือค่าเผื่อ k) เปลี่ยน")
    res["stale"] = bool(reasons)
    res["stale_reason"] = " และ".join(reasons)
    return res
