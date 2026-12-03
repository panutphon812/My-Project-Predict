"""วิธีจัดซื้อ 2 แบบ

1. ForecastPlanner : ใช้ผลพยากรณ์ 14 วัน วางแผนด้วยโปรแกรมเชิงเส้นจำนวนเต็มผสม (MILP, ตัวแก้ HiGHS ผ่าน scipy)
                     เลือกผู้จำหน่าย วันสั่ง และจำนวนสั่ง ให้ต้นทุนรวมที่คาดไว้ต่ำสุด แล้วทำตามเฉพาะคำสั่งของวันนี้
                     (rolling horizon: วางแผนใหม่ทุกวัน)
2. PeriodicReview  : สั่งทุก 7 วัน แบบ order-up-to จากค่าเฉลี่ยยอดขาย 28 วันล่าสุด (วิธีพื้นฐานตามขอบเขต)

ทั้งสองวิธีมีค่า safety_k สำหรับเผื่อความไม่แน่นอน: ปริมาณที่ใช้วางแผน = ค่าคาด + k * sqrt(ค่าคาด)
(สมมติความแปรปรวนใกล้ค่าเฉลี่ยแบบ Poisson) ค่า k เลือกจากช่วงตรวจสอบแล้วตรึงไว้
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .scenario import Scenario
from .simulator import OrderLine, State

# forecast_fn(origin_date) -> array (n_items, H) เรียงตาม scenario.item_ids
ForecastFn = Callable[[pd.Timestamp], np.ndarray]


def plan_quantity(expected: np.ndarray, k: float) -> np.ndarray:
    expected = np.clip(expected, 0, None)
    return expected + k * np.sqrt(expected)


# ---------------------------------------------------------------------------
# 1) วางแผนด้วย MILP
# ---------------------------------------------------------------------------
class ForecastPlanner:
    def __init__(self, name: str, forecast_fn: ForecastFn, horizon: int = 14, safety_k: float = 0.0,
                 time_limit: float = 3.0, mip_gap: float = 0.02):
        self.name = name
        self.forecast_fn = forecast_fn
        self.horizon = horizon
        self.safety_k = safety_k
        self.time_limit = time_limit
        self.mip_gap = mip_gap
        self.last_plan: pd.DataFrame | None = None   # แผนทั้ง 14 วันของการวางแผนครั้งล่าสุด (ใช้แสดงในเว็บ)
        self.failures = 0

    def decide(self, state: State, sc: Scenario) -> list[OrderLine]:
        demand = plan_quantity(self.forecast_fn(state.date), self.safety_k)
        plan = solve_plan(sc, state.on_hand, state.inbound, state.day, demand, self.horizon,
                          self.time_limit, self.mip_gap)
        if plan is None:
            self.failures += 1
            self.last_plan = None
            return []
        self.last_plan = plan
        return round_today_orders(plan, state, sc)


def round_today_orders(plan: pd.DataFrame, state: State, sc: Scenario) -> list[OrderLine]:
    """ปัดคำสั่งของวันนี้เป็นจำนวนเต็ม (ปัดตามปกติ ซึ่งไม่ต่ำกว่าขั้นต่ำเพราะขั้นต่ำเป็นจำนวนเต็ม)
    ถ้าปัดแล้วพื้นที่เกินความจุ ให้ปัดลงทุกรายการ และตัดรายการที่ต่ำกว่าขั้นต่ำออก"""
    today = plan[plan["t"] == 0]
    space = {p.item_id: p.space for p in sc.products}
    moq = {(s.supplier_id, o.item_id): o.min_qty for s in sc.suppliers for o in s.offers}
    position = sum(space[i] * (state.on_hand[i] + state.inbound_qty(i)) for i in sc.item_ids)
    lines = [OrderLine(r.item_id, r.supplier_id, int(round(r.qty_exact))) for r in today.itertuples()]
    if position + sum(space[ln.item_id] * ln.qty for ln in lines) > sc.capacity + 1e-9:
        lines = [OrderLine(r.item_id, r.supplier_id, int(math.floor(r.qty_exact + 1e-9))) for r in today.itertuples()]
    return [ln for ln in lines if ln.qty >= moq[(ln.supplier_id, ln.item_id)]]


def solve_plan(sc: Scenario, on_hand: dict[str, int], inbound, day: int, demand: np.ndarray, H: int,
               time_limit: float = 3.0, mip_gap: float = 0.02, integer_qty: bool = False,
               terminal_value: float = 1.0) -> pd.DataFrame | None:
    """แก้ปัญหาวางแผน H วัน คืนตารางคำสั่งซื้อที่วางแผน (t = 0 คือสั่งวันนี้) หรือ None ถ้าแก้ไม่ได้

    integer_qty=False: ให้ q เป็นจำนวนจริงในแผน (y, z ยังเป็น 0/1 จึงยังคุมขั้นต่ำและค่าขนส่งได้ครบ)
    แล้วปัดเฉพาะคำสั่งของวันนี้เป็นจำนวนเต็มใน round_today_orders ช่วยให้แก้เร็วขึ้นประมาณ 10 เท่า
    (ทดลองกับ 14 สินค้า: แบบจำนวนเต็ม 6-10+ วินาที/ครั้ง, แบบผ่อน ~1 วินาที/ครั้ง)

    ตัวแปร: q[i,s,t] จำนวนสั่ง, y[i,s,t] สั่งหรือไม่ (0/1), z[s,t] มีคำสั่งซื้อถึงผู้จำหน่าย s วัน t (0/1)
            I[i,tau] สต็อกปลายวัน, u[i,tau] ยอดขาด  (tau = 1..H คือวัน day+tau)
    เป้าหมาย: min sum(ราคา*q) + sum(ค่าขนส่ง*z) + sum(ค่าเก็บ*I) + sum(ค่าเสียโอกาส*u)
              - sum(มูลค่าสต็อกปลายช่วง * I[i,H])  (terminal_value x ราคาซื้อต่ำสุด)
    เงื่อนไข: ขั้นต่ำ, รวมค่าขนส่งต่อผู้จำหน่ายต่อวัน, สมดุลสต็อก, ยอดขาดไม่เกินความต้องการ,
             พื้นที่ (สต็อก + ระหว่างขนส่ง) ณ ทุกวันสั่ง <= ความจุ
    """
    items = sc.item_ids
    n = len(items)
    idx = {i: k for k, i in enumerate(items)}
    space = np.array([p.space for p in sc.products])
    hold = np.array([p.holding_cost for p in sc.products])
    short = np.array([p.shortage_cost for p in sc.products])
    I0 = np.array([on_hand[i] for i in items], dtype=float)
    fixed_arr = np.zeros((n, H + 1))         # fixed_arr[i, tau] ของที่สั่งแล้วถึงวัน tau
    fixed_after = np.zeros((n, H + 1))       # ของที่สั่งแล้วยังไม่ถึง ณ ปลายวัน t
    for o in inbound:
        tau = o.arrival_day - day
        if 1 <= tau <= H:
            fixed_arr[idx[o.item_id], tau] += o.qty
        for t in range(0, H):
            if tau > t:
                fixed_after[idx[o.item_id], t] += o.qty

    # ---- ดัชนีตัวแปร ----
    q_keys = []   # (i, s_obj, offer, t, arrival_tau)
    for s in sc.suppliers:
        for o in s.offers:
            for t in range(H):
                if t + s.lead_days <= H:
                    q_keys.append((idx[o.item_id], s, o, t, t + s.lead_days))
    nq = len(q_keys)
    z_keys = sorted({(s.supplier_id, t) for _, s, _, t, _ in q_keys})
    z_pos = {k: m for m, k in enumerate(z_keys)}
    off_y, off_z = nq, 2 * nq
    off_I = off_z + len(z_keys)
    off_u = off_I + n * H
    nvar = off_u + n * H

    def vI(i, tau):  # tau 1..H
        return off_I + i * H + (tau - 1)

    def vu(i, tau):
        return off_u + i * H + (tau - 1)

    c = np.zeros(nvar)
    lb = np.zeros(nvar)
    ub = np.full(nvar, np.inf)
    integrality = np.zeros(nvar)
    for m, (i, s, o, t, tau) in enumerate(q_keys):
        c[m] = o.price
        # ไม่มีเหตุให้สั่งเกินความต้องการที่เหลือหลังวันรับของ (ค่าเก็บรักษา > 0) ยกเว้นต้องสั่งตามขั้นต่ำ
        # ขอบบนที่แคบช่วยให้ตัวแก้ MILP เร็วขึ้นมาก
        remaining = math.ceil(float(demand[i, tau - 1:].sum()) - 1e-9)
        ub[m] = min(math.floor(sc.capacity / space[i]), max(remaining, o.min_qty))
        integrality[m] = 1 if integer_qty else 0
        ub[off_y + m] = 1
        integrality[off_y + m] = 1
    for (sid, t), m in z_pos.items():
        c[off_z + m] = next(s.shipping_cost for s in sc.suppliers if s.supplier_id == sid)
        ub[off_z + m] = 1
        integrality[off_z + m] = 1
    # มูลค่าสต็อกปลายช่วงวางแผน: สินค้าไม่หมดอายุและยังขายต่อได้หลังวันที่ H จึงไม่ควรถือว่าไร้ค่า
    # ให้เครดิตเท่าราคาซื้อต่ำสุดของสินค้านั้น ป้องกันการวางแผนสายตาสั้น (เลี่ยงผู้จำหน่ายราคาถูกที่ส่งช้า)
    terminal = np.zeros(n)
    for s in sc.suppliers:
        for o in s.offers:
            i = idx[o.item_id]
            terminal[i] = o.price if terminal[i] == 0 else min(terminal[i], o.price)
    terminal *= terminal_value
    for i in range(n):
        for tau in range(1, H + 1):
            c[vI(i, tau)] = hold[i]
            c[vu(i, tau)] = short[i]
            ub[vu(i, tau)] = demand[i, tau - 1]
        c[vI(i, H)] -= terminal[i]

    rows, cols, vals, clb, cub = [], [], [], [], []
    r = 0

    def add(entries, lo, hi):
        nonlocal r
        for col, v in entries:
            rows.append(r); cols.append(col); vals.append(v)
        clb.append(lo); cub.append(hi)
        r += 1

    for m, (i, s, o, t, _) in enumerate(q_keys):
        add([(m, 1.0), (off_y + m, -o.min_qty)], 0, np.inf)              # q >= ขั้นต่ำ * y
        add([(m, 1.0), (off_y + m, -ub[m])], -np.inf, 0)                  # q <= M * y
        add([(off_y + m, 1.0), (off_z + z_pos[(s.supplier_id, t)], -1.0)], -np.inf, 0)  # y <= z

    arrive = {}  # (i, tau) -> list of q index
    placed_upto = {}  # (i, t) -> q index ที่สั่งภายในวัน t และยังไม่ถึงปลายวัน t
    for m, (i, s, o, t, tau) in enumerate(q_keys):
        arrive.setdefault((i, tau), []).append(m)
        for tt in range(t, min(tau, H)):
            placed_upto.setdefault((i, tt), []).append(m)

    for i in range(n):
        for tau in range(1, H + 1):
            # I[tau] - I[tau-1] - sum q(arrive tau) - u[tau] = fixed_arr - D
            e = [(vI(i, tau), 1.0), (vu(i, tau), -1.0)] + [(m, -1.0) for m in arrive.get((i, tau), [])]
            rhs = fixed_arr[i, tau] - demand[i, tau - 1]
            if tau > 1:
                e.append((vI(i, tau - 1), -1.0))
            else:
                rhs += I0[i]
            add(e, rhs, rhs)

    for t in range(H):
        # sum_i space * (I[t] + ระหว่างขนส่งเดิม + q ที่สั่งแล้วยังไม่ถึง) <= ความจุ
        e = []
        const = float(np.sum(space * fixed_after[:, t]))
        for i in range(n):
            if t == 0:
                const += space[i] * I0[i]
            else:
                e.append((vI(i, t), space[i]))
            e += [(m, space[i]) for m in placed_upto.get((i, t), [])]
        add(e, -np.inf, sc.capacity - const)

    A = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    res = milp(c, constraints=LinearConstraint(A, clb, cub), integrality=integrality,
               bounds=Bounds(lb, ub), options={"time_limit": time_limit, "mip_rel_gap": mip_gap, "disp": False})
    if res.x is None:
        return None
    x = res.x
    out = []
    for m, (i, s, o, t, tau) in enumerate(q_keys):
        if x[off_y + m] > 0.5 and x[m] > 1e-6:
            out.append({"t": t, "item_id": items[i], "supplier_id": s.supplier_id, "qty": int(round(x[m])),
                        "qty_exact": float(x[m]), "arrival_t": tau, "unit_price": o.price})
    plan = pd.DataFrame(out, columns=["t", "item_id", "supplier_id", "qty", "qty_exact", "arrival_t", "unit_price"])
    plan.attrs["objective"] = float(res.fun)
    plan.attrs["status"] = res.message
    return plan


# ---------------------------------------------------------------------------
# 2) สั่งทุก 7 วัน (วิธีพื้นฐาน)
# ---------------------------------------------------------------------------
class PeriodicReview:
    """ทุก review_days วัน: เป้าหมาย = ค่าเฉลี่ย 28 วัน x (ระยะส่ง + รอบทบทวน) + เผื่อ
    จำนวนสั่ง = เป้าหมาย - (สต็อก + ระหว่างขนส่ง) ปัดขึ้น และอย่างน้อยเท่าขั้นต่ำ
    ผู้จำหน่าย: ราคาต่อหน่วยต่ำสุดของสินค้านั้น (เสมอกันเลือกระยะส่งสั้นกว่า) กำหนดก่อนทดสอบ
    ถ้าเกินความจุ ลดทุกรายการตามสัดส่วนเท่ากัน และตัดรายการที่เหลือต่ำกว่าขั้นต่ำ
    """

    def __init__(self, history: pd.DataFrame, review_days: int = 7, window: int = 28, safety_k: float = 0.0,
                 name: str = "สั่งทุก 7 วัน"):
        self.name = name
        self.history = history          # ยอดขายจริงรายวัน (index วันที่, columns สินค้า) ใช้ถึงวันปัจจุบันเท่านั้น
        self.review_days = review_days
        self.window = window
        self.safety_k = safety_k

    @staticmethod
    def choose_supplier(sc: Scenario, item_id: str):
        cands = [(s.offer(item_id).price, s.lead_days, s) for s in sc.suppliers if s.offer(item_id)]
        return min(cands, key=lambda x: (x[0], x[1]))[2]

    def decide(self, state: State, sc: Scenario) -> list[OrderLine]:
        if state.day % self.review_days != 0:
            return []
        hist = self.history.loc[:state.date].tail(self.window)
        lines, space = [], {p.item_id: p.space for p in sc.products}
        for i in sc.item_ids:
            s = self.choose_supplier(sc, i)
            cover = s.lead_days + self.review_days
            expected = hist[i].mean() * cover
            target = float(plan_quantity(np.array([expected]), self.safety_k)[0])
            need = target - state.on_hand[i] - state.inbound_qty(i)
            if need > 0:
                q = max(math.ceil(need), s.offer(i).min_qty)
                lines.append(OrderLine(i, s.supplier_id, q))
        position = sum(space[i] * (state.on_hand[i] + state.inbound_qty(i)) for i in sc.item_ids)
        room = sc.capacity - position
        new = sum(space[ln.item_id] * ln.qty for ln in lines)
        if new > room:
            f = max(room, 0) / new
            scaled = []
            for ln in lines:
                q = math.floor(ln.qty * f)
                s = next(x for x in sc.suppliers if x.supplier_id == ln.supplier_id)
                if q >= s.offer(ln.item_id).min_qty:
                    scaled.append(OrderLine(ln.item_id, ln.supplier_id, q))
            lines = scaled
        return lines
