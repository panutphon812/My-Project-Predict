"""จำลองสต็อกรายวัน

ลำดับเหตุการณ์ในแต่ละวัน d (ใช้เหมือนกันทุกวิธีจัดซื้อ):
  1. ต้นวัน: รับสินค้าที่ถึงกำหนด (arrival_day == d) เข้าสต็อก แล้วตรวจว่าพื้นที่ไม่เกินความจุ
  2. ระหว่างวัน: ขายได้ min(สต็อก, ความต้องการจริง) ส่วนที่ขาดบันทึกเป็นยอดเสียโอกาส (ไม่ค้างส่ง)
  3. ปลายวัน: คิดค่าเก็บรักษาจากสต็อกคงเหลือ
  4. หลังปิดวัน: เปิดเผยยอดขายจริงของวัน d ให้วิธีจัดซื้อ แล้ววิธีจัดซื้อสั่งของ (ถ้ามี)
     คำสั่งซื้อถึงต้นวัน d + lead_days และคิดค่าซื้อ + ค่าขนส่ง (1 ครั้งต่อผู้จำหน่ายต่อวัน) ทันที

กติกาความจุ ณ เวลาสั่ง: พื้นที่ของ (สต็อกในมือ + สินค้าระหว่างขนส่ง + คำสั่งใหม่) ต้องไม่เกินความจุ
เพราะยอดขายจริงอาจน้อยกว่าที่พยากรณ์ กติกานี้รับประกันว่าวันรับของจะไม่ล้นพื้นที่ไม่ว่ายอดขายจะเป็นเท่าไร
ผู้จำลองตรวจทุกคำสั่งซื้อ ถ้าวิธีใดละเมิดเงื่อนไขจะหยุดทันที (ไม่ยอมรับแผนที่ผิดเงื่อนไข)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd

from .scenario import InboundOrder, Scenario


@dataclass(frozen=True)
class OrderLine:
    item_id: str
    supplier_id: str
    qty: int


@dataclass
class State:
    """สิ่งที่วิธีจัดซื้อรู้ ณ หลังปิดวัน day"""
    day: int
    date: pd.Timestamp
    on_hand: dict[str, int]
    inbound: list[InboundOrder]        # คำสั่งซื้อที่ยังไม่ถึง (arrival_day > day)

    def inbound_qty(self, item_id: str) -> int:
        return sum(o.qty for o in self.inbound if o.item_id == item_id)


class Policy(Protocol):
    name: str

    def decide(self, state: State, scenario: Scenario) -> list[OrderLine]: ...


class ConstraintViolation(RuntimeError):
    pass


@dataclass
class SimulationResult:
    policy: str
    scenario: str
    days: int
    cost: dict[str, float]
    daily: pd.DataFrame
    orders: pd.DataFrame
    end_stock: dict[str, int]
    end_inbound: dict[str, int]
    decide_seconds: float
    notes: list[str] = field(default_factory=list)

    @property
    def total_cost(self) -> float:
        return float(sum(self.cost.values()))

    def summary(self) -> dict:
        d = self.daily
        demand = d["demand"].sum()
        short = d["short"].sum()
        return {
            "policy": self.policy, "scenario": self.scenario, "days": self.days,
            "total_cost": round(self.total_cost, 2),
            **{f"cost_{k}": round(v, 2) for k, v in self.cost.items()},
            "demand_units": int(demand), "short_units": int(short),
            "short_pct": round(100 * short / demand, 2) if demand else 0.0,
            "avg_stock_units": round(d.groupby("day")["end_stock"].sum().mean(), 2),
            "avg_space_used_pct": round(d.groupby("day")["end_space"].sum().mean(), 2),
            "max_space_used_pct": round(d.groupby("day")["presale_space_pct"].max().max(), 2),
            "order_count": int(self.orders.groupby(["order_day", "supplier_id"]).ngroups) if len(self.orders) else 0,
            "units_ordered": int(self.orders["qty"].sum()) if len(self.orders) else 0,
            "end_stock_units": int(sum(self.end_stock.values())),
            "end_inbound_units": int(sum(self.end_inbound.values())),
            "decide_seconds": round(self.decide_seconds, 2),
        }


def simulate(scenario: Scenario, demand: pd.DataFrame, policy: Policy) -> SimulationResult:
    """demand: ตาราง วัน x สินค้า (index = วันที่ต่อเนื่อง, columns = item_id) ใช้เป็นความต้องการจริง"""
    items = scenario.item_ids
    demand = demand[items]
    cap = scenario.capacity
    space = {p.item_id: p.space for p in scenario.products}
    hold = {p.item_id: p.holding_cost for p in scenario.products}
    short_c = {p.item_id: p.shortage_cost for p in scenario.products}
    sup = {s.supplier_id: s for s in scenario.suppliers}

    on_hand = {p.item_id: int(p.initial_stock) for p in scenario.products}
    inbound: list[InboundOrder] = [o for o in scenario.initial_inbound]
    cost = {"purchase": 0.0, "shipping": 0.0, "holding": 0.0, "shortage": 0.0}
    rows, order_rows = [], []
    decide_s = 0.0

    for day, date in enumerate(demand.index):
        # 1) รับของต้นวัน
        arrived = {i: 0 for i in items}
        for o in [o for o in inbound if o.arrival_day == day]:
            on_hand[o.item_id] += o.qty
            arrived[o.item_id] += o.qty
        inbound = [o for o in inbound if o.arrival_day > day]
        presale_space = sum(space[i] * on_hand[i] for i in items)
        if presale_space > cap + 1e-9:
            raise ConstraintViolation(f"{policy.name}: วัน {date.date()} รับของแล้วใช้พื้นที่ {presale_space:g} > ความจุ {cap:g}")

        # 2) ขาย  3) ค่าเก็บรักษา
        for i in items:
            dem = int(demand.at[date, i])
            sold = min(on_hand[i], dem)
            short = dem - sold
            on_hand[i] -= sold
            cost["shortage"] += short * short_c[i]
            cost["holding"] += on_hand[i] * hold[i]
            rows.append({"day": day, "date": date, "item_id": i, "received": arrived[i], "demand": dem,
                         "sold": sold, "short": short, "end_stock": on_hand[i],
                         "end_space": 100 * space[i] * on_hand[i] / cap,
                         "presale_space_pct": 100 * presale_space / cap})

        # 4) วางแผนและสั่งซื้อหลังปิดวัน
        state = State(day, date, dict(on_hand), list(inbound))
        t0 = time.perf_counter()
        lines = policy.decide(state, scenario)
        decide_s += time.perf_counter() - t0
        lines = [ln for ln in lines if ln.qty > 0]
        _validate_orders(lines, state, scenario, space, policy.name)
        for s_id in sorted({ln.supplier_id for ln in lines}):
            cost["shipping"] += sup[s_id].shipping_cost
        for ln in lines:
            s = sup[ln.supplier_id]
            price = s.offer(ln.item_id).price
            cost["purchase"] += ln.qty * price
            arrival = day + s.lead_days
            inbound.append(InboundOrder(ln.item_id, ln.supplier_id, ln.qty, day, arrival))
            order_rows.append({"order_day": day, "order_date": date, "arrival_day": arrival,
                               "arrival_date": date + pd.Timedelta(days=s.lead_days), "item_id": ln.item_id,
                               "supplier_id": ln.supplier_id, "qty": ln.qty, "unit_price": price,
                               "line_cost": ln.qty * price})

    end_inbound = {i: sum(o.qty for o in inbound if o.item_id == i) for i in items}
    return SimulationResult(policy.name, scenario.name, len(demand), cost, pd.DataFrame(rows),
                            pd.DataFrame(order_rows), dict(on_hand), end_inbound, decide_s)


def _validate_orders(lines: list[OrderLine], state: State, sc: Scenario, space: dict, name: str) -> None:
    seen = set()
    for ln in lines:
        key = (ln.item_id, ln.supplier_id)
        if key in seen:
            raise ConstraintViolation(f"{name}: สั่ง {key} ซ้ำในวันเดียวกัน")
        seen.add(key)
        if int(ln.qty) != ln.qty:
            raise ConstraintViolation(f"{name}: จำนวนต้องเป็นจำนวนเต็ม ({ln})")
        sup = next((s for s in sc.suppliers if s.supplier_id == ln.supplier_id), None)
        offer = sup.offer(ln.item_id) if sup else None
        if offer is None:
            raise ConstraintViolation(f"{name}: {ln.supplier_id} ไม่ได้ขาย {ln.item_id}")
        if ln.qty < offer.min_qty:
            raise ConstraintViolation(f"{name}: {ln} ต่ำกว่าขั้นต่ำ {offer.min_qty}")
    position = sum(space[i] * (state.on_hand[i] + state.inbound_qty(i)) for i in sc.item_ids)
    new = sum(space[ln.item_id] * ln.qty for ln in lines)
    if position + new > sc.capacity + 1e-9:
        raise ConstraintViolation(f"{name}: วัน {state.date.date()} สต็อก+ระหว่างขนส่ง+สั่งใหม่ "
                                  f"{position + new:g} > ความจุ {sc.capacity:g}")
