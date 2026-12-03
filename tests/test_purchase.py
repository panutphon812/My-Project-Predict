"""ทดสอบระบบจำลองสต็อกและแผนจัดซื้อด้วยตัวอย่างเล็กที่คำนวณด้วยมือได้"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from purchase.policies import ForecastPlanner, PeriodicReview, solve_plan  # noqa: E402
from purchase.scenario import Offer, Product, Scenario, Supplier, check_scenario  # noqa: E402
from purchase.simulator import ConstraintViolation, OrderLine, simulate  # noqa: E402


def _sc(capacity=100.0, shipping=50.0, lead=2, moq=1, stock=(0, 0), space=(1.0, 1.0)):
    products = (Product("A", space[0], 0.1, 10.0, stock[0]), Product("B", space[1], 0.2, 20.0, stock[1]))
    sup = Supplier("S", "ทดสอบ", lead, shipping, 10, (Offer("A", 4.0, moq), Offer("B", 6.0, moq)))
    return Scenario("test", capacity, products, (sup,))


def _demand(a, b):
    idx = pd.date_range("2020-01-01", periods=len(a), freq="D")
    return pd.DataFrame({"A": a, "B": b}, index=idx)


class Fixed:
    """สั่งตามตารางที่กำหนดไว้: {day: [OrderLine]}"""
    def __init__(self, plan):
        self.name, self.plan = "fixed", plan

    def decide(self, state, sc):
        return self.plan.get(state.day, [])


def test_simulator_costs_by_hand():
    # วัน0: สต็อก A=3 ขาย 2 เหลือ 1; สั่ง A 5 + B 2 (ค่าขนส่งครั้งเดียว) ถึงวัน 2
    # วัน1: A ขาย 1 ขาด 1, B ขาด 1      วัน2: รับ A5 B2, A ขาย 2 เหลือ 3, B ขาย 1 เหลือ 1
    sc = _sc(stock=(3, 0))
    res = simulate(sc, _demand([2, 2, 2], [0, 1, 1]),
                   Fixed({0: [OrderLine("A", "S", 5), OrderLine("B", "S", 2)]}))
    assert res.cost["purchase"] == 5 * 4 + 2 * 6
    assert res.cost["shipping"] == 50                         # รวมเป็นคำสั่งซื้อเดียว
    assert res.cost["shortage"] == 1 * 10 + 1 * 20
    assert res.cost["holding"] == pytest.approx(0.1 * (1 + 0 + 3) + 0.2 * (0 + 0 + 1))
    assert res.end_stock == {"A": 3, "B": 1}
    assert res.summary()["short_units"] == 2 and res.summary()["order_count"] == 1


def test_simulator_rejects_invalid_orders():
    sc = _sc(capacity=5, moq=3, stock=(2, 0))
    with pytest.raises(ConstraintViolation, match="ขั้นต่ำ"):
        simulate(sc, _demand([0], [0]), Fixed({0: [OrderLine("A", "S", 2)]}))
    with pytest.raises(ConstraintViolation, match="ความจุ"):
        simulate(sc, _demand([0], [0]), Fixed({0: [OrderLine("A", "S", 4)]}))


def test_check_scenario_reports_moq_capacity_conflict():
    assert check_scenario(_sc()) == []
    errs = check_scenario(_sc(capacity=10, moq=6, space=(1.0, 2.0)))
    assert any("B" in e and "เกินความจุ" in e for e in errs)


def test_planner_consolidates_shipping_and_respects_moq():
    sc = _sc(shipping=100.0, lead=1, moq=4)
    demand = np.array([[1.0] * 6, [1.0] * 6])
    plan = solve_plan(sc, {"A": 0, "B": 0}, [], 0, demand, 6)
    assert set(plan["item_id"]) == {"A", "B"}
    assert plan["t"].nunique() == 1                          # ค่าขนส่งแพง -> สั่งรวมครั้งเดียว
    assert (plan["qty"] >= 4).all()
    assert plan.groupby("item_id")["qty"].sum().to_dict() == {"A": 6, "B": 6}   # สั่งวันนี้ ถึงวันที่ 1 ครอบคลุมวัน 1-6


def test_planner_respects_capacity_with_inbound():
    from purchase.scenario import InboundOrder
    sc = _sc(capacity=10, shipping=0.0, lead=1)
    inbound = [InboundOrder("A", "S", 4, -1, 2)]
    plan = solve_plan(sc, {"A": 3, "B": 0}, inbound, 0, np.full((2, 5), 3.0), 5)
    today = plan[plan["t"] == 0]["qty"].sum()
    assert 3 + 4 + today <= 10


def test_planner_simulation_never_violates_capacity():
    rng = np.random.default_rng(0)
    d = _demand(rng.poisson(3, 40), rng.poisson(2, 40))
    sc = _sc(capacity=30, shipping=40, lead=2, moq=3)
    pol = ForecastPlanner("ทดสอบ", lambda date: np.array([[3.0] * 14, [2.0] * 14]), horizon=14)
    res = simulate(sc, d, pol)
    assert res.daily["presale_space_pct"].max() <= 100 + 1e-9
    assert pol.failures == 0 and res.summary()["short_pct"] < 30


def test_periodic_review_by_hand():
    sc = _sc(lead=3, moq=5)
    hist = _demand([2] * 28, [1] * 28)
    pol = PeriodicReview(hist, review_days=7, window=28)
    from purchase.simulator import State
    st = State(0, hist.index[-1], {"A": 4, "B": 9}, [])
    lines = pol.decide(st, sc)
    # A: เป้า 2*(3+7)=20 - 4 = 16 ; B: เป้า 1*10=10 - 9 = 1 -> ขั้นต่ำ 5
    assert {(ln.item_id, ln.qty) for ln in lines} == {("A", 16), ("B", 5)}
    assert pol.decide(State(3, hist.index[-1], {"A": 0, "B": 0}, []), sc) == []
