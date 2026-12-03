"""เครื่องมือรันการทดลองจัดซื้อ: เตรียมผลพยากรณ์รายวัน และรันการจำลองหลายชุดแบบขนาน"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from forecast.features import build_frame, to_matrix
from forecast.models import ForecastModel

from .policies import ForecastPlanner, PeriodicReview
from .scenario import Scenario, INITIAL_STOCK_DAYS
from .simulator import simulate

H = 14


def demand_table(sales: pd.DataFrame, items: list[str], start: str, end: str) -> pd.DataFrame:
    """ความต้องการจริงรายวัน (วัน x สินค้า) ช่วง start..end"""
    w = sales[sales["item_id"].isin(items)].pivot(index="date", columns="item_id", values="sales")[items]
    return w.loc[start:end].astype(int)


def history_table(sales: pd.DataFrame, items: list[str], end: str) -> pd.DataFrame:
    w = sales[sales["item_id"].isin(items)].pivot(index="date", columns="item_id", values="sales")[items]
    return w.loc[:end]


def model_forecasts(model: ForecastModel, sales: pd.DataFrame, items: list[str], origins: pd.DatetimeIndex,
                    min_lookback: int = 56) -> dict[pd.Timestamp, np.ndarray]:
    """ผลพยากรณ์ 14 วันของทุกจุดเริ่ม (รายวัน) ใช้ข้อมูลไม่เกินแต่ละจุดเริ่ม (ตรวจใน build_frame)"""
    mat, ids, dates = to_matrix(sales[sales["date"] <= origins.max()], items)
    fr = build_frame(mat, ids, dates, origins, H, min_lookback, with_target=False)
    fr["pred"] = model.predict(fr)
    out = {}
    for o, g in fr.groupby("origin"):
        out[pd.Timestamp(o)] = g.pivot(index="item_id", columns="h", values="pred").loc[items].to_numpy()
    return out


def oracle_forecasts(sales: pd.DataFrame, items: list[str], origins: pd.DatetimeIndex) -> dict[pd.Timestamp, np.ndarray]:
    """ยอดขายจริงในอนาคต ใช้เป็นขอบเขตอ้างอิงว่าถ้าพยากรณ์ได้สมบูรณ์จะได้ผลเท่าใด (ไม่ใช่วิธีที่ใช้ได้จริง)"""
    w = sales[sales["item_id"].isin(items)].pivot(index="date", columns="item_id", values="sales")[items]
    out = {}
    for o in origins:
        fut = w.loc[o + pd.Timedelta(days=1): o + pd.Timedelta(days=H)].to_numpy().T.astype(float)
        if fut.shape[1] < H:   # ท้ายข้อมูล: เติมด้วยค่าเฉลี่ยของส่วนที่มี
            fill = fut.mean(axis=1, keepdims=True) if fut.shape[1] else np.zeros((len(items), 1))
            fut = np.hstack([fut, np.repeat(fill, H - fut.shape[1], axis=1)])
        out[o] = fut
    return out


def with_initial_stock(sc: Scenario, sales: pd.DataFrame, history_end: str) -> Scenario:
    """สต็อกเริ่มต้น = ยอดเฉลี่ย 365 วันก่อนเริ่มจำลอง x 7 วัน (กติกาเดียวกันทุกช่วงและทุกวิธี)"""
    end = pd.Timestamp(history_end)
    recent = sales[(sales["date"] > end - pd.Timedelta(days=365)) & (sales["date"] <= end)]
    mean = recent.groupby("item_id")["sales"].mean()
    prods = tuple(replace(p, initial_stock=int(math.ceil(mean[p.item_id] * INITIAL_STOCK_DAYS))) for p in sc.products)
    return replace(sc, products=prods)


def run_one(config: dict, scenario: Scenario, demand: pd.DataFrame, history: pd.DataFrame,
            forecasts: dict[str, dict]) -> dict:
    """config: {"policy": "lightgbm"|"ridge"|"oracle"|"periodic", "k": float}"""
    kind, k = config["policy"], config["k"]
    if kind == "periodic":
        pol = PeriodicReview(history, review_days=7, window=28, safety_k=k)
    else:
        fc = forecasts[kind]
        pol = ForecastPlanner(kind, lambda d, fc=fc: fc[pd.Timestamp(d)], horizon=H, safety_k=k)
    res = simulate(scenario, demand, pol)
    s = res.summary()
    s.update(policy=kind, k=k, planner_failures=getattr(pol, "failures", 0))
    return {"summary": s, "daily": res.daily.assign(policy=kind, k=k, scenario=scenario.name),
            "orders": res.orders.assign(policy=kind, k=k, scenario=scenario.name)}


def run_many(jobs: list[tuple[dict, Scenario]], demand, history, forecasts, n_jobs: int = -1) -> list[dict]:
    return Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(run_one)(cfg, sc, demand, history, forecasts) for cfg, sc in jobs)
