"""ข้อมูลจำลองสำหรับการวางแผนจัดซื้อ: สินค้า ผู้จำหน่าย 3 แห่ง ต้นทุน และความจุพื้นที่เก็บ

ยอดขาย (ความต้องการ) มาจาก M5 จริง ส่วนค่าทั้งหมดในไฟล์นี้เป็นข้อมูลจำลอง หน่วยเงินเป็นบาท
ค่าจำลองสร้างแบบกำหนดตายตัว (seed) และบันทึกเป็น JSON ให้ตรวจและแก้ไขได้
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Product:
    item_id: str
    space: float            # พื้นที่ต่อหน่วย (หน่วยพื้นที่เดียวกับความจุ)
    holding_cost: float     # บาท/หน่วย/วัน คิดจากสต็อกปลายวัน
    shortage_cost: float    # บาท/หน่วยที่ขายไม่ได้ (ค่าเสียโอกาส)
    initial_stock: int = 0


@dataclass(frozen=True)
class Offer:
    item_id: str
    price: float            # ราคาจัดซื้อ บาท/หน่วย
    min_qty: int            # จำนวนสั่งขั้นต่ำ (ถ้าสั่ง)


@dataclass(frozen=True)
class Supplier:
    supplier_id: str
    name: str
    lead_days: int          # สั่งหลังปิดวัน d -> รับเข้าต้นวัน d + lead_days ก่อนขาย
    shipping_cost: float    # บาท/คำสั่งซื้อ (รวมทุกสินค้าที่สั่งวันเดียวกัน)
    distance_km: float      # ข้อมูลอธิบาย ไม่คิดต้นทุนซ้ำ
    offers: tuple[Offer, ...]

    def offer(self, item_id: str) -> Offer | None:
        return next((o for o in self.offers if o.item_id == item_id), None)


@dataclass(frozen=True)
class InboundOrder:
    item_id: str
    supplier_id: str
    qty: int
    order_day: int          # ดัชนีวันในการจำลอง (ใช้ -1 สำหรับคำสั่งซื้อก่อนเริ่ม)
    arrival_day: int


@dataclass(frozen=True)
class Scenario:
    name: str
    capacity: float
    products: tuple[Product, ...]
    suppliers: tuple[Supplier, ...]
    initial_inbound: tuple[InboundOrder, ...] = field(default_factory=tuple)

    @property
    def item_ids(self) -> list[str]:
        return [p.item_id for p in self.products]

    def product(self, item_id: str) -> Product:
        return next(p for p in self.products if p.item_id == item_id)

    def with_changes(self, name: str, capacity_factor: float = 1.0, shipping_factor: float = 1.0) -> "Scenario":
        sups = tuple(replace(s, shipping_cost=round(s.shipping_cost * shipping_factor, 2)) for s in self.suppliers)
        return replace(self, name=name, capacity=math.floor(self.capacity * capacity_factor), suppliers=sups)

    # ---------- บันทึก/โหลด ----------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        return cls(
            name=d["name"], capacity=d["capacity"],
            products=tuple(Product(**p) for p in d["products"]),
            suppliers=tuple(Supplier(**{**s, "offers": tuple(Offer(**o) for o in s["offers"])}) for s in d["suppliers"]),
            initial_inbound=tuple(InboundOrder(**o) for o in d.get("initial_inbound", [])),
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Scenario":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def check_scenario(sc: Scenario) -> list[str]:
    """ตรวจความถูกต้องและความขัดกันของเงื่อนไข คืนรายการปัญหา (ว่าง = ใช้ได้)"""
    errors: list[str] = []
    if sc.capacity <= 0:
        errors.append("ความจุพื้นที่ต้องมากกว่า 0")
    for s in sc.suppliers:
        if not 1 <= s.lead_days <= 7:
            errors.append(f"{s.supplier_id}: ระยะเวลาส่งต้องอยู่ระหว่าง 1-7 วัน")
        if s.shipping_cost < 0:
            errors.append(f"{s.supplier_id}: ค่าขนส่งติดลบ")
        for o in s.offers:
            if o.price < 0 or o.min_qty < 1:
                errors.append(f"{s.supplier_id}/{o.item_id}: ราคาต้องไม่ติดลบ และขั้นต่ำต้องอย่างน้อย 1")
    for p in sc.products:
        if p.space <= 0 or p.holding_cost < 0 or p.shortage_cost < 0 or p.initial_stock < 0:
            errors.append(f"{p.item_id}: พื้นที่ต้องมากกว่า 0 และต้นทุน/สต็อกต้องไม่ติดลบ")
        offers = [(s, s.offer(p.item_id)) for s in sc.suppliers if s.offer(p.item_id)]
        if not offers:
            errors.append(f"{p.item_id}: ไม่มีผู้จำหน่ายรายใดขาย")
            continue
        smallest = min(o.min_qty for _, o in offers) * p.space
        if smallest > sc.capacity:
            errors.append(f"{p.item_id}: จำนวนขั้นต่ำที่น้อยที่สุดใช้พื้นที่ {smallest:g} เกินความจุ {sc.capacity:g} "
                          f"จึงสั่งซื้อภายใต้เงื่อนไขนี้ไม่ได้")
    start_space = sum(p.space * p.initial_stock for p in sc.products) + \
        sum(sc.product(o.item_id).space * o.qty for o in sc.initial_inbound)
    if start_space > sc.capacity:
        errors.append(f"สต็อกเริ่มต้นรวมสินค้าระหว่างขนส่งใช้พื้นที่ {start_space:g} เกินความจุ {sc.capacity:g}")
    return errors


# ---------------------------------------------------------------------------
# สถานการณ์ตั้งต้นของงานวิจัย
# ---------------------------------------------------------------------------
SPACE_BY_CAT = {"FOODS": 1.0, "HOBBIES": 2.0, "HOUSEHOLD": 3.0}
PRICE_RANGE_BY_CAT = {"FOODS": (20, 60), "HOBBIES": (50, 200), "HOUSEHOLD": (40, 150)}
HOLDING_RATE_PER_DAY = 0.005     # 0.5% ของราคาฐานต่อหน่วยต่อวัน
SHORTAGE_MULTIPLIER = 1.5        # ค่าเสียโอกาส = 1.5 เท่าของราคาฐาน (รายได้ที่เสีย + ความพึงพอใจลูกค้า)
CAPACITY_DAYS = 28               # ความจุปกติ = พื้นที่ของยอดขายเฉลี่ย 28 วันของทุกสินค้า
INITIAL_STOCK_DAYS = 7

SUPPLIER_TEMPLATES = [
    # id, ชื่อ, lead, ค่าขนส่ง, ระยะทาง, ตัวคูณราคา, ขั้นต่ำ, หมวดที่ขาย
    ("S1", "ร้านส่งใกล้ร้าน", 1, 150.0, 8.0, 1.10, 1, ("FOODS", "HOBBIES")),
    ("S2", "ศูนย์กระจายสินค้าภูมิภาค", 3, 100.0, 60.0, 1.00, 5, ("FOODS", "HOBBIES", "HOUSEHOLD")),
    ("S3", "ผู้ค้าส่งรายใหญ่", 6, 80.0, 220.0, 0.92, 12, ("FOODS", "HOUSEHOLD")),
]


def default_scenario(selected: pd.DataFrame, sales: pd.DataFrame, history_end: str, seed: int = 812) -> Scenario:
    """สร้างสถานการณ์ปกติจากรายการสินค้าที่เลือก ใช้ยอดขาย 365 วันก่อน history_end ประมาณความจุและสต็อกเริ่มต้น"""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(history_end)
    recent = sales[(sales["date"] > end - pd.Timedelta(days=365)) & (sales["date"] <= end)]
    mean = recent.groupby("item_id")["sales"].mean()
    products, base_price = [], {}
    for _, r in selected.iterrows():
        lo, hi = PRICE_RANGE_BY_CAT[r["cat_id"]]
        price = float(rng.integers(lo, hi + 1))
        base_price[r["item_id"]] = price
        products.append(Product(
            item_id=r["item_id"], space=SPACE_BY_CAT[r["cat_id"]],
            holding_cost=round(price * HOLDING_RATE_PER_DAY, 3),
            shortage_cost=round(price * SHORTAGE_MULTIPLIER, 2),
            initial_stock=int(math.ceil(mean[r["item_id"]] * INITIAL_STOCK_DAYS)),
        ))
    cat = selected.set_index("item_id")["cat_id"]
    suppliers = []
    for sid, name, lead, ship, dist, mult, moq, cats in SUPPLIER_TEMPLATES:
        offers = tuple(Offer(i, round(base_price[i] * mult, 2), moq) for i in selected["item_id"] if cat[i] in cats)
        suppliers.append(Supplier(sid, name, lead, ship, dist, offers))
    capacity = math.ceil(sum(mean[p.item_id] * p.space * CAPACITY_DAYS for p in products))
    return Scenario("ปกติ", float(capacity), tuple(products), tuple(suppliers))


def research_scenarios(base: Scenario) -> list[Scenario]:
    """3 สถานการณ์ตามขอบเขต (กำหนดก่อนทดลอง)"""
    return [
        base.with_changes("ปกติ"),
        base.with_changes("พื้นที่เก็บจำกัด", capacity_factor=0.4),
        base.with_changes("ค่าขนส่งสูง", shipping_factor=3.0),
    ]
