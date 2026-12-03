"""ฐานข้อมูล SQLite ของเว็บแอป (ไฟล์เดียว ไม่ต้องติดตั้งเซิร์ฟเวอร์ฐานข้อมูล)

ตาราง
  products   ข้อมูลสินค้าและเงื่อนไขสต็อก (พื้นที่ ค่าเก็บ ค่าเสียโอกาส สต็อกปัจจุบัน)
  sales      ยอดขายรายวัน (หน่วย)
  suppliers  ผู้จำหน่าย 3 แห่ง
  offers     ราคาและขั้นต่ำของสินค้าแต่ละรายการจากผู้จำหน่ายแต่ละแห่ง
  inbound    คำสั่งซื้อที่อยู่ระหว่างขนส่ง
  forecasts  ผลพยากรณ์ 14 วันล่าสุด
  plan_lines แผนจัดซื้อที่คำนวณล่าสุด
  settings   ค่าตั้งต้น เช่น ความจุ ค่าเผื่อ
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.environ.get("STOCKSIGHT_DB", PROJECT_ROOT / "data" / "app" / "stocksight.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS products (
    item_id TEXT PRIMARY KEY,
    name TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT '',
    space REAL NOT NULL DEFAULT 1 CHECK (space > 0),
    holding_cost REAL NOT NULL DEFAULT 0 CHECK (holding_cost >= 0),
    shortage_cost REAL NOT NULL DEFAULT 0 CHECK (shortage_cost >= 0),
    stock INTEGER NOT NULL DEFAULT 0 CHECK (stock >= 0)
);
CREATE TABLE IF NOT EXISTS sales (
    date TEXT NOT NULL,
    item_id TEXT NOT NULL,
    qty INTEGER NOT NULL CHECK (qty >= 0),
    PRIMARY KEY (date, item_id)
);
CREATE TABLE IF NOT EXISTS suppliers (
    supplier_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    lead_days INTEGER NOT NULL CHECK (lead_days BETWEEN 1 AND 7),
    shipping_cost REAL NOT NULL CHECK (shipping_cost >= 0),
    distance_km REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS offers (
    supplier_id TEXT NOT NULL REFERENCES suppliers(supplier_id) ON DELETE CASCADE,
    item_id TEXT NOT NULL REFERENCES products(item_id) ON DELETE CASCADE,
    price REAL NOT NULL CHECK (price >= 0),
    min_qty INTEGER NOT NULL CHECK (min_qty >= 1),
    PRIMARY KEY (supplier_id, item_id)
);
CREATE TABLE IF NOT EXISTS inbound (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT NOT NULL REFERENCES products(item_id) ON DELETE CASCADE,
    supplier_id TEXT NOT NULL,
    qty INTEGER NOT NULL CHECK (qty > 0),
    order_date TEXT NOT NULL,
    arrival_date TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS forecasts (
    item_id TEXT NOT NULL,
    origin TEXT NOT NULL,
    h INTEGER NOT NULL,
    date TEXT NOT NULL,
    qty REAL NOT NULL,
    PRIMARY KEY (item_id, origin, h)
);
CREATE TABLE IF NOT EXISTS plan_lines (
    t INTEGER NOT NULL,
    order_date TEXT NOT NULL,
    arrival_date TEXT NOT NULL,
    item_id TEXT NOT NULL,
    supplier_id TEXT NOT NULL,
    qty INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    line_cost REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def connect(path: Path | None = None) -> sqlite3.Connection:
    p = Path(path or DB_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(p)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


@contextmanager
def session(path: Path | None = None):
    conn = connect(path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_setting(conn, key: str, default: str | None = None) -> str | None:
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_setting(conn, key: str, value) -> None:
    conn.execute("INSERT INTO settings(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                 (key, str(value)))
