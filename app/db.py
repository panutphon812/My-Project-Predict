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


DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()   # ตั้งค่า = ใช้ Postgres (Supabase) แทน SQLite


class _PgRow(tuple):
    """แถวที่ใช้ได้ทั้ง row[0] row["col"] และ dict(row) เหมือน sqlite3.Row"""
    def __new__(cls, keys, values):
        r = super().__new__(cls, values)
        r._keys = keys
        return r

    def __getitem__(self, k):
        return super().__getitem__(self._keys.index(k) if isinstance(k, str) else k)

    def keys(self):
        return list(self._keys)


def _plain(v):
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):   # numpy scalar -> python
        return v.item()
    return v


class _PgCursor:
    def __init__(self, cur):
        self._cur = cur

    def _wrap(self, row):
        if row is None:
            return None
        return _PgRow([d.name for d in self._cur.description], row)

    def fetchone(self):
        return self._wrap(self._cur.fetchone())

    def fetchall(self):
        return [self._wrap(r) for r in self._cur.fetchall()]

    def __iter__(self):
        return iter(self.fetchall())

    @property
    def lastrowid(self):
        return None


class _PgDbapiCursor:
    def __init__(self, cur, translate):
        self._cur = cur
        self._translate = translate

    def execute(self, sql, params=None):
        self._cur.execute(self._translate(sql), None if params is None else tuple(_plain(v) for v in params))
        return self

    def __getattr__(self, name):   # description, fetchall, fetchmany, close ...
        return getattr(self._cur, name)


class _PgConnection:
    """ห่อ psycopg ให้มีหน้าตาเหมือน sqlite3.Connection เท่าที่แอปใช้ (execute/executemany/commit/rollback)"""
    def __init__(self, url: str):
        import psycopg
        self._conn = psycopg.connect(url, prepare_threshold=None)

    @staticmethod
    def _sql(sql: str) -> str:
        return sql.replace("?", "%s")

    def execute(self, sql, params=()):
        cur = self._conn.cursor()
        cur.execute(self._sql(sql), tuple(_plain(v) for v in params))
        return _PgCursor(cur)

    def executemany(self, sql, seq):
        cur = self._conn.cursor()
        cur.executemany(self._sql(sql), [tuple(_plain(v) for v in row) for row in seq])
        return _PgCursor(cur)

    def cursor(self):
        """cursor แบบ DBAPI สำหรับ pandas.read_sql_query (แปลง ? เป็น %s ให้)"""
        return _PgDbapiCursor(self._conn.cursor(), self._sql)

    def commit(self):
        self._conn.commit()

    def rollback(self):
        self._conn.rollback()

    def close(self):
        self._conn.close()


_pg_ready = False


def _connect_pg():
    global _pg_ready
    conn = _PgConnection(DATABASE_URL)
    if not _pg_ready:
        ddl = (SCHEMA.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY")
               .replace(" REAL ", " DOUBLE PRECISION "))
        for stmt in ddl.split(";"):
            if stmt.strip():
                conn._conn.execute(stmt)
        conn.commit()
        _pg_ready = True
    return conn


def connect(path: Path | None = None):
    if DATABASE_URL and path is None:
        return _connect_pg()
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
