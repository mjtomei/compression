#!/usr/bin/env python3
"""Generate a realistic ~35 MB multi-table SQLite DB + OLAP/B-tree query workload."""
import random
import sqlite3
import sys
from pathlib import Path

DB_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/matt/arch_sim/benchmarks/inputs/olap_35mb.db")
SQL_PATH = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/home/matt/arch_sim/benchmarks/inputs/olap_queries.sql")

DB_PATH.parent.mkdir(parents=True, exist_ok=True)
if DB_PATH.exists():
    DB_PATH.unlink()

rng = random.Random(20261201)
conn = sqlite3.connect(str(DB_PATH))
cur = conn.cursor()
cur.executescript("""
PRAGMA page_size = 4096;
PRAGMA journal_mode = OFF;
PRAGMA synchronous = OFF;
CREATE TABLE accounts (
    acct_id INTEGER PRIMARY KEY,
    region TEXT NOT NULL,
    tier INTEGER NOT NULL,
    balance REAL NOT NULL,
    created_ts INTEGER NOT NULL,
    email TEXT NOT NULL,
    notes TEXT NOT NULL
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    acct_id INTEGER NOT NULL,
    sku_id INTEGER NOT NULL,
    qty INTEGER NOT NULL,
    price REAL NOT NULL,
    status TEXT NOT NULL,
    order_ts INTEGER NOT NULL,
    payload TEXT NOT NULL
);
""")

regions = ["us-east", "us-west", "eu-central", "ap-south", "ap-northeast", "sa-east"]
statuses = ["PAID", "SHIPPED", "DELIVERED", "PENDING", "REFUNDED"]
words = ["server", "cache", "memory", "cluster", "latency", "storage", "compute", "network",
         "analytics", "pipeline", "telemetry", "compression", "fabric", "dispatch", "replica"]

accts = []
for i in range(1, 40001):
    reg = regions[i % len(regions)]
    tier = (i * 7) % 5
    bal = round(rng.uniform(10.0, 50000.0), 2)
    ts = 1700000000 + i * 37
    email = f"user_{i:06d}@{reg}.example.org"
    notes = " ".join(rng.choices(words, k=8)) + f" id={i}"
    accts.append((i, reg, tier, bal, ts, email, notes))
cur.executemany("INSERT INTO accounts VALUES (?,?,?,?,?,?,?)", accts)

orders = []
for i in range(1, 220001):
    aid = rng.randint(1, 40000)
    sku = rng.randint(1, 5000)
    qty = rng.randint(1, 25)
    price = round(rng.uniform(4.99, 1999.99), 2)
    st = statuses[rng.randint(0, len(statuses) - 1)]
    ts = 1730000000 + i * 19 + rng.randint(0, 100)
    pay = f'{{"sku":{sku},"wh":"{regions[sku%len(regions)]}","tag":"{words[i%len(words)]}-{words[(i*3)%len(words)]}"}}'
    orders.append((i, aid, sku, qty, price, st, ts, pay))
cur.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?)", orders)

cur.executescript("""
CREATE INDEX idx_orders_acct ON orders(acct_id, order_ts);
CREATE INDEX idx_orders_sku ON orders(sku_id, status);
CREATE INDEX idx_acct_region ON accounts(region, tier);
ANALYZE;
""")
conn.commit()
conn.close()

sql = """
PRAGMA cache_size = -65536;
PRAGMA temp_store = MEMORY;
SELECT a.region, a.tier, o.status, COUNT(*), SUM(o.qty * o.price), AVG(a.balance)
FROM orders o JOIN accounts a ON o.acct_id = a.acct_id
WHERE o.order_ts BETWEEN 1730500000 AND 1733500000
GROUP BY a.region, a.tier, o.status
ORDER BY SUM(o.qty * o.price) DESC;

SELECT o.sku_id, COUNT(*) AS cnt, SUM(o.qty), MIN(o.price), MAX(o.price)
FROM orders o
WHERE o.sku_id BETWEEN 100 AND 3500 AND o.status IN ('PAID', 'SHIPPED', 'DELIVERED')
GROUP BY o.sku_id
ORDER BY cnt DESC
LIMIT 50;

SELECT a.acct_id, a.email, COUNT(o.order_id), SUM(o.price)
FROM accounts a LEFT JOIN orders o ON a.acct_id = o.acct_id
WHERE a.region IN ('us-east', 'eu-central') AND a.tier >= 2
GROUP BY a.acct_id
ORDER BY SUM(o.price) DESC
LIMIT 100;

SELECT status, COUNT(*), SUM(qty * price)
FROM orders
WHERE payload LIKE '%cache%' OR payload LIKE '%memory%'
GROUP BY status;
"""
SQL_PATH.write_text(sql)
print(f"SQLITE_DB_READY: {DB_PATH} ({DB_PATH.stat().st_size / 1e6:.1f} MB)")
