"""Build a small, deterministic sample sales database: data/sales.db

    python data/make_sales_db.py

Tables: regions, customers, products, orders, order_items.
customers.email and customers.phone are personal data (PII); the SQL guard keeps them out of results.
"""
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "sales.db"

SCHEMA = """
CREATE TABLE regions (
    region_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT,
    phone TEXT,
    city TEXT,
    region_id INTEGER REFERENCES regions(region_id),
    segment TEXT,
    signup_date TEXT
);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT,
    unit_price REAL
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER REFERENCES customers(customer_id),
    order_date TEXT,
    status TEXT
);
CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER REFERENCES orders(order_id),
    product_id INTEGER REFERENCES products(product_id),
    quantity INTEGER,
    unit_price REAL
);
"""

REGIONS = ["North", "South", "East", "West", "Central"]
CITIES = {
    "North": ["Delhi", "Chandigarh", "Lucknow"],
    "South": ["Bengaluru", "Chennai", "Hyderabad"],
    "East": ["Kolkata", "Bhubaneswar", "Patna"],
    "West": ["Mumbai", "Pune", "Ahmedabad"],
    "Central": ["Bhopal", "Indore", "Nagpur"],
}
FIRST = ["Aarav", "Diya", "Kabir", "Ananya", "Rohan", "Isha", "Vivaan", "Meera", "Arjun", "Sara",
         "Aditya", "Kavya", "Ishaan", "Riya", "Dev", "Nisha", "Yash", "Tara", "Karan", "Pooja"]
LAST = ["Sharma", "Verma", "Iyer", "Reddy", "Das", "Patel", "Singh", "Nair", "Gupta", "Mehta"]
SEGMENTS = ["Consumer", "Corporate", "Small Business"]
PRODUCTS = {
    "Electronics": [("Wireless Mouse", 799), ("Mechanical Keyboard", 3499), ("USB-C Hub", 1999),
                    ("27-inch Monitor", 15999), ("Noise Cancelling Headphones", 8999), ("Webcam", 2499),
                    ("Portable SSD 1TB", 6999), ("Smartwatch", 4999)],
    "Furniture": [("Office Chair", 7999), ("Standing Desk", 21999), ("Bookshelf", 5499),
                  ("Desk Lamp", 1299), ("Filing Cabinet", 6499), ("Monitor Arm", 2999)],
    "Office Supplies": [("Notebook Pack", 299), ("Gel Pens", 149), ("Stapler", 249), ("Printer Paper", 399),
                        ("Whiteboard", 1899), ("Sticky Notes", 99), ("Desk Organizer", 699)],
    "Software": [("Antivirus 1 Year", 1499), ("Office Suite License", 5999), ("Cloud Backup 1 Year", 2499),
                 ("Design Tool License", 9999)],
}
STATUSES = ["delivered"] * 7 + ["shipped", "pending", "cancelled"]


def build(path: Path = DB_PATH, seed: int = 42) -> Path:
    rng = random.Random(seed)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)

    con.executemany("INSERT INTO regions VALUES (?, ?)", [(i + 1, r) for i, r in enumerate(REGIONS)])

    customers = []
    for cid in range(1, 201):
        first, last = rng.choice(FIRST), rng.choice(LAST)
        rid = rng.randint(1, len(REGIONS))
        city = rng.choice(CITIES[REGIONS[rid - 1]])
        signup = date(2023, 1, 1) + timedelta(days=rng.randint(0, 700))
        customers.append((cid, f"{first} {last}", f"{first.lower()}.{last.lower()}{cid}@example.com",
                          f"+91 9{rng.randint(100000000, 999999999)}", city, rid,
                          rng.choice(SEGMENTS), signup.isoformat()))
    con.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?, ?)", customers)

    products, pid = [], 1
    for cat, items in PRODUCTS.items():
        for name, price in items:
            products.append((pid, name, cat, float(price)))
            pid += 1
    con.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", products)

    orders, items, item_id = [], [], 1
    for oid in range(1, 1501):
        cid = rng.randint(1, len(customers))
        odate = date(2024, 1, 1) + timedelta(days=rng.randint(0, 729))
        orders.append((oid, cid, odate.isoformat(), rng.choice(STATUSES)))
        for prod in rng.sample(products, rng.randint(1, 4)):
            items.append((item_id, oid, prod[0], rng.randint(1, 5), prod[3]))
            item_id += 1
    con.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", orders)
    con.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", items)
    con.commit()
    con.close()
    return path


if __name__ == "__main__":
    p = build()
    print(f"wrote {p}")
