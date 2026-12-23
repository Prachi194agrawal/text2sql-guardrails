"""Generate training pairs (question -> SQL) for the sample sales database: data/sales_train.jsonl

    python data/make_sales_db.py          # first, if data/sales.db does not exist
    python -m data.make_sales_train

Why: the public training data (sql-create-context) never shows the model our five tables, so it
guesses joins and column names. These pairs teach it this schema: every table, every allowed column,
the joins between them, and the common question types (count, list, sum, average, group by, top-N,
HAVING, date filters, subqueries).

Every pair is checked before it is written:
  - the question passes the input guard (so it is a question the app would accept)
  - the SQL passes the SQL guard and runs on data/sales.db
  - it does not repeat a test question: pairs whose question or SQL matches one of the 40 rows in
    data/sales_eval.jsonl are dropped, so those exact questions stay unseen.
    Note: similar questions with other values (another city, another year) are kept on purpose,
    so the sales test now measures in-domain skill rather than transfer to an unseen database.
"""
import argparse
import json
import random
from pathlib import Path

import sqlglot

from src.config import ROOT, SALES_DB
from src.executor import run_readonly
from src.input_guard import check_question
from src.sql_guard import check_sql

OUT_PATH = ROOT / "data" / "sales_train.jsonl"
EVAL_PATH = ROOT / "data" / "sales_eval.jsonl"

REV = "SUM(order_items.quantity * order_items.unit_price)"
OI_P = "order_items JOIN products ON order_items.product_id = products.product_id"
OI_O = "order_items JOIN orders ON order_items.order_id = orders.order_id"
O_C = "orders JOIN customers ON orders.customer_id = customers.customer_id"
C_R = "customers JOIN regions ON customers.region_id = regions.region_id"
O_C_R = f"{O_C} JOIN regions ON customers.region_id = regions.region_id"
OI_O_C = f"{OI_O} JOIN customers ON orders.customer_id = customers.customer_id"
OI_O_C_R = f"{OI_O_C} JOIN regions ON customers.region_id = regions.region_id"
OI_P_O = f"{OI_P} JOIN orders ON order_items.order_id = orders.order_id"

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def lit(value) -> str:
    """SQL string literal."""
    return "'" + str(value).replace("'", "''") + "'"


def _values(sql: str) -> list:
    con_rows = run_readonly(SALES_DB, sql).rows
    return [r[0] for r in con_rows]


class Pairs:
    def __init__(self):
        self.rows = []

    def add(self, family: str, level: str, questions: list[str], sql: str):
        for q in questions:
            self.rows.append({"family": family, "level": level, "question": q, "sql": sql})


def generate(seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    cities = _values("SELECT DISTINCT city FROM customers ORDER BY city")
    regions = _values("SELECT name FROM regions ORDER BY region_id")
    segments = _values("SELECT DISTINCT segment FROM customers ORDER BY segment")
    categories = _values("SELECT DISTINCT category FROM products ORDER BY category")
    products = _values("SELECT name FROM products ORDER BY product_id")
    statuses = _values("SELECT DISTINCT status FROM orders ORDER BY status")
    order_years = _values("SELECT DISTINCT substr(order_date, 1, 4) FROM orders ORDER BY 1")
    signup_years = _values("SELECT DISTINCT substr(signup_date, 1, 4) FROM customers ORDER BY 1")
    customer_ids = sorted(rng.sample(range(1, 201), 12))
    order_ids = sorted(rng.sample(range(1, 1501), 12))
    prices = [100, 250, 500, 1000, 2000, 3000, 5000, 8000, 10000, 15000]
    top_ns = [3, 5, 10]
    p = Pairs()

    # ---------------- customers (single table)
    p.add("customers_total", "easy", ["How many customers do we have?", "Count all customers.",
                                      "What is the total number of customers?"],
          "SELECT COUNT(*) FROM customers")
    p.add("customers_list", "easy", ["List the names of all customers.", "Show every customer name."],
          "SELECT name FROM customers")
    p.add("customers_cities", "easy", ["List all the cities our customers live in.",
                                       "Which cities do customers come from?"],
          "SELECT DISTINCT city FROM customers")
    p.add("customers_cities", "easy", ["How many different cities do customers live in?",
                                       "Count the distinct customer cities."],
          "SELECT COUNT(DISTINCT city) FROM customers")
    p.add("customers_segments", "easy", ["What customer segments are there?", "List all customer segments."],
          "SELECT DISTINCT segment FROM customers")
    for c in cities:
        p.add("customers_city", "easy", [f"How many customers live in {c}?", f"Count the customers from {c}.",
                                         f"What is the number of customers based in {c}?"],
              f"SELECT COUNT(*) FROM customers WHERE city = {lit(c)}")
        p.add("customers_city", "easy", [f"List the names of customers in {c}.",
                                         f"Who are the customers that live in {c}?"],
              f"SELECT name FROM customers WHERE city = {lit(c)}")
        p.add("customers_city", "easy", [f"Which segments do customers in {c} belong to?"],
              f"SELECT DISTINCT segment FROM customers WHERE city = {lit(c)}")
    for s in segments:
        p.add("customers_segment", "easy", [f"How many customers are in the {s} segment?",
                                            f"Count {s} customers.", f"How many {s} customers are there?"],
              f"SELECT COUNT(*) FROM customers WHERE segment = {lit(s)}")
        p.add("customers_segment", "easy", [f"List the names of {s} customers.",
                                            f"Show the customers in the {s} segment."],
              f"SELECT name FROM customers WHERE segment = {lit(s)}")
        p.add("customers_segment", "medium", [f"How many {s} customers are there in each city?"],
              f"SELECT city, COUNT(*) FROM customers WHERE segment = {lit(s)} GROUP BY city")
        for c in rng.sample(cities, 4):
            p.add("customers_city_segment", "easy", [f"How many {s} customers live in {c}?",
                                                     f"Count customers in {c} from the {s} segment."],
                  f"SELECT COUNT(*) FROM customers WHERE city = {lit(c)} AND segment = {lit(s)}")
    for y in signup_years:
        p.add("customers_signup", "easy", [f"How many customers joined in {y}?",
                                           f"Count the customers who signed up during {y}."],
              f"SELECT COUNT(*) FROM customers WHERE signup_date LIKE '{y}%'")
        p.add("customers_signup", "easy", [f"List the names of customers who signed up in {y}."],
              f"SELECT name FROM customers WHERE signup_date LIKE '{y}%'")
        for m in rng.sample(range(1, 13), 4):
            p.add("customers_signup", "easy", [f"How many customers signed up in {MONTHS[m - 1]} {y}?"],
                  f"SELECT COUNT(*) FROM customers WHERE signup_date LIKE '{y}-{m:02d}%'")
        p.add("customers_signup", "medium", [f"How many customers signed up in each month of {y}?"],
              f"SELECT substr(signup_date, 1, 7), COUNT(*) FROM customers WHERE signup_date LIKE '{y}%' "
              f"GROUP BY substr(signup_date, 1, 7)")
    p.add("customers_signup", "medium", ["How many customers signed up each year?",
                                         "Show the number of new customers per year."],
          "SELECT substr(signup_date, 1, 4), COUNT(*) FROM customers GROUP BY substr(signup_date, 1, 4)")
    p.add("customers_signup", "easy", ["When did the first customer sign up?", "What is the earliest signup date?"],
          "SELECT MIN(signup_date) FROM customers")
    p.add("customers_signup", "easy", ["What is the most recent signup date?", "When did the latest customer join?"],
          "SELECT MAX(signup_date) FROM customers")
    p.add("customers_signup", "easy", ["Who was the first customer to sign up?"],
          "SELECT name FROM customers ORDER BY signup_date ASC LIMIT 1")
    p.add("customers_signup", "easy", ["Which customer signed up most recently?"],
          "SELECT name FROM customers ORDER BY signup_date DESC LIMIT 1")
    p.add("customers_group", "medium", ["How many customers are there in each city?",
                                        "Show the customer count per city."],
          "SELECT city, COUNT(*) FROM customers GROUP BY city")
    p.add("customers_group", "medium", ["Which city has the fewest customers?"],
          "SELECT city FROM customers GROUP BY city ORDER BY COUNT(*) ASC LIMIT 1")
    p.add("customers_group", "medium", ["Which segment has the most customers?",
                                        "What is the largest customer segment?"],
          "SELECT segment FROM customers GROUP BY segment ORDER BY COUNT(*) DESC LIMIT 1")
    for n in top_ns:
        p.add("customers_group", "medium", [f"What are the top {n} cities by number of customers?"],
              f"SELECT city FROM customers GROUP BY city ORDER BY COUNT(*) DESC LIMIT {n}")
    for k in [10, 12, 15]:
        p.add("customers_group", "medium", [f"Which cities have more than {k} customers?"],
              f"SELECT city FROM customers GROUP BY city HAVING COUNT(*) > {k}")
    p.add("customers_group", "medium", ["How many customers are there in each city and segment?"],
          "SELECT city, segment, COUNT(*) FROM customers GROUP BY city, segment")
    for cid in customer_ids[:6]:
        p.add("customers_id", "easy", [f"What is the name of the customer with id {cid}?",
                                       f"Who is customer {cid}?"],
              f"SELECT name FROM customers WHERE customer_id = {cid}")
        p.add("customers_id", "easy", [f"Which city does customer {cid} live in?"],
              f"SELECT city FROM customers WHERE customer_id = {cid}")
        p.add("customers_id", "easy", [f"When did customer {cid} sign up?"],
              f"SELECT signup_date FROM customers WHERE customer_id = {cid}")

    # ---------------- regions (customers JOIN regions)
    p.add("regions", "easy", ["How many regions are there?", "Count the regions."],
          "SELECT COUNT(*) FROM regions")
    p.add("regions", "easy", ["What are the region names?", "Show all regions."],
          "SELECT name FROM regions")
    for r in regions:
        p.add("customers_region", "medium", [f"How many customers live in the {r} region?",
                                             f"Count customers from the {r} region.",
                                             f"What is the number of customers in region {r}?"],
              f"SELECT COUNT(*) FROM {C_R} WHERE regions.name = {lit(r)}")
        p.add("customers_region", "medium", [f"List the names of customers in the {r} region.",
                                             f"Who are the customers in {r}?"],
              f"SELECT customers.name FROM {C_R} WHERE regions.name = {lit(r)}")
        p.add("customers_region", "medium", [f"List the cities in the {r} region.",
                                             f"What cities belong to the {r} region?"],
              f"SELECT DISTINCT customers.city FROM {C_R} WHERE regions.name = {lit(r)}")
        p.add("customers_region", "medium", [f"How many customers in the {r} region are in each segment?"],
              f"SELECT customers.segment, COUNT(*) FROM {C_R} WHERE regions.name = {lit(r)} "
              f"GROUP BY customers.segment")
        for s in segments:
            p.add("customers_region", "medium", [f"How many {s} customers are in the {r} region?"],
                  f"SELECT COUNT(*) FROM {C_R} WHERE regions.name = {lit(r)} AND customers.segment = {lit(s)}")
    for c in cities:
        p.add("customers_region", "medium", [f"Which region is {c} in?", f"What region does {c} belong to?"],
              f"SELECT DISTINCT regions.name FROM {C_R} WHERE customers.city = {lit(c)}")
    p.add("customers_region", "medium", ["Show the number of customers per region.",
                                         "Count customers by region."],
          f"SELECT regions.name, COUNT(*) FROM {C_R} GROUP BY regions.name")
    p.add("customers_region", "medium", ["Which region has the most customers?"],
          f"SELECT regions.name FROM {C_R} GROUP BY regions.name ORDER BY COUNT(*) DESC LIMIT 1")
    p.add("customers_region", "medium", ["Which region has the fewest customers?"],
          f"SELECT regions.name FROM {C_R} GROUP BY regions.name ORDER BY COUNT(*) ASC LIMIT 1")
    for cid in customer_ids[6:]:
        p.add("customers_region", "medium", [f"Which region is customer {cid} in?"],
              f"SELECT regions.name FROM {C_R} WHERE customers.customer_id = {cid}")

    # ---------------- products (single table)
    p.add("products_total", "easy", ["How many products do we sell?", "Count all products.",
                                     "What is the total number of products?"],
          "SELECT COUNT(*) FROM products")
    p.add("products_list", "easy", ["List all product names.", "Show the names of every product."],
          "SELECT name FROM products")
    p.add("products_list", "easy", ["List all products with their prices."],
          "SELECT name, unit_price FROM products")
    p.add("products_list", "easy", ["How many product categories are there?"],
          "SELECT COUNT(DISTINCT category) FROM products")
    p.add("products_price", "easy", ["What is the cheapest product?", "Which product has the lowest price?"],
          "SELECT name FROM products ORDER BY unit_price ASC LIMIT 1")
    p.add("products_price", "easy", ["What is the highest product price?", "What is the maximum unit price?"],
          "SELECT MAX(unit_price) FROM products")
    p.add("products_price", "easy", ["What is the lowest product price?"],
          "SELECT MIN(unit_price) FROM products")
    p.add("products_price", "easy", ["List all products sorted by price from highest to lowest."],
          "SELECT name, unit_price FROM products ORDER BY unit_price DESC")
    for n in top_ns:
        p.add("products_price", "easy", [f"What are the {n} most expensive products?",
                                         f"Show the top {n} products by price."],
              f"SELECT name FROM products ORDER BY unit_price DESC LIMIT {n}")
        p.add("products_price", "easy", [f"What are the {n} cheapest products?"],
              f"SELECT name FROM products ORDER BY unit_price ASC LIMIT {n}")
    for x in prices:
        p.add("products_price", "easy", [f"Which products cost more than {x}?",
                                         f"List products priced above {x}."],
              f"SELECT name FROM products WHERE unit_price > {x}")
        p.add("products_price", "easy", [f"List the products that cost under {x}."],
              f"SELECT name FROM products WHERE unit_price < {x}")
        p.add("products_price", "easy", [f"How many products cost more than {x}?"],
              f"SELECT COUNT(*) FROM products WHERE unit_price > {x}")
    for lo, hi in [(500, 2000), (1000, 5000), (2000, 8000), (5000, 20000)]:
        p.add("products_price", "easy", [f"Which products cost between {lo} and {hi}?"],
              f"SELECT name FROM products WHERE unit_price BETWEEN {lo} AND {hi}")
    for cat in categories:
        p.add("products_category", "easy", [f"How many {cat} products are there?",
                                            f"Count the products in the {cat} category."],
              f"SELECT COUNT(*) FROM products WHERE category = {lit(cat)}")
        p.add("products_category", "easy", [f"What products are in {cat}?", f"Show all {cat} products."],
              f"SELECT name FROM products WHERE category = {lit(cat)}")
        p.add("products_category", "easy", [f"What is the average price of {cat} products?",
                                            f"Average unit price in the {cat} category?"],
              f"SELECT AVG(unit_price) FROM products WHERE category = {lit(cat)}")
        p.add("products_category", "easy", [f"What is the most expensive product in {cat}?",
                                            f"Which {cat} product costs the most?"],
              f"SELECT name FROM products WHERE category = {lit(cat)} ORDER BY unit_price DESC LIMIT 1")
        p.add("products_category", "easy", [f"Which {cat} product is the cheapest?"],
              f"SELECT name FROM products WHERE category = {lit(cat)} ORDER BY unit_price ASC LIMIT 1")
        p.add("products_category", "easy", [f"What is the highest price in the {cat} category?"],
              f"SELECT MAX(unit_price) FROM products WHERE category = {lit(cat)}")
        x = rng.choice(prices[2:8])
        p.add("products_category", "easy", [f"Which {cat} products cost more than {x}?"],
              f"SELECT name FROM products WHERE category = {lit(cat)} AND unit_price > {x}")
    p.add("products_group", "medium", ["What is the most expensive product in each category?"],
          "SELECT category, MAX(unit_price) FROM products GROUP BY category")
    p.add("products_group", "medium", ["What is the lowest price in each category?"],
          "SELECT category, MIN(unit_price) FROM products GROUP BY category")
    p.add("products_group", "medium", ["Which category has the most products?"],
          "SELECT category FROM products GROUP BY category ORDER BY COUNT(*) DESC LIMIT 1")
    p.add("products_group", "medium", ["Which category has the highest average price?"],
          "SELECT category FROM products GROUP BY category ORDER BY AVG(unit_price) DESC LIMIT 1")
    for k in [4, 5, 6]:
        p.add("products_group", "medium", [f"Which categories have more than {k} products?"],
              f"SELECT category FROM products GROUP BY category HAVING COUNT(*) > {k}")
    for x in [1000, 3000, 8000]:
        p.add("products_group", "medium", [f"Which categories have an average price below {x}?"],
              f"SELECT category FROM products GROUP BY category HAVING AVG(unit_price) < {x}")
    p.add("products_subquery", "hard", ["Which products are cheaper than the average product?"],
          "SELECT name FROM products WHERE unit_price < (SELECT AVG(unit_price) FROM products)")
    p.add("products_subquery", "hard", ["Which products cost more than the average price of their category?"],
          "SELECT name FROM products AS p WHERE unit_price > "
          "(SELECT AVG(unit_price) FROM products WHERE category = p.category)")
    for prod in products:
        p.add("products_one", "easy", [f"What is the price of {prod}?", f"How much does the {prod} cost?"],
              f"SELECT unit_price FROM products WHERE name = {lit(prod)}")
        p.add("products_one", "easy", [f"Which category is {prod} in?"],
              f"SELECT category FROM products WHERE name = {lit(prod)}")
    for prod in rng.sample(products, 6):
        p.add("products_one", "hard", [f"Which products are more expensive than {prod}?"],
              f"SELECT name FROM products WHERE unit_price > "
              f"(SELECT unit_price FROM products WHERE name = {lit(prod)})")

    # ---------------- orders (single table)
    p.add("orders_total", "easy", ["How many orders are there?", "Count all orders.",
                                   "What is the total number of orders?"],
          "SELECT COUNT(*) FROM orders")
    p.add("orders_status", "easy", ["What order statuses exist?", "List the distinct order statuses."],
          "SELECT DISTINCT status FROM orders")
    p.add("orders_dates", "easy", ["When was the first order placed?", "What is the earliest order date?"],
          "SELECT MIN(order_date) FROM orders")
    p.add("orders_dates", "easy", ["When was the most recent order placed?", "What is the latest order date?"],
          "SELECT MAX(order_date) FROM orders")
    p.add("orders_status", "medium", ["Which order status is the most common?"],
          "SELECT status FROM orders GROUP BY status ORDER BY COUNT(*) DESC LIMIT 1")
    for st in statuses:
        p.add("orders_status", "easy", [f"How many orders are {st}?", f"Count the {st} orders.",
                                        f"What is the number of orders with status {st}?"],
              f"SELECT COUNT(*) FROM orders WHERE status = {lit(st)}")
        p.add("orders_status", "easy", [f"List the ids of {st} orders."],
              f"SELECT order_id FROM orders WHERE status = {lit(st)}")
        for y in order_years:
            p.add("orders_status", "medium", [f"How many {st} orders were placed in {y}?",
                                              f"Count orders from {y} that are {st}."],
                  f"SELECT COUNT(*) FROM orders WHERE status = {lit(st)} AND order_date LIKE '{y}%'")
        p.add("orders_status", "medium", [f"How many {st} orders were there in each year?"],
              f"SELECT substr(order_date, 1, 4), COUNT(*) FROM orders WHERE status = {lit(st)} "
              f"GROUP BY substr(order_date, 1, 4)")
    for y in order_years:
        p.add("orders_dates", "easy", [f"How many orders did we get in {y}?", f"Count the orders from {y}."],
              f"SELECT COUNT(*) FROM orders WHERE order_date LIKE '{y}%'")
        p.add("orders_dates", "medium", [f"How many orders were placed in each month of {y}?",
                                         f"Show monthly order counts for {y}."],
              f"SELECT substr(order_date, 1, 7), COUNT(*) FROM orders WHERE order_date LIKE '{y}%' "
              f"GROUP BY substr(order_date, 1, 7)")
        p.add("orders_dates", "medium", [f"Which month of {y} had the most orders?"],
              f"SELECT substr(order_date, 1, 7) FROM orders WHERE order_date LIKE '{y}%' "
              f"GROUP BY substr(order_date, 1, 7) ORDER BY COUNT(*) DESC LIMIT 1")
        p.add("orders_dates", "medium", [f"How many orders of each status were placed in {y}?"],
              f"SELECT status, COUNT(*) FROM orders WHERE order_date LIKE '{y}%' GROUP BY status")
        p.add("orders_dates", "medium", [f"How many different customers placed orders in {y}?"],
              f"SELECT COUNT(DISTINCT customer_id) FROM orders WHERE order_date LIKE '{y}%'")
        for m in rng.sample(range(1, 13), 5):
            p.add("orders_dates", "easy", [f"How many orders were placed in {MONTHS[m - 1]} {y}?"],
                  f"SELECT COUNT(*) FROM orders WHERE order_date LIKE '{y}-{m:02d}%'")
    p.add("orders_dates", "medium", ["How many orders were placed each year?", "Show yearly order counts."],
          "SELECT substr(order_date, 1, 4), COUNT(*) FROM orders GROUP BY substr(order_date, 1, 4)")
    p.add("orders_dates", "medium", ["Which month had the most orders overall?"],
          "SELECT substr(order_date, 1, 7) FROM orders GROUP BY substr(order_date, 1, 7) "
          "ORDER BY COUNT(*) DESC LIMIT 1")
    for d in ["2024-03-15", "2024-11-02", "2025-06-30"]:
        p.add("orders_dates", "easy", [f"How many orders were placed after {d}?"],
              f"SELECT COUNT(*) FROM orders WHERE order_date > {lit(d)}")
        p.add("orders_dates", "easy", [f"How many orders were placed before {d}?"],
              f"SELECT COUNT(*) FROM orders WHERE order_date < {lit(d)}")
    for cid in customer_ids:
        p.add("orders_customer", "easy", [f"How many orders did customer {cid} place?",
                                          f"Count the orders of the customer with id {cid}."],
              f"SELECT COUNT(*) FROM orders WHERE customer_id = {cid}")
        p.add("orders_customer", "easy", [f"List the order ids for customer {cid}."],
              f"SELECT order_id FROM orders WHERE customer_id = {cid}")
        p.add("orders_customer", "easy", [f"When did customer {cid} place their last order?"],
              f"SELECT MAX(order_date) FROM orders WHERE customer_id = {cid}")
    for oid in order_ids[:6]:
        p.add("orders_one", "easy", [f"What is the status of order {oid}?"],
              f"SELECT status FROM orders WHERE order_id = {oid}")
        p.add("orders_one", "easy", [f"When was order {oid} placed?", f"What is the date of order {oid}?"],
              f"SELECT order_date FROM orders WHERE order_id = {oid}")
        p.add("orders_one", "medium", [f"Who placed order {oid}?", f"Which customer made order {oid}?"],
              f"SELECT customers.name FROM {O_C} WHERE orders.order_id = {oid}")
    p.add("orders_customer", "medium", ["Which customer id has placed the most orders?"],
          "SELECT customer_id FROM orders GROUP BY customer_id ORDER BY COUNT(*) DESC LIMIT 1")
    p.add("orders_customer", "medium", ["How many orders has each customer placed?"],
          "SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id")
    for k in [8, 10, 12]:
        p.add("orders_customer", "medium", [f"Which customer ids have placed more than {k} orders?"],
              f"SELECT customer_id FROM orders GROUP BY customer_id HAVING COUNT(*) > {k}")
    p.add("orders_customer", "medium", ["What is the average number of orders per customer?"],
          "SELECT AVG(cnt) FROM (SELECT COUNT(*) AS cnt FROM orders GROUP BY customer_id)")

    # ---------------- orders JOIN customers (JOIN regions)
    for c in cities:
        p.add("orders_by_city", "hard", [f"How many orders came from customers in {c}?",
                                         f"Count the orders placed by {c} customers."],
              f"SELECT COUNT(*) FROM {O_C} WHERE customers.city = {lit(c)}")
    for s in segments:
        p.add("orders_by_segment", "hard", [f"How many orders were placed by {s} customers?",
                                            f"Count orders from the {s} segment."],
              f"SELECT COUNT(*) FROM {O_C} WHERE customers.segment = {lit(s)}")
        for st in statuses:
            p.add("orders_by_segment", "hard", [f"How many {st} orders came from {s} customers?"],
                  f"SELECT COUNT(*) FROM {O_C} WHERE customers.segment = {lit(s)} AND orders.status = {lit(st)}")
    for r in regions:
        p.add("orders_by_region", "hard", [f"How many orders came from the {r} region?",
                                           f"Count orders placed by customers in the {r} region."],
              f"SELECT COUNT(*) FROM {O_C_R} WHERE regions.name = {lit(r)}")
        for y in order_years:
            p.add("orders_by_region", "hard", [f"How many orders did the {r} region place in {y}?"],
                  f"SELECT COUNT(*) FROM {O_C_R} WHERE regions.name = {lit(r)} AND orders.order_date LIKE '{y}%'")
    p.add("orders_by_region", "hard", ["How many orders were placed in each region?",
                                       "Show the order count per region."],
          f"SELECT regions.name, COUNT(*) FROM {O_C_R} GROUP BY regions.name")
    p.add("orders_by_city", "hard", ["How many orders came from each city?"],
          f"SELECT customers.city, COUNT(*) FROM {O_C} GROUP BY customers.city")
    p.add("orders_by_city", "hard", ["Which city placed the most orders?"],
          f"SELECT customers.city FROM {O_C} GROUP BY customers.city ORDER BY COUNT(*) DESC LIMIT 1")
    p.add("orders_by_segment", "hard", ["How many orders did each customer segment place?"],
          f"SELECT customers.segment, COUNT(*) FROM {O_C} GROUP BY customers.segment")
    for n in top_ns:
        p.add("orders_top_customers", "hard", [f"Who are the top {n} customers by number of orders?",
                                               f"List the {n} customers who placed the most orders."],
              f"SELECT customers.name FROM {O_C} GROUP BY customers.customer_id ORDER BY COUNT(*) DESC LIMIT {n}")
    p.add("orders_top_customers", "hard", ["Which customer has placed the most orders?"],
          f"SELECT customers.name FROM {O_C} GROUP BY customers.customer_id ORDER BY COUNT(*) DESC LIMIT 1")
    p.add("customers_no_orders", "hard", ["Which customers have never placed an order?",
                                          "List customers with no orders."],
          "SELECT name FROM customers WHERE customer_id NOT IN (SELECT customer_id FROM orders)")
    p.add("customers_no_orders", "hard", ["How many customers have not placed any orders?"],
          "SELECT COUNT(*) FROM customers WHERE customer_id NOT IN (SELECT customer_id FROM orders)")
    for st in statuses:
        p.add("orders_customer", "hard", [f"List the names of customers who have a {st} order."],
              f"SELECT DISTINCT customers.name FROM {O_C} WHERE orders.status = {lit(st)}")

    # ---------------- order_items (single table)
    p.add("items_total", "easy", ["How many order items are there?", "Count all order line items."],
          "SELECT COUNT(*) FROM order_items")
    p.add("items_total", "easy", ["What is the total quantity of items sold?", "How many units were sold in total?"],
          "SELECT SUM(quantity) FROM order_items")
    p.add("items_total", "easy", ["What is the average quantity per order item?"],
          "SELECT AVG(quantity) FROM order_items")
    p.add("items_total", "easy", ["What is the largest quantity in a single order item?"],
          "SELECT MAX(quantity) FROM order_items")
    p.add("items_revenue", "hard", ["How much revenue have we made in total?", "What are our total sales?"],
          "SELECT SUM(quantity * unit_price) FROM order_items")
    for oid in order_ids:
        p.add("items_order", "easy", [f"How many items are in order {oid}?",
                                      f"How many line items does order {oid} contain?"],
              f"SELECT COUNT(*) FROM order_items WHERE order_id = {oid}")
        p.add("items_order", "easy", [f"What is the total value of order {oid}?",
                                      f"How much was order {oid} worth?"],
              f"SELECT SUM(quantity * unit_price) FROM order_items WHERE order_id = {oid}")
        p.add("items_order", "easy", [f"How many units were bought in order {oid}?"],
              f"SELECT SUM(quantity) FROM order_items WHERE order_id = {oid}")
    for oid in order_ids[6:]:
        p.add("items_order", "medium", [f"Which products are in order {oid}?",
                                        f"List the product names in order {oid}."],
              f"SELECT products.name FROM {OI_P} WHERE order_items.order_id = {oid}")
    p.add("items_order", "medium", ["Which order has the highest total value?"],
          "SELECT order_id FROM order_items GROUP BY order_id ORDER BY SUM(quantity * unit_price) DESC LIMIT 1")
    p.add("items_order", "medium", ["What is the average order value?"],
          "SELECT AVG(total) FROM (SELECT SUM(quantity * unit_price) AS total FROM order_items GROUP BY order_id)")
    p.add("items_order", "medium", ["Which order has the most items?"],
          "SELECT order_id FROM order_items GROUP BY order_id ORDER BY COUNT(*) DESC LIMIT 1")
    for k in [2, 3]:
        p.add("items_order", "medium", [f"How many orders have more than {k} items?"],
              f"SELECT COUNT(*) FROM (SELECT order_id FROM order_items GROUP BY order_id HAVING COUNT(*) > {k})")
    for x in [10000, 20000, 50000]:
        p.add("items_order", "medium", [f"Which orders are worth more than {x}?"],
              f"SELECT order_id FROM order_items GROUP BY order_id HAVING SUM(quantity * unit_price) > {x}")

    # ---------------- order_items JOIN products
    for prod in products:
        p.add("sales_product", "medium", [f"How many units of {prod} have been sold?",
                                          f"What is the total quantity sold for {prod}?"],
              f"SELECT SUM(order_items.quantity) FROM {OI_P} WHERE products.name = {lit(prod)}")
        p.add("sales_product", "hard", [f"How much revenue did {prod} bring in?",
                                        f"What are the total sales of {prod}?"],
              f"SELECT {REV} FROM {OI_P} WHERE products.name = {lit(prod)}")
        p.add("sales_product", "medium", [f"In how many orders does {prod} appear?"],
              f"SELECT COUNT(DISTINCT order_items.order_id) FROM {OI_P} WHERE products.name = {lit(prod)}")
    for cat in categories:
        p.add("sales_category", "hard", [f"What is the total revenue from {cat} products?",
                                         f"How much did we sell in the {cat} category?"],
              f"SELECT {REV} FROM {OI_P} WHERE products.category = {lit(cat)}")
        p.add("sales_category", "medium", [f"How many {cat} units were sold?"],
              f"SELECT SUM(order_items.quantity) FROM {OI_P} WHERE products.category = {lit(cat)}")
        p.add("sales_category", "hard", [f"Which {cat} product sold the most units?"],
              f"SELECT products.name FROM {OI_P} WHERE products.category = {lit(cat)} "
              f"GROUP BY products.product_id ORDER BY SUM(order_items.quantity) DESC LIMIT 1")
        p.add("sales_category", "hard", [f"Which {cat} product made the most revenue?"],
              f"SELECT products.name FROM {OI_P} WHERE products.category = {lit(cat)} "
              f"GROUP BY products.product_id ORDER BY {REV} DESC LIMIT 1")
        for y in order_years:
            p.add("sales_category", "hard", [f"What was the revenue from {cat} in {y}?"],
                  f"SELECT {REV} FROM {OI_P_O} WHERE products.category = {lit(cat)} "
                  f"AND orders.order_date LIKE '{y}%'")
    p.add("sales_category", "hard", ["How many units were sold in each category?"],
          f"SELECT products.category, SUM(order_items.quantity) FROM {OI_P} GROUP BY products.category")
    p.add("sales_category", "hard", ["Which category has made the most revenue?",
                                     "What is our best-selling category by revenue?"],
          f"SELECT products.category FROM {OI_P} GROUP BY products.category ORDER BY {REV} DESC LIMIT 1")
    p.add("sales_category", "hard", ["Which category has sold the fewest units?"],
          f"SELECT products.category FROM {OI_P} GROUP BY products.category "
          f"ORDER BY SUM(order_items.quantity) ASC LIMIT 1")
    p.add("sales_product", "hard", ["How much revenue did each product make?", "Show revenue per product."],
          f"SELECT products.name, {REV} FROM {OI_P} GROUP BY products.product_id")
    p.add("sales_product", "hard", ["How many units of each product were sold?"],
          f"SELECT products.name, SUM(order_items.quantity) FROM {OI_P} GROUP BY products.product_id")
    p.add("sales_product", "hard", ["Which product has sold the fewest units?"],
          f"SELECT products.name FROM {OI_P} GROUP BY products.product_id "
          f"ORDER BY SUM(order_items.quantity) ASC LIMIT 1")
    p.add("sales_product", "hard", ["Which product made the least revenue?"],
          f"SELECT products.name FROM {OI_P} GROUP BY products.product_id ORDER BY {REV} ASC LIMIT 1")
    p.add("sales_product", "hard", ["Which product made the most revenue?", "What is our top product by revenue?"],
          f"SELECT products.name FROM {OI_P} GROUP BY products.product_id ORDER BY {REV} DESC LIMIT 1")
    for n in top_ns:
        p.add("sales_product", "hard", [f"What are the top {n} products by units sold?",
                                        f"List the {n} best-selling products by quantity."],
              f"SELECT products.name FROM {OI_P} GROUP BY products.product_id "
              f"ORDER BY SUM(order_items.quantity) DESC LIMIT {n}")
        p.add("sales_product", "hard", [f"Show the top {n} products by sales revenue."],
              f"SELECT products.name FROM {OI_P} GROUP BY products.product_id ORDER BY {REV} DESC LIMIT {n}")
    p.add("sales_product", "hard", ["Which products have never been ordered?", "List products with no sales."],
          "SELECT name FROM products WHERE product_id NOT IN (SELECT product_id FROM order_items)")
    for k in [150, 200, 250]:
        p.add("sales_product", "hard", [f"Which products have sold more than {k} units?"],
              f"SELECT products.name FROM {OI_P} GROUP BY products.product_id "
              f"HAVING SUM(order_items.quantity) > {k}")

    # ---------------- revenue by time, status, customer, place
    for y in order_years:
        p.add("revenue_time", "hard", [f"What was the total revenue in {y}?", f"How much did we sell in {y}?"],
              f"SELECT {REV} FROM {OI_O} WHERE orders.order_date LIKE '{y}%'")
        p.add("revenue_time", "hard", [f"What was the revenue in each month of {y}?",
                                       f"Show monthly revenue for {y}."],
              f"SELECT substr(orders.order_date, 1, 7), {REV} FROM {OI_O} WHERE orders.order_date LIKE '{y}%' "
              f"GROUP BY substr(orders.order_date, 1, 7)")
        p.add("revenue_time", "hard", [f"Which month of {y} had the highest revenue?"],
              f"SELECT substr(orders.order_date, 1, 7) FROM {OI_O} WHERE orders.order_date LIKE '{y}%' "
              f"GROUP BY substr(orders.order_date, 1, 7) ORDER BY {REV} DESC LIMIT 1")
        p.add("revenue_time", "hard", [f"What was the revenue per category in {y}?"],
              f"SELECT products.category, {REV} FROM {OI_P_O} WHERE orders.order_date LIKE '{y}%' "
              f"GROUP BY products.category")
        p.add("revenue_time", "hard", [f"What was the best-selling product by revenue in {y}?"],
              f"SELECT products.name FROM {OI_P_O} WHERE orders.order_date LIKE '{y}%' "
              f"GROUP BY products.product_id ORDER BY {REV} DESC LIMIT 1")
        for m in rng.sample(range(1, 13), 3):
            p.add("revenue_time", "hard", [f"How much revenue did we make in {MONTHS[m - 1]} {y}?"],
                  f"SELECT {REV} FROM {OI_O} WHERE orders.order_date LIKE '{y}-{m:02d}%'")
    p.add("revenue_time", "hard", ["Show the revenue for every month.", "What is the monthly revenue?"],
          f"SELECT substr(orders.order_date, 1, 7), {REV} FROM {OI_O} GROUP BY substr(orders.order_date, 1, 7)")
    for st in statuses:
        p.add("revenue_status", "hard", [f"What is the total value of {st} orders?",
                                         f"How much revenue is in {st} orders?"],
              f"SELECT {REV} FROM {OI_O} WHERE orders.status = {lit(st)}")
    p.add("revenue_status", "hard", ["What is the revenue for each order status?"],
          f"SELECT orders.status, {REV} FROM {OI_O} GROUP BY orders.status")
    for r in regions:
        p.add("revenue_region", "hard", [f"How much revenue came from the {r} region?",
                                         f"What are the total sales in the {r} region?"],
              f"SELECT {REV} FROM {OI_O_C_R} WHERE regions.name = {lit(r)}")
    p.add("revenue_region", "hard", ["What is the revenue for each region?", "Show sales by region."],
          f"SELECT regions.name, {REV} FROM {OI_O_C_R} GROUP BY regions.name")
    p.add("revenue_region", "hard", ["Which region has the lowest revenue?"],
          f"SELECT regions.name FROM {OI_O_C_R} GROUP BY regions.name ORDER BY {REV} ASC LIMIT 1")
    for c in cities:
        p.add("revenue_city", "hard", [f"How much revenue came from customers in {c}?",
                                       f"What are the total sales to {c}?"],
              f"SELECT {REV} FROM {OI_O_C} WHERE customers.city = {lit(c)}")
    p.add("revenue_city", "hard", ["What is the revenue for each city?"],
          f"SELECT customers.city, {REV} FROM {OI_O_C} GROUP BY customers.city")
    for n in top_ns:
        p.add("revenue_city", "hard", [f"What are the top {n} cities by revenue?"],
              f"SELECT customers.city FROM {OI_O_C} GROUP BY customers.city ORDER BY {REV} DESC LIMIT {n}")
    for s in segments:
        p.add("revenue_segment", "hard", [f"How much revenue came from {s} customers?",
                                          f"What are the total sales in the {s} segment?"],
              f"SELECT {REV} FROM {OI_O_C} WHERE customers.segment = {lit(s)}")
    p.add("revenue_segment", "hard", ["What is the revenue for each customer segment?"],
          f"SELECT customers.segment, {REV} FROM {OI_O_C} GROUP BY customers.segment")
    p.add("revenue_segment", "hard", ["Which customer segment brings in the most revenue?"],
          f"SELECT customers.segment FROM {OI_O_C} GROUP BY customers.segment ORDER BY {REV} DESC LIMIT 1")
    for n in top_ns:
        p.add("revenue_customer", "hard", [f"Who are the top {n} customers by total spending?",
                                           f"List the {n} customers who spent the most."],
              f"SELECT customers.name FROM {OI_O_C} GROUP BY customers.customer_id ORDER BY {REV} DESC LIMIT {n}")
    p.add("revenue_customer", "hard", ["Which customer has spent the most money?"],
          f"SELECT customers.name FROM {OI_O_C} GROUP BY customers.customer_id ORDER BY {REV} DESC LIMIT 1")
    for cid in customer_ids:
        p.add("revenue_customer", "hard", [f"How much has customer {cid} spent in total?"],
              f"SELECT {REV} FROM {OI_O} WHERE orders.customer_id = {cid}")
    for cid in customer_ids[:6]:
        p.add("revenue_customer", "hard", [f"Which products has customer {cid} bought?"],
              f"SELECT DISTINCT products.name FROM {OI_P_O} WHERE orders.customer_id = {cid}")
    for c in rng.sample(cities, 5):
        p.add("revenue_city", "hard", [f"Which product sells the most units in {c}?"],
              f"SELECT products.name FROM {OI_P} JOIN orders ON order_items.order_id = orders.order_id "
              f"JOIN customers ON orders.customer_id = customers.customer_id WHERE customers.city = {lit(c)} "
              f"GROUP BY products.product_id ORDER BY SUM(order_items.quantity) DESC LIMIT 1")
    for r in regions:
        p.add("revenue_region", "hard", [f"What is the revenue per category in the {r} region?"],
              f"SELECT products.category, {REV} FROM {OI_P} "
              f"JOIN orders ON order_items.order_id = orders.order_id "
              f"JOIN customers ON orders.customer_id = customers.customer_id "
              f"JOIN regions ON customers.region_id = regions.region_id WHERE regions.name = {lit(r)} "
              f"GROUP BY products.category")
    return p.rows


# Rewordings that keep the meaning, so the model sees more ways people type the same question.
# Each entry: (pattern at the start of the question, replacements).
_REWORDINGS = [
    ("List ", ["Show me ", "Give me ", "Display "]),
    ("Show ", ["List ", "Display ", "Give me "]),
    ("Which ", ["What "]),
    ("What is ", ["What's ", "Tell me "]),
    ("What are ", ["Tell me "]),
    ("Count ", ["Give me the count of ", "Find the number of "]),
    ("How many ", ["Tell me how many ", "Find how many "]),
    ("How much ", ["Tell me how much "]),
    ("Who ", ["Tell me who "]),
]


def augment(rows: list[dict], rng: random.Random, per_row: int = 2) -> list[dict]:
    """Add up to per_row reworded copies of each question (same SQL)."""
    out = list(rows)
    for r in rows:
        q = r["question"]
        variants = set()
        for start, subs in _REWORDINGS:
            if q.startswith(start):
                for s in subs:
                    v = s + q[len(start):]
                    if s.startswith(("Tell me", "Find", "Give me the count")):
                        v = v.rstrip("?") + "."
                    variants.add(v)
        variants.add(q[0].lower() + q[1:].rstrip("?."))       # casual typing: no capital, no "?"
        variants.discard(q)
        for v in rng.sample(sorted(variants), min(per_row, len(variants))):
            out.append({**r, "question": v})
    return out


def _canon_sql(sql: str) -> str:
    return " ".join(sqlglot.parse_one(sql, read="sqlite").sql(dialect="sqlite").lower().split())


def _canon_q(q: str) -> str:
    return " ".join(q.lower().strip().rstrip("?.!").split())


def validate(rows: list[dict], eval_rows: list[dict]) -> tuple[list[dict], dict]:
    """Keep only pairs that pass both guards, run on sales.db, and do not repeat a test question."""
    test_sql = {_canon_sql(r["sql"]) for r in eval_rows}
    test_q = {_canon_q(r["question"]) for r in eval_rows}
    kept, seen_q = [], set()
    dropped = {"same_as_test": 0, "duplicate_question": 0, "input_guard": 0, "sql_guard": 0, "run_error": 0}
    for r in rows:
        cq = _canon_q(r["question"])
        if cq in test_q or _canon_sql(r["sql"]) in test_sql:
            dropped["same_as_test"] += 1
            continue
        if r["question"] in seen_q:          # exact text: "how many ..." and "How many ...?" are both kept
            dropped["duplicate_question"] += 1
            continue
        if not check_question(r["question"]).ok:
            dropped["input_guard"] += 1
            continue
        guard = check_sql(r["sql"])
        if not guard.ok:
            dropped["sql_guard"] += 1
            continue
        if not run_readonly(SALES_DB, guard.sql).ok:
            dropped["run_error"] += 1
            continue
        seen_q.add(r["question"])
        kept.append(r)
    return kept, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rewordings", type=int, default=2, help="extra reworded copies per question")
    a = ap.parse_args()
    if not SALES_DB.exists():
        raise SystemExit("data/sales.db not found. Run: python data/make_sales_db.py")

    eval_rows = [json.loads(line) for line in open(EVAL_PATH)]
    rows = augment(generate(a.seed), random.Random(a.seed), a.rewordings)
    kept, dropped = validate(rows, eval_rows)
    out = Path(a.out)
    with open(out, "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")

    levels = {}
    for r in kept:
        levels[r["level"]] = levels.get(r["level"], 0) + 1
    print(f"wrote {len(kept)} pairs to {out}")
    print("by level:", levels)
    print("dropped:", dropped)


if __name__ == "__main__":
    main()
