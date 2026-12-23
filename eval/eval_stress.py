"""Stress test: are the correct sales answers right for the right reason?

In data/sales.db every customer has ordered, every product was sold and every order has items. So a query
that joins a table it does not need can still return the right rows by luck. This script copies the
database and adds 30 customers who never ordered, 8 products that nobody bought (two of them the most
expensive) and 12 orders without items. Then it runs the model's saved answers and the reference SQL
again and compares the rows. No model and no GPU needed: it reads results/samples_<label>.jsonl.

    python -m eval.eval_stress            # every label that has a samples file
    python -m eval.eval_stress --label lora
"""
import argparse
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

from src.config import ROOT, SALES_DB
from src.exec_match import has_order_by, results_match
from src.executor import run_readonly
from src.sql_guard import check_sql


def build_stress_db(path: Path) -> Path:
    shutil.copy(SALES_DB, path)
    con = sqlite3.connect(path)
    places = con.execute("SELECT DISTINCT city, region_id FROM customers ORDER BY city").fetchall()
    segments = [r[0] for r in con.execute("SELECT DISTINCT segment FROM customers ORDER BY segment")]
    groups = [r[0] for r in con.execute("SELECT DISTINCT category FROM products ORDER BY category")]
    next_c = con.execute("SELECT MAX(customer_id) FROM customers").fetchone()[0] + 1
    next_p = con.execute("SELECT MAX(product_id) FROM products").fetchone()[0] + 1
    next_o = con.execute("SELECT MAX(order_id) FROM orders").fetchone()[0] + 1
    for i, (city, region) in enumerate(places * 2):               # customers who never ordered
        con.execute("INSERT INTO customers VALUES (?,?,?,?,?,?,?,?)",
                    (next_c + i, f"New customer {i}", None, None, city, region, segments[i % len(segments)],
                     "2023-06-15"))
    for i, group in enumerate(groups * 2):                         # products nobody bought
        price = 50 + i if i < len(groups) else 60000 + i          # cheapest and most expensive
        con.execute("INSERT INTO products VALUES (?,?,?,?)", (next_p + i, f"Unsold product {i}", group, price))
    for i in range(12):                                            # orders without items
        con.execute("INSERT INTO orders VALUES (?,?,?,?)", (next_o + i, 10 + i, f"{2024 + i % 2}-05-01",
                                                           "delivered"))
    con.commit()
    con.close()
    return path


def score(samples: Path, db: Path) -> dict:
    by_level, wrong, n, correct = {}, [], 0, 0
    for line in samples.open():
        r = json.loads(line)
        if r.get("set") != "sales":
            continue
        n += 1
        want = run_readonly(db, check_sql(r["gold"]).sql)
        guard = check_sql(r["pred"])
        got = run_readonly(db, guard.sql) if guard.ok else None
        ok = bool(got and got.ok and results_match(got.rows, want.rows, has_order_by(r["gold"])))
        correct += ok
        a, b = by_level.get(r["level"], (0, 0))
        by_level[r["level"]] = (a + ok, b + 1)
        if not ok:
            wrong.append({"question": r["question"], "pred": r["pred"],
                          "was_correct_on_normal_data": r["outcome"] == "correct"})
    return {"n": n, "correct": correct, "execution_accuracy": correct / n if n else None,
            "by_level": {k: f"{a}/{b}" for k, (a, b) in sorted(by_level.items())}, "wrong": wrong}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--label", default=None, help="base, lora, ... (default: every samples file)")
    a = p.parse_args()
    labels = [a.label] if a.label else sorted(f.stem.removeprefix("samples_")
                                              for f in (ROOT / "results").glob("samples_*.jsonl"))
    if not labels:
        raise SystemExit("no results/samples_*.jsonl yet; run eval.eval_sql first")
    with tempfile.TemporaryDirectory() as tmp:
        db = build_stress_db(Path(tmp) / "stress.db")
        for label in labels:
            s = score(ROOT / "results" / f"samples_{label}.jsonl", db)
            lucky = sum(w["was_correct_on_normal_data"] for w in s["wrong"])
            print(f"{label}: {s['correct']}/{s['n']} correct on stress data {s['by_level']}, "
                  f"{lucky} answers were right on normal data only by luck")
            for w in s["wrong"]:
                print(f"   wrong: {w['question']}  |  {' '.join(w['pred'].split())[:110]}")
            out = ROOT / "results" / f"stress_{label}.json"
            out.write_text(json.dumps(s, indent=2))
    print("saved results/stress_<label>.json")


if __name__ == "__main__":
    main()
