"""Shared settings: paths, the model prompt, and the guardrail policy."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SALES_DB = ROOT / "data" / "sales.db"

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"          # or "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = ROOT / "runs" / "qwen05b-lora" / "adapter"

SYSTEM_PROMPT = (
    "You are a careful SQL assistant. Given a SQLite database schema and a question, "
    "write one read-only SQL SELECT query that answers the question. Return only the SQL."
)

# ---- SQL guard policy ---------------------------------------------------------------
# Only these tables and columns may appear in a query. email and phone are left out on purpose,
# so personal data can never be selected, filtered on, or joined through.
ALLOWED_COLUMNS = {
    "regions": {"region_id", "name"},
    "customers": {"customer_id", "name", "city", "region_id", "segment", "signup_date"},
    "products": {"product_id", "name", "category", "unit_price"},
    "orders": {"order_id", "customer_id", "order_date", "status"},
    "order_items": {"order_item_id", "order_id", "product_id", "quantity", "unit_price"},
}
BLOCKED_COLUMNS = {"email", "phone"}

# SQLite functions that can read files, load code or stall the database.
BLOCKED_FUNCTIONS = {
    "load_extension", "readfile", "writefile", "edit", "fts3_tokenizer", "zeroblob",
    "randomblob", "sqlite_compileoption_get", "sqlite_compileoption_used", "sqlite_source_id",
}

MAX_ROWS = 100            # LIMIT forced on every query
QUERY_TIMEOUT_S = 5.0     # read-only executor stops a query after this
MAX_VALUE_BYTES = 1_000_000  # read-only executor: no single text or blob value larger than this
MAX_QUESTION_CHARS = 500  # input guard
