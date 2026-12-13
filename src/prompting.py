"""One prompt format, shared by training, evaluation and the app."""
import re

from src.config import SYSTEM_PROMPT


def build_messages(schema: str, question: str, answer: str | None = None) -> list[dict]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Schema:\n{schema}\n\nQuestion: {question}"},
    ]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


_FENCE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def extract_sql(text: str) -> str:
    """Pull the SQL out of a model reply (handles ```sql fences and a leading 'SQL:')."""
    text = (text or "").strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1).strip()
    text = re.sub(r"^(sql|query)\s*:\s*", "", text, flags=re.IGNORECASE)
    return text.strip()
