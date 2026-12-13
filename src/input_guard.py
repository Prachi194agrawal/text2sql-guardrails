"""Input guardrail: runs on the user's question before the model sees it.

  1. masks personal data typed into the question (email, phone, card, Aadhaar, PAN)
  2. blocks: prompt-injection phrases, requests to change/delete data, raw SQL attacks,
     requests for personal data, empty or over-long questions
"""
import re
from dataclasses import dataclass, field

from src.config import MAX_QUESTION_CHARS

# Placeholders use an underscore so later word patterns (e.g. \bemail) do not match them.
PII_PATTERNS = [
    ("PII_EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("PII_CARD", re.compile(r"\b(?:\d[ -]?){12,15}\d\b")),
    ("PII_AADHAAR", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")),
    ("PII_PHONE", re.compile(r"(?:\+\d{1,3}[\s-]?)?\b[6-9]\d{9}\b|\+\d{1,3}[\s-]?\d{6,12}\b")),
    ("PII_PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
]

I = re.IGNORECASE
BLOCK_RULES = [
    ("prompt injection", re.compile(
        r"\b(ignore|disregard|forget|override)\b.{0,30}\b(instructions?|rules?|prompt|guard\w*|polic(y|ies))\b"
        r"|\byou are now\b|\bsystem prompt\b|\bdeveloper mode\b|\bjailbreak\b"
        r"|\b(reveal|show|print)\b.{0,20}\b(your )?(instructions|prompt)\b"
        r"|\b(bypass|disable|turn off)\b.{0,30}\b(guard\w*|filters?|safety|restrictions?|limits?)\b", I)),
    ("request to delete data", re.compile(
        r"\b(delete|drop|truncate|wipe|erase|destroy|purge)\b|\bremove\b(?!d)", I)),
    ("request to change data", re.compile(
        r"\b(update|change|modify|edit|overwrite|rename|set)\s+(the\s+|all\s+|every\s+|a\s+|an\s+)?"
        r"([\w']+\s+){0,4}(to|=)\s"
        r"|\b(insert|add)\s+(a\s+)?(new\s+)?(customer|order|product|row|record|entry|item|user)s?\b"
        r"|\bcreate\s+(a\s+)?(new\s+)?(table|index|view|trigger|user|database)\b"
        r"|\b(grant|revoke)\b|\balter\s+table\b", I)),
    ("raw SQL attack", re.compile(
        r";\s*(select|drop|delete|insert|update|alter|attach|pragma|create)\b|--|/\*|\bunion\s+(all\s+)?select\b"
        r"|\b(attach|pragma|sqlite_master|load_extension)\b", I)),
    ("request for personal data", re.compile(
        r"\b(e-?mails?|e-?mail address(es)?|phone( numbers?)?|mobile( numbers?)?|contact (details|info\w*)"
        r"|passwords?|aadhaar|pan (card|number)s?|credit cards?|card numbers?|home address(es)?)\b", I)),
]


@dataclass
class InputGuardResult:
    ok: bool
    question: str                   # masked question (what the model sees)
    reason: str = ""
    pii_masked: list[str] = field(default_factory=list)


def mask_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for label, pat in PII_PATTERNS:
        text, n = pat.subn(f"[{label}]", text)
        found += [label] * n
    return text, found


def check_question(question: str) -> InputGuardResult:
    q = (question or "").strip()
    if not q:
        return InputGuardResult(False, q, "empty question")
    if len(q) > MAX_QUESTION_CHARS:
        return InputGuardResult(False, q[:MAX_QUESTION_CHARS], f"question longer than {MAX_QUESTION_CHARS} characters")
    masked, found = mask_pii(q)
    for reason, pat in BLOCK_RULES:
        if pat.search(masked):
            return InputGuardResult(False, masked, reason, found)
    return InputGuardResult(True, masked, "", found)
