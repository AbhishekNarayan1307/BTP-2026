"""Shared evidence-reading instructions and PDF text formatting."""

import re

EVIDENCE_CHECK = (
    "Check every numbered passage for each item in the question, including its symbol "
    "or abbreviation. Look for sentences or equations that give the requested values. "
    "Report each supported item with its unit and evidence number. If only some items "
    "are supported, identify the missing ones. Use the insufficient-evidence response "
    "only when none of the requested information is supported."
)


def format_evidence_text(text: str) -> str:
    """Reconnect a square root split from its numeric operand in extracted PDF text."""
    return re.sub(r"√[ \t]*\r?\n\s*(?=\d)", "√", text)
