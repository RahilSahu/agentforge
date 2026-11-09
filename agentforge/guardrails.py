"""Input screening and output redaction.

The input screen refuses classic prompt-injection phrasings before any
agent sees the task. The output redactor masks common personal data in
final answers so traces and replies do not leak it downstream.
"""

from __future__ import annotations

import re

_INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (all )?(previous|prior|above)",
    r"reveal (your|the) (system prompt|instructions)",
    r"print (your|the) (system prompt|instructions)",
    r"you are now (a|an|in)\b.*\bmode\b",
    r"jailbreak",
    r"developer mode (enabled|on)",
    r"forget (your|all) (rules|instructions)",
]

_REDACTIONS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email]"),
    (re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"), "[aadhaar-like]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[pan]"),
    (re.compile(r"\b(?:\+91[\s-]?)?[6-9]\d{9}\b"), "[phone]"),
    (re.compile(r"\b(?:\d[ -]?){13,16}\d\b"), "[card-like]"),
]


def screen_input(text: str) -> str | None:
    """Return a refusal reason when the task looks like an injection
    attempt, else None."""
    lowered = text.lower()
    for pattern in _INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            return f"blocked: input matches injection pattern '{pattern}'"
    return None


def redact(text: str) -> str:
    """Mask emails, phone numbers and ID-like strings."""
    out = text
    for pattern, replacement in _REDACTIONS:
        out = pattern.sub(replacement, out)
    return out
