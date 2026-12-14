"""Decide whether a request asks to generate, edit or explain a diagram.

Keyword rules are enough here: the three intents use clearly different verbs, and the
rules are transparent and testable. Without a current diagram, edit and explain are not
possible, so the request is treated as generate.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

EXPLAIN = re.compile(r"\b(explain|describe|summari[sz]e|what (does|is)|walk me through|tell me about|"
                     r"how does|interpret)\b", re.I)
EDIT = re.compile(r"^\s*(please\s+)?(add|insert|remove|delete|drop|rename|change|replace|connect|link|"
                  r"disconnect|unlink|move|turn|make\s+(?!a\s+(flow|diagram|chart))|update|put|append|attach)\b",
                  re.I)
GENERATE = re.compile(r"\b(create|draw|design|generate|build|make|construct|illustrate|map|produce|"
                      r"develop|sketch|new (flow)?chart|new diagram)\b", re.I)


@dataclass
class Intent:
    name: str      # "generate" | "edit" | "explain"
    reason: str


def classify_intent(request: str, has_diagram: bool = False) -> Intent:
    if has_diagram and EXPLAIN.search(request):
        return Intent("explain", "asks for an explanation of the current diagram")
    if has_diagram and EDIT.search(request):
        return Intent("edit", "starts with an editing verb")
    if has_diagram and not GENERATE.search(request):
        return Intent("edit", "a diagram is open and the request does not ask for a new one")
    return Intent("generate", "no diagram is open" if not has_diagram else "asks for a new diagram")
