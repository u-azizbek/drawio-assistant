"""Turn a plain-English request into a Diagram.

`RuleBasedGenerator` reads the common ways people describe a flowchart: arrow chains
("Start → Login → End"), "from A to B to C", comma lists ("Start, Login, and End"),
decisions with branches ("Valid? → Save or Retry", "Yes → Dashboard, No → Login") and
loops ("loops back to 'Enter Data'"). It needs no model and is the baseline the LLM
generator is measured against. `LLMGenerator` lives in llm_utils.py.
"""
from __future__ import annotations

import re
from typing import Protocol

from .diagram import Diagram, Node, infer_shape

ARROW = r"\s*(?:→|->|=>|⟶|➔)\s*"
QUOTE = "'\"‘’“”"
QUOTED = re.compile(rf"[{QUOTE}]([^{QUOTE}]+)[{QUOTE}]")
LEADING = re.compile(r"^(?:and\s+|then\s+|finally\s+|either\s+)?(?:an?\s+|the\s+|another\s+)?"
                     r"(?:(?:decision|process|step|task|block|shape|node)\s+(?:node\s+)?"
                     r"(?:labell?ed|called|named)\s+)?", re.I)
TRAILING = re.compile(r"\s+(?:node|block|shape|box|state)s?$", re.I)
GENERIC_SUFFIX = re.compile(r"^(.*[A-Z][\w?']*)\s+(?:step|process|task)s?$")  # "Login step" -> "Login"
VERB_PREFIX = re.compile(r"^(?:please\s+)?(?:create|draw|design|make|build|generate|construct|illustrate|map|"
                         r"produce|develop|show|sketch|start|begin)\b.*?\b(?:showing|with|where|that|from|of|for)"
                         r"\s+(?:an?\s+|the\s+)?", re.I)
CLAUSE = re.compile(r"(?:^|\s+)(?:connected|joined|linked)\s+(?:by|with)\b.*$|"
                    r"\s+(?:at|on|in)\s+the\s+(?:left|right|cent(?:er|re)|top|bottom|middle|end)\b.*$|"
                    r"\s+(?:using|with)\s+(?:an?\s+)?(?:arrows?|lines?)\b.*$|\s+in\s+a\s+(?:flow)?chart$", re.I)
TAIL = re.compile(r"(?:^|\s)[a-z][\w']*\s+((?:[A-Z][\w?']*)(?:\s+(?:[A-Z0-9][\w?']*))*)$")
CONNECTOR = re.compile(r"\s+(?:(?:leads|flows|transitions|connects|goes|moves|continues|flowing|leading|going)"
                       r"\s+(?:in)?to|"
                       r"(?:connected|linked)\s+to|followed\s+by(?:\s+another)?|then(?:\s+to)?|into|to)\s+|"
                       r",\s*then\s+(?:to\s+)?|,\s*(?:ending|finishing)\s+(?:with|at)\s+", re.I)
LOOP = re.compile(rf"\s*(?:,?\s*(?:or|and)\s+)?loops?\s+back\s+to\s+([{QUOTE}][^{QUOTE}]+[{QUOTE}]|\w+(?:\s+\w+)?)",
                  re.I)
BRANCH = re.compile(r"\b(yes|no|true|false|ok|fail(?:ed)?|success)\s*(?:→|->|=>|⟶|:)\s*([^,.;]+)", re.I)


class Generator(Protocol):
    def generate(self, instruction: str) -> Diagram: ...


class GenerationError(ValueError):
    pass


def _clean(item: str) -> tuple[str, str | None]:
    """Label and shape hint from a phrase like "a decision node 'Valid?'" or "flows through Login"."""
    item = item.strip().strip(".:;,").strip()
    hint = "decision" if re.search(r"\bdecision\b", item, re.I) else None
    quoted = QUOTED.search(item)
    if quoted:
        return quoted.group(1).strip(), hint
    item = TRAILING.sub("", CLAUSE.sub("", item))
    generic = GENERIC_SUFFIX.match(item)
    if generic:
        item = generic.group(1)
    tail = TAIL.search(item)
    if tail and len(item.split()) >= 2:
        item = tail.group(1)        # "begins at Start" -> "Start", "includes Login" -> "Login"
    item = VERB_PREFIX.sub("", item)
    item = LEADING.sub("", item)
    item = TRAILING.sub("", item).strip(f" {QUOTE}")
    if re.fullmatch(r"(?:it\s+)?(?:ends?|ending|finish(?:es)?|exits?)", item, re.I):
        item = "End"
    return item, hint


def _add(diagram: Diagram, phrase: str) -> Node | None:
    label, hint = _clean(phrase)
    if not label:
        return None
    node = diagram.add_node(label[0].upper() + label[1:] if label.islower() else label)
    if hint == "decision":
        node.shape = "decision"
    return node


def _chain(diagram: Diagram, items: list[str]) -> None:
    previous: list[Node] = []
    for item in items:
        alternatives = re.split(r"\s+or\s+|\s*/\s*", item) if previous else [item]
        nodes = [n for n in (_add(diagram, alt) for alt in alternatives) if n]
        for p in previous:
            for n in nodes:
                diagram.connect(p, n)
        if len(nodes) > 1:
            for p in previous:
                if p.shape == "process":
                    p.shape = "decision"
        previous = nodes


class RuleBasedGenerator:
    def generate(self, instruction: str) -> Diagram:
        text = re.sub(r"\s+", " ", instruction).strip().rstrip(".")
        loop = LOOP.search(text)
        if loop:
            text = text[:loop.start()] + text[loop.end():]
        diagram = Diagram()

        branches = BRANCH.findall(text)
        between = re.search(rf"\b(?:the\s+)?([{QUOTE}]?[A-Z][\w ?']*?[{QUOTE}]?)(?:\s+(?:process|step|node))?\s+"
                            r"between\s+(\w[\w ]*?)\s+and\s+(\w+)", text)
        if len(branches) >= 2:
            head = text[:text.lower().find(branches[0][0].lower())]
            head = re.sub(r",?\s*and\s+(?:two|\d+)\s+branches\s*:?\s*$", "", head, flags=re.I)
            self._from_list(diagram, head)
            decision = next((n for n in reversed(diagram.nodes) if n.shape == "decision"), None)
            if decision is None and diagram.nodes:
                decision = diagram.nodes[-1]
                decision.shape = "decision"
            for label, target in branches:
                node = _add(diagram, target)
                if decision and node:
                    diagram.connect(decision, node, label.capitalize())
        elif re.search(ARROW, text):
            first = re.search(ARROW, text)
            prefix = text[:first.start()]
            if ":" in prefix:
                prefix = prefix.rsplit(":", 1)[1]
            _chain(diagram, [prefix] + re.split(ARROW, text[first.end():]))
        elif between:
            _chain(diagram, [between.group(2), between.group(1), between.group(3)])
        elif CONNECTOR.search(text):
            parts = [q for p in CONNECTOR.split(text) if p and p.strip()
                     for q in re.split(r",\s*(?:and\s+)?", p) if q.strip()]
            parts = parts[:-1] + [re.sub(r"\s+and\s+", " or ", parts[-1])]
            _chain(diagram, parts)
        elif "," in text or re.search(r"\band\b", text):
            self._from_list(diagram, text)
        if len(diagram.nodes) < 2:
            diagram = Diagram()
            labels = re.findall(r"\b(Start|Begin|End|Finish|Done)\b", text) or ["Start", "End"]
            _chain(diagram, labels if len(labels) > 1 else ["Start", "End"])
        return self._finish(diagram, loop)

    def _from_list(self, diagram: Diagram, text: str) -> None:
        """Comma / 'and' list after a verb phrase, e.g. 'with a Start, a process labeled X, and an End'."""
        body = re.split(r"\b(?:with|includes?|including|showing|of)\s+|:\s*", text, maxsplit=1)
        body = body[1] if len(body) > 1 else text
        parts = [p for p in re.split(r",\s*(?:and\s+|then\s+)?|\s+and\s+(?:then\s+)?|\s+then\s+", body) if p.strip()]
        _chain(diagram, parts)

    def _finish(self, diagram: Diagram, loop) -> Diagram:
        if loop and diagram.nodes:
            target = diagram.find(_clean(loop.group(1))[0])
            source = next((n for n in reversed(diagram.nodes) if n.shape == "decision"), diagram.nodes[-1])
            if target:
                diagram.connect(source, target)
        for node in diagram.nodes:
            if node.shape == "process" and infer_shape(node.label) != "process":
                node.shape = infer_shape(node.label)
        if not diagram.nodes:
            raise GenerationError("could not find any steps in the request")
        return diagram
