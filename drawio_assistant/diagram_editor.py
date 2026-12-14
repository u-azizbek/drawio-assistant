"""Apply plain-English edit commands to a Diagram.

Supported commands (labels may be quoted; case does not matter):
  add 'Validate' after 'Login'            add 'Audit' between 'Save' and 'End'
  add a decision 'Valid?' before 'Save'   add 'Notify'          (appended to the end)
  connect 'Retry' to 'Login' [labeled 'again']    disconnect 'A' from 'B'
  remove 'Audit'                          rename 'Login' to 'Sign in'
  make 'Check' a decision | process | terminal | input
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from .diagram import Diagram, Node, infer_shape

Q = "'\"‘’“”"
LABEL = rf"(?:[{Q}]([^{Q}]+)[{Q}]|([\w?][\w? ]*?))"
SHAPE_WORDS = {"decision": "decision", "diamond": "decision", "process": "process", "step": "process",
               "terminal": "terminal", "start": "terminal", "end": "terminal", "ellipse": "terminal",
               "input": "io", "output": "io", "io": "io", "data": "io"}


class EditError(ValueError):
    pass


class Editor(Protocol):
    def edit(self, diagram: Diagram, instruction: str) -> tuple[Diagram, str]: ...


class FallbackEditor:
    """Exact edit commands go to the rule-based editor; anything it cannot parse goes to `fallback`
    (usually the language model), so precise commands stay precise and free-form requests still work."""

    def __init__(self, fallback: Editor, primary: Editor | None = None):
        self.primary = primary or RuleBasedEditor()
        self.fallback = fallback

    def edit(self, diagram: Diagram, instruction: str) -> tuple[Diagram, str]:
        try:
            return self.primary.edit(diagram, instruction)
        except EditError:
            return self.fallback.edit(diagram, instruction)


@dataclass
class _Match:
    groups: list[str]


def _labels(m: re.Match) -> list[str]:
    """Pair up (quoted, bare) groups into labels."""
    g = m.groups()
    return [(g[i] or g[i + 1] or "").strip() for i in range(0, len(g) - 1, 2)]


def _require(diagram: Diagram, label: str) -> Node:
    node = diagram.find(label)
    if node is None:
        known = ", ".join(f"'{n.label}'" for n in diagram.nodes)
        raise EditError(f"no node called '{label}' (nodes: {known})")
    return node


def _shape_hint(text: str) -> str | None:
    m = re.search(r"\b(decision|diamond|input|output|terminal|ellipse)\b", text, re.I)
    return SHAPE_WORDS[m.group(1).lower()] if m else None


class RuleBasedEditor:
    def edit(self, diagram: Diagram, instruction: str) -> tuple[Diagram, str]:
        d = Diagram([n for n in diagram.nodes], list(diagram.edges))  # shallow copy of lists
        d.nodes = [type(n)(n.id, n.label, n.shape) for n in diagram.nodes]
        text = re.sub(r"\s+", " ", instruction).strip().rstrip(".")
        verb = r"^(?:please\s+)?"
        article = r"(?:an?\s+|the\s+)?(?:new\s+)?(?:(?:decision|process|step|node|task|input|output|terminal)\s+)*"
        article += r"(?:(?:called|named|labell?ed)\s+)?"

        if m := re.match(rf"{verb}(?:add|insert|put)\s+{article}{LABEL}\s+between\s+{LABEL}\s+and\s+{LABEL}$", text, re.I):
            new, a, b = _labels(m)
            na, nb = _require(d, a), _require(d, b)
            node = d.add_node(new, _shape_hint(text))
            label = next((e.label for e in d.edges if e.source == na.id and e.target == nb.id), "")
            d.disconnect(na, nb)
            d.connect(na, node, label)
            d.connect(node, nb)
            return d, f"Added '{node.label}' between '{na.label}' and '{nb.label}'."

        if m := re.match(rf"{verb}(?:add|insert|put)\s+{article}{LABEL}\s+(after|before)\s+{LABEL}$", text, re.I):
            g = m.groups()
            new, where, anchor_label = (g[0] or g[1]).strip(), g[2].lower(), (g[3] or g[4]).strip()
            anchor = _require(d, anchor_label)
            node = d.add_node(new, _shape_hint(text))
            if where == "after":
                outgoing = [e for e in d.edges if e.source == anchor.id]
                d.edges = [e for e in d.edges if e.source != anchor.id]
                d.connect(anchor, node)
                for e in outgoing:
                    d.connect(node, d.node(e.target), e.label)
            else:
                incoming = [e for e in d.edges if e.target == anchor.id]
                d.edges = [e for e in d.edges if e.target != anchor.id]
                for e in incoming:
                    d.connect(d.node(e.source), node, e.label)
                d.connect(node, anchor)
            return d, f"Added '{node.label}' {where} '{anchor.label}'."

        if m := re.match(rf"{verb}(?:add|append)\s+{article}{LABEL}(?:\s+(?:at|to)\s+the\s+end)?$", text, re.I):
            new = _labels(m)[0]
            sinks = [n for n in d.nodes if not d.successors(n.id)]
            end = next((n for n in sinks if n.shape == "terminal" and n.label.lower() in {"end", "done", "finish"}), None)
            node = d.add_node(new, _shape_hint(text))
            if end and end is not node:
                for e in [e for e in d.edges if e.target == end.id]:
                    d.edges.remove(e)
                    d.connect(d.node(e.source), node, e.label)
                d.connect(node, end)
            elif sinks and sinks[-1] is not node:
                d.connect(sinks[-1], node)
            return d, f"Added '{node.label}'."

        if m := re.match(rf"{verb}(?:connect|link)\s+{LABEL}\s+(?:to|with|and)\s+{LABEL}"
                         rf"(?:\s+(?:labell?ed|with label|as)\s+{LABEL})?$", text, re.I):
            labels = _labels(m)
            a, b = _require(d, labels[0]), _require(d, labels[1])
            d.connect(a, b, labels[2] if len(labels) > 2 else "")
            return d, f"Connected '{a.label}' to '{b.label}'."

        if m := re.match(rf"{verb}(?:disconnect|unlink)\s+{LABEL}\s+(?:from|and)\s+{LABEL}$", text, re.I):
            a, b = (_require(d, x) for x in _labels(m))
            if not d.disconnect(a, b):
                raise EditError(f"'{a.label}' is not connected to '{b.label}'")
            return d, f"Removed the arrow from '{a.label}' to '{b.label}'."

        if m := re.match(rf"{verb}(?:remove|delete|drop)\s+{article}{LABEL}$", text, re.I):
            node = _require(d, _labels(m)[0])
            d.remove_node(node)
            return d, f"Removed '{node.label}' and reconnected its neighbours."

        if m := re.match(rf"{verb}(?:rename|change|relabel)\s+{LABEL}\s+(?:to|into|as)\s+{LABEL}$", text, re.I):
            old, new = _labels(m)
            if new.lower() in SHAPE_WORDS or re.match(r"^an?\s", new):
                pass  # "change X to a decision" is a shape change, handled below
            else:
                node = _require(d, old)
                node.label = new
                if node.shape == "process" and infer_shape(new) == "decision":
                    node.shape = "decision"
                return d, f"Renamed '{old}' to '{new}'."

        if m := re.match(rf"{verb}(?:make|turn|change|convert)\s+{LABEL}\s+(?:into\s+|to\s+)?(?:an?\s+)?"
                         r"(decision|diamond|process|step|terminal|ellipse|input|output)(?:\s+node)?$", text, re.I):
            g = m.groups()
            node = _require(d, (g[0] or g[1]).strip())
            node.shape = SHAPE_WORDS[g[2].lower()]
            return d, f"'{node.label}' is now a {node.shape} node."

        raise EditError("could not understand the edit. Try: add 'X' after 'Y', connect 'A' to 'B', "
                        "remove 'X', rename 'A' to 'B', make 'X' a decision")
