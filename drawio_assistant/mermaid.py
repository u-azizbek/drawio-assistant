"""Read and write Mermaid flowchart syntax.

Small language models write Mermaid far more reliably than raw draw.io XML: it is short,
common in their training data, and has no ids or coordinates to get wrong. The assistant
therefore asks the model for Mermaid and converts it to draw.io XML itself.

Supported: `flowchart`/`graph` headers, node shapes `A[process]`, `A(rounded)`,
`A([terminal])`, `A((circle))`, `A{decision}`, `A[/input-output/]`, quoted labels,
edges `-->`, `---`, `-.->`, `==>`, edge labels `-->|yes|` and `-- yes -->`, chains
`A --> B --> C` and `&` groups.
"""
from __future__ import annotations

import re

from .diagram import Diagram, Node, infer_shape

_SHAPES = [  # (open, close, shape), longest delimiters first
    ("([", "])", "terminal"), ("((", "))", "terminal"), ("[/", "/]", "io"), ("[\\", "\\]", "io"),
    ("{{", "}}", "decision"), ("[", "]", "process"), ("(", ")", "process"), ("{", "}", "decision"),
]
_TO_MERMAID = {"terminal": ("([", "])"), "process": ("[", "]"), "decision": ("{", "}"), "io": ("[/", "/]")}
_ARROW = re.compile(r"\s*(?:--\s*([^-|>][^>]*?)\s*-->|-->\s*\|([^|]*)\||-\.->\s*\|([^|]*)\||==>\s*\|([^|]*)\||"
                    r"-->|---|-\.->|==>|--)\s*")
_ID = re.compile(r"[A-Za-z0-9_À-￿]+")


class MermaidError(ValueError):
    pass


def extract_mermaid(text: str) -> str:
    """The Mermaid part of a model answer (inside ``` fences if present)."""
    fenced = re.search(r"```(?:mermaid)?\s*\n(.*?)(?:```|$)", text, re.S)
    body = fenced.group(1) if fenced else text
    start = re.search(r"^\s*(flowchart|graph)\b", body, re.M)
    return body[start.start():].strip() if start else body.strip()


def _parse_node(token: str, diagram: Diagram, ids: dict[str, Node], in_edge: bool = False) -> Node:
    token = token.strip()
    m = _ID.match(token)
    if not m:
        raise MermaidError(f"cannot read node {token!r}")
    node_id, rest = m.group(0), token[m.end():].strip()
    label, shape = None, None
    if in_edge and rest and not re.search(r"[\[\](){}|]", token):
        # Tolerate a bare multi-word name such as `Load Profile` (common in model output).
        node_id, label, rest = re.sub(r"\W+", "_", token), token, ""
        shape = infer_shape(label)
    if rest:
        for open_, close, sh in _SHAPES:
            if rest.startswith(open_) and rest.endswith(close):
                label, shape = rest[len(open_):len(rest) - len(close)].strip().strip('"'), sh
                break
        else:
            raise MermaidError(f"cannot read node shape in {token!r}")
    if node_id in ids:
        node = ids[node_id]
        if label:
            node.label, node.shape = label, shape
        return node
    label = label or node_id
    node = Node(id=node_id, label=label, shape=shape or infer_shape(label))
    diagram.nodes.append(node)
    ids[node_id] = node
    return node


def _split_statement(line: str) -> tuple[list[str], list[str]]:
    """Split `A --> B -->|x| C` into node groups and edge labels, ignoring arrows in labels."""
    parts, labels, depth, start, i = [], [], 0, 0, 0
    while i < len(line):
        ch = line[i]
        if ch in "[({":
            depth += 1
        elif ch in "])}":
            depth -= 1
        elif depth == 0:
            m = _ARROW.match(line, i)
            if m and m.group(0).strip():
                parts.append(line[start:i])
                labels.append(next((g for g in m.groups() if g), "").strip().strip('"'))
                i = start = m.end()
                continue
        i += 1
    parts.append(line[start:])
    return parts, labels


def parse_mermaid(text: str) -> Diagram:
    diagram, ids = Diagram(), {}
    lines: list[str] = []
    for raw in extract_mermaid(text).splitlines():
        line = raw.split("%%")[0].strip().rstrip(";")
        arrow = _ARROW.match(line)
        if lines and line and arrow and arrow.group(0).strip():
            lines[-1] += " " + line  # a chain continued on the next line: `A\n  --> B`
        else:
            lines.append(line)
    for line in lines:
        if not line or re.match(r"^(flowchart|graph)\b", line) or re.match(r"^end\s*$", line) or line.startswith(
                ("classDef", "class ", "style ", "linkStyle", "subgraph", "click ", "direction")):
            continue
        parts, labels = _split_statement(line)
        groups = [[_parse_node(tok, diagram, ids, len(parts) > 1) for tok in part.split("&") if tok.strip()] for part in parts]
        for (sources, targets), label in zip(zip(groups, groups[1:]), labels):
            for s in sources:
                for t in targets:
                    diagram.connect(s, t, label)
    if not diagram.nodes:
        raise MermaidError("no nodes found")
    return diagram


def to_mermaid(diagram: Diagram, direction: str = "TD") -> str:
    def node_ref(node: Node) -> str:
        open_, close = _TO_MERMAID.get(node.shape, ("[", "]"))
        label = node.label.replace('"', "'")
        return f'{node.id}{open_}"{label}"{close}' if re.search(r"[()\[\]{}|]", label) else f"{node.id}{open_}{label}{close}"

    lines = [f"flowchart {direction}"]
    declared = set()
    for e in diagram.edges:
        src, dst = diagram.node(e.source), diagram.node(e.target)
        left = node_ref(src) if src.id not in declared else src.id
        right = node_ref(dst) if dst.id not in declared else dst.id
        declared |= {src.id, dst.id}
        arrow = f"-->|{e.label}|" if e.label else "-->"
        lines.append(f"    {left} {arrow} {right}")
    for n in diagram.nodes:
        if n.id not in declared:
            lines.append(f"    {node_ref(n)}")
    return "\n".join(lines)
