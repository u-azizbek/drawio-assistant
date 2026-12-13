"""Describe a diagram in plain English, without a model."""
from __future__ import annotations

from .diagram import Diagram, Node
from .layout import _back_edges


def _q(node: Node) -> str:
    return f"'{node.label}'"


def explain(diagram: Diagram) -> str:
    if not diagram.nodes:
        return "The diagram is empty."
    n_nodes, n_edges = len(diagram.nodes), len(diagram.edges)
    decisions = [n for n in diagram.nodes if n.shape == "decision"]
    starts = ([n for n in diagram.nodes if not diagram.predecessors(n.id)]
              or [n for n in diagram.nodes if n.shape == "terminal" and n.label.lower() in {"start", "begin"}]
              or [diagram.nodes[0]])
    ends = [n for n in diagram.nodes if not diagram.successors(n.id)]
    back = _back_edges(diagram)

    linear = not decisions and all(len(diagram.successors(n.id)) <= 1 for n in diagram.nodes)
    summary = (f"This is a {'linear ' if linear else ''}flowchart with {n_nodes} node{'s' * (n_nodes != 1)} "
               f"and {n_edges} connection{'s' * (n_edges != 1)}")
    if decisions:
        summary += f", including {len(decisions)} decision{'s' * (len(decisions) != 1)}"
    lines = [summary + "."]
    lines.append(("It starts at " if len(starts) == 1 else "It has several entry points: ")
                 + ", ".join(_q(n) for n in starts) + ".")

    # Walk the main path from the first start node, following the first forward edge.
    path, seen, node = [], set(), starts[0]
    while node and node.id not in seen:
        path.append(node)
        seen.add(node.id)
        forward = [e for e in diagram.successors(node.id) if (e.source, e.target) not in back]
        node = diagram.node(forward[0].target) if len(forward) == 1 else None
    if len(path) > 1:
        lines.append("The flow goes " + " → ".join(_q(n) for n in path) + ".")

    for d in decisions:
        options = diagram.successors(d.id)
        if options:
            parts = [f"{_q(diagram.node(e.target))}" + (f" if {e.label}" if e.label else "") for e in options]
            lines.append(f"{_q(d)} is a decision that leads to " + ", or ".join(parts) + ".")
    for s, t in sorted(back):
        lines.append(f"There is a loop from {_q(diagram.node(s))} back to {_q(diagram.node(t))}.")
    isolated = [n for n in diagram.nodes if not diagram.successors(n.id) and not diagram.predecessors(n.id)]
    if isolated and n_nodes > 1:
        lines.append("Not connected to anything: " + ", ".join(_q(n) for n in isolated) + ".")
    if ends:
        lines.append(("It ends at " if len(ends) == 1 else "It can end at ") + ", ".join(_q(n) for n in ends) + ".")
    return " ".join(lines)
