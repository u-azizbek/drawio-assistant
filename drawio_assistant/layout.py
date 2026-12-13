"""Layered top-down layout (a compact Sugiyama-style layout).

1. Back edges found by depth-first search are ignored, so loops do not break layering.
2. Each node's rank is its longest-path distance from a source node.
3. Nodes in a rank are ordered by the average position of their parents (barycentre),
   which keeps branches under the decision they come from and reduces crossings.
"""
from __future__ import annotations

from .diagram import Diagram

SIZES = {"terminal": (120, 50), "process": (140, 60), "decision": (150, 90), "io": (150, 60)}
H_GAP, V_GAP, MARGIN = 50, 50, 40


def _back_edges(diagram: Diagram) -> set[tuple[str, str]]:
    state, back = {}, set()
    succ = {n.id: [e.target for e in diagram.edges if e.source == n.id] for n in diagram.nodes}
    roots = [n.id for n in diagram.nodes if not any(e.target == n.id for e in diagram.edges)] + \
            [n.id for n in diagram.nodes]

    for root in roots:
        if root in state:
            continue
        stack = [(root, iter(succ[root]))]
        state[root] = "active"
        while stack:
            node, children = stack[-1]
            child = next(children, None)
            if child is None:
                state[node] = "done"
                stack.pop()
            elif state.get(child) == "active":
                back.add((node, child))
            elif child not in state:
                state[child] = "active"
                stack.append((child, iter(succ[child])))
    return back


def layout(diagram: Diagram) -> dict[str, tuple[int, int, int, int]]:
    """(x, y, width, height) for every node id."""
    if not diagram.nodes:
        return {}
    back = _back_edges(diagram)
    forward = [(e.source, e.target) for e in diagram.edges
               if (e.source, e.target) not in back and e.source != e.target]
    rank = {n.id: 0 for n in diagram.nodes}
    for _ in range(len(diagram.nodes)):  # longest path; DAG after removing back edges
        changed = False
        for s, t in forward:
            if rank[t] < rank[s] + 1:
                rank[t], changed = rank[s] + 1, True
        if not changed:
            break

    layers: dict[int, list[str]] = {}
    for n in diagram.nodes:  # keep input order as the initial order
        layers.setdefault(rank[n.id], []).append(n.id)
    position: dict[str, float] = {}
    for r in sorted(layers):
        initial = {node_id: i for i, node_id in enumerate(layers[r])}
        centred = {node_id: i - (len(layers[r]) - 1) / 2 for node_id, i in initial.items()}

        def desired(node_id):
            parents = [position[s] for s, t in forward if t == node_id and s in position]
            return sum(parents) / len(parents) if parents else centred[node_id]
        wanted = {node_id: desired(node_id) for node_id in layers[r]}
        layers[r].sort(key=lambda node_id: (wanted[node_id], initial[node_id]))
        xs = [wanted[node_id] for node_id in layers[r]]
        for i in range(1, len(xs)):                     # keep at least one column between nodes
            xs[i] = max(xs[i], xs[i - 1] + 1)
        shift = sum(wanted.values()) / len(xs) - sum(xs) / len(xs)
        for node_id, x in zip(layers[r], xs):
            position[node_id] = x + shift

    shape = {n.id: n.shape for n in diagram.nodes}
    column = max(w for w, _ in SIZES.values()) + H_GAP
    left = min(position.values())
    boxes, y = {}, MARGIN
    for r in sorted(layers):
        row_height = max(SIZES.get(shape[i], SIZES["process"])[1] for i in layers[r])
        for node_id in layers[r]:
            w, h = SIZES.get(shape[node_id], SIZES["process"])
            x = MARGIN + (position[node_id] - left) * column + (column - H_GAP - w) / 2
            boxes[node_id] = (int(x), int(y + (row_height - h) / 2), w, h)
        y += row_height + V_GAP
    return boxes
