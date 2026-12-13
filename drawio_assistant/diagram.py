"""A small graph model of a flowchart that every other module works on."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SHAPES = ("terminal", "process", "decision", "io")
TERMINAL_WORDS = {"start", "end", "begin", "finish", "stop", "done", "exit"}


def infer_shape(label: str) -> str:
    """Guess a shape from a label: Start/End -> terminal, questions -> decision."""
    words = label.strip().lower()
    if words in TERMINAL_WORDS:
        return "terminal"
    if words.endswith("?") or words in {"decision", "check"}:
        return "decision"
    return "process"


def normalize_label(label: str) -> str:
    return re.sub(r"\s+", " ", label).strip().strip("'\"").strip().lower()


@dataclass
class Node:
    id: str
    label: str
    shape: str = "process"


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    label: str = ""


@dataclass
class Diagram:
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)

    # ----------------------------------------------------------------- lookup
    def renumbered(self) -> "Diagram":
        """A copy with ids A, B, C, ... in node order (the form used in prompts and training data)."""
        def letter(i: int) -> str:
            return chr(65 + i) if i < 26 else f"N{i + 1}"
        ids = {n.id: letter(i) for i, n in enumerate(self.nodes)}
        return Diagram([Node(ids[n.id], n.label, n.shape) for n in self.nodes],
                       [Edge(ids[e.source], ids[e.target], e.label) for e in self.edges])

    def node(self, node_id: str) -> Node:
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(node_id)

    def find(self, label: str) -> Node | None:
        """Node whose label matches (case and quotes ignored)."""
        key = normalize_label(label)
        for n in self.nodes:
            if normalize_label(n.label) == key:
                return n
        return None

    def successors(self, node_id: str) -> list[Edge]:
        return [e for e in self.edges if e.source == node_id]

    def predecessors(self, node_id: str) -> list[Edge]:
        return [e for e in self.edges if e.target == node_id]

    # ----------------------------------------------------------------- editing
    def _new_id(self) -> str:
        used = {n.id for n in self.nodes}
        i = len(self.nodes) + 1
        while f"n{i}" in used:
            i += 1
        return f"n{i}"

    def add_node(self, label: str, shape: str | None = None) -> Node:
        existing = self.find(label)
        if existing:
            return existing
        node = Node(self._new_id(), label.strip(), shape or infer_shape(label))
        self.nodes.append(node)
        return node

    def connect(self, source: Node, target: Node, label: str = "") -> Edge:
        edge = Edge(source.id, target.id, label)
        if not any(e.source == edge.source and e.target == edge.target for e in self.edges):
            self.edges.append(edge)
        return edge

    def remove_node(self, node: Node, bridge: bool = True) -> None:
        """Remove a node; with bridge=True its predecessors are joined to its successors."""
        preds = [e for e in self.edges if e.target == node.id and e.source != node.id]
        succs = [e for e in self.edges if e.source == node.id and e.target != node.id]
        self.edges = [e for e in self.edges if node.id not in (e.source, e.target)]
        self.nodes = [n for n in self.nodes if n.id != node.id]
        if bridge:
            for p in preds:
                for s in succs:
                    if p.source != s.target:  # never bridge a loop into a self-loop
                        self.connect(self.node(p.source), self.node(s.target), p.label or s.label)

    def disconnect(self, source: Node, target: Node) -> bool:
        before = len(self.edges)
        self.edges = [e for e in self.edges if not (e.source == source.id and e.target == target.id)]
        return len(self.edges) < before

    # ----------------------------------------------------------------- checks
    def problems(self) -> list[str]:
        ids = [n.id for n in self.nodes]
        out = []
        if len(ids) != len(set(ids)):
            out.append("duplicate node ids")
        known = set(ids)
        for e in self.edges:
            if e.source not in known or e.target not in known:
                out.append(f"edge {e.source}->{e.target} points to a missing node")
        for n in self.nodes:
            if n.shape not in SHAPES:
                out.append(f"node {n.id} has unknown shape {n.shape!r}")
        return out

    def structure(self) -> tuple[frozenset[str], frozenset[tuple[str, str]]]:
        """Label-level structure, used to compare diagrams independently of ids and layout."""
        labels = {n.id: normalize_label(n.label) for n in self.nodes}
        return (frozenset(labels.values()),
                frozenset((labels[e.source], labels[e.target]) for e in self.edges
                          if e.source in labels and e.target in labels))
