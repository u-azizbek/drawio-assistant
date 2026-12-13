"""One entry point for a request: classify it, then generate, edit or explain."""
from __future__ import annotations

from dataclasses import dataclass

from .diagram import Diagram
from .diagram_editor import Editor, RuleBasedEditor
from .diagram_explainer import explain
from .diagram_generator import Generator, RuleBasedGenerator
from .intent_classifier import classify_intent
from .mermaid import to_mermaid
from .xml_utils import parse_drawio_xml, to_drawio_file, validate_drawio_xml


@dataclass
class Response:
    intent: str
    message: str
    diagram: Diagram | None = None

    @property
    def drawio(self) -> str | None:
        return to_drawio_file(self.diagram) if self.diagram else None

    @property
    def mermaid(self) -> str | None:
        return to_mermaid(self.diagram) if self.diagram else None


class Assistant:
    def __init__(self, generator: Generator | None = None, editor: Editor | None = None):
        self.generator = generator or RuleBasedGenerator()
        self.editor = editor or RuleBasedEditor()

    def handle(self, request: str, current: Diagram | str | None = None) -> Response:
        """`current` is the open diagram (Diagram or draw.io XML), if any."""
        if isinstance(current, str):
            problems = validate_drawio_xml(current)
            if problems:
                raise ValueError("the current diagram is not valid draw.io XML: " + "; ".join(problems))
            current = parse_drawio_xml(current)
        intent = classify_intent(request, has_diagram=current is not None)
        if intent.name == "explain":
            return Response("explain", explain(current), current)
        if intent.name == "edit":
            diagram, message = self.editor.edit(current, request)
            return Response("edit", message, diagram)
        diagram = self.generator.generate(request)
        return Response("generate", f"Created a flowchart with {len(diagram.nodes)} nodes "
                                    f"and {len(diagram.edges)} connections.", diagram)
