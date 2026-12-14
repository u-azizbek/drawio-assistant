"""Generate, edit and explain draw.io flowcharts from plain English."""
from .diagram import Diagram, Edge, Node
from .diagram_editor import FallbackEditor, RuleBasedEditor
from .diagram_explainer import explain
from .diagram_generator import RuleBasedGenerator
from .mermaid import parse_mermaid, to_mermaid
from .pipeline import Assistant, Response
from .xml_utils import parse_drawio_xml, to_drawio_file, to_drawio_xml, validate_drawio_xml

__all__ = ["Assistant", "Diagram", "Edge", "FallbackEditor", "Node", "Response", "RuleBasedEditor", "RuleBasedGenerator",
           "explain", "parse_drawio_xml", "parse_mermaid", "to_drawio_file", "to_drawio_xml",
           "to_mermaid", "validate_drawio_xml"]
__version__ = "0.2.0"
