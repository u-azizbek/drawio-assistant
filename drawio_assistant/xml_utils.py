"""Convert between the Diagram model and draw.io XML, and validate draw.io files.

Reads plain `<mxGraphModel>` XML as well as `.drawio` files (`<mxfile>`), including the
compressed form draw.io uses by default (deflate + base64 + URL encoding).
"""
from __future__ import annotations

import base64
import html
import re
import urllib.parse
import xml.etree.ElementTree as ET
import zlib
from xml.sax.saxutils import quoteattr

from .diagram import Diagram, Node
from .layout import _back_edges, layout

STYLES = {
    "terminal": "ellipse;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;",
    "process": "rounded=1;whiteSpace=wrap;html=1;fillColor=#dae8fc;strokeColor=#6c8ebf;",
    "decision": "rhombus;whiteSpace=wrap;html=1;fillColor=#fff2cc;strokeColor=#d6b656;",
    "io": ("shape=parallelogram;perimeter=parallelogramPerimeter;fixedSize=1;whiteSpace=wrap;html=1;"
           "fillColor=#e1d5e7;strokeColor=#9673a6;"),
}
EDGE_STYLE = "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;html=1;endArrow=classic;"
# Loops leave and re-enter on the right-hand side so they do not cut through other shapes.
BACK_EDGE_STYLE = EDGE_STYLE + "exitX=1;exitY=0.5;exitDx=0;exitDy=0;entryX=1;entryY=0.5;entryDx=0;entryDy=0;"


class DrawioError(ValueError):
    pass


# ----------------------------------------------------------------------------- writing

def to_drawio_xml(diagram: Diagram) -> str:
    """`<mxGraphModel>` XML with a computed top-down layout."""
    problems = diagram.problems()
    if problems:
        raise DrawioError("; ".join(problems))
    boxes = layout(diagram)
    cell_id = {n.id: str(i) for i, n in enumerate(diagram.nodes, start=2)}
    out = ['<mxGraphModel dx="800" dy="600" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" '
           'arrows="1" fold="1" page="1" pageScale="1" pageWidth="850" pageHeight="1100">',
           "<root>", '<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    for n in diagram.nodes:
        x, y, w, h = boxes[n.id]
        out.append(f'<mxCell id="{cell_id[n.id]}" value={quoteattr(n.label)} style="{STYLES[n.shape]}" '
                   f'vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" '
                   f'as="geometry"/></mxCell>')
    next_id = len(diagram.nodes) + 2
    back = _back_edges(diagram)
    for i, e in enumerate(diagram.edges):
        style = BACK_EDGE_STYLE if (e.source, e.target) in back else EDGE_STYLE
        out.append(f'<mxCell id="{next_id + i}" value={quoteattr(e.label)} style="{style}" edge="1" '
                   f'parent="1" source="{cell_id[e.source]}" target="{cell_id[e.target]}">'
                   f'<mxGeometry relative="1" as="geometry"/></mxCell>')
    out += ["</root>", "</mxGraphModel>"]
    return "\n".join(out)


def to_drawio_file(diagram: Diagram, name: str = "Page-1") -> str:
    """A complete, uncompressed `.drawio` document that draw.io opens directly."""
    return (f'<mxfile host="drawio-assistant">\n<diagram name={quoteattr(name)} id="page-1">\n'
            f"{to_drawio_xml(diagram)}\n</diagram>\n</mxfile>\n")


# ----------------------------------------------------------------------------- reading

def _decompress(text: str) -> str:
    raw = base64.b64decode(text.strip())
    return urllib.parse.unquote(zlib.decompress(raw, -15).decode("utf-8"))


def _graph_model(xml_text: str) -> ET.Element:
    try:
        root = ET.fromstring(xml_text.strip())
    except ET.ParseError as exc:
        raise DrawioError(f"not well-formed XML: {exc}") from exc
    if root.tag == "mxGraphModel":
        return root
    if root.tag == "mxfile":
        page = root.find("diagram")
        if page is None:
            raise DrawioError("mxfile has no <diagram> page")
        model = page.find("mxGraphModel")
        if model is not None:
            return model
        if page.text and page.text.strip():
            try:
                return ET.fromstring(_decompress(page.text))
            except Exception as exc:  # noqa: BLE001 - any decoding problem means a bad file
                raise DrawioError(f"cannot decompress diagram page: {exc}") from exc
        raise DrawioError("diagram page is empty")
    raise DrawioError(f"expected <mxGraphModel> or <mxfile>, found <{root.tag}>")


def _shape_from_style(style: str) -> str:
    style = style.lower()
    if "rhombus" in style:
        return "decision"
    if "ellipse" in style or "terminator" in style:
        return "terminal"
    if "parallelogram" in style:
        return "io"
    return "process"


def _plain(value: str) -> str:
    text = re.sub(r"<br\s*/?>", " ", value or "", flags=re.I)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", text))).strip()


def parse_drawio_xml(xml_text: str) -> Diagram:
    """Diagram from draw.io XML. Vertices without a label get their cell id as label."""
    model = _graph_model(xml_text)
    diagram = Diagram()
    vertices = {}
    for cell in model.iter("mxCell"):
        if cell.get("vertex") == "1":
            label = _plain(cell.get("value", "")) or f"node {cell.get('id')}"
            node = Node(id=cell.get("id"), label=label, shape=_shape_from_style(cell.get("style", "")))
            vertices[node.id] = node
            diagram.nodes.append(node)
    for cell in model.iter("mxCell"):
        if cell.get("edge") == "1" and cell.get("source") in vertices and cell.get("target") in vertices:
            diagram.connect(vertices[cell.get("source")], vertices[cell.get("target")], _plain(cell.get("value", "")))
    return diagram


def validate_drawio_xml(xml_text: str) -> list[str]:
    """Problems that would stop draw.io from opening the diagram correctly (empty = valid)."""
    try:
        model = _graph_model(xml_text)
    except DrawioError as exc:
        return [str(exc)]
    root = model.find("root")
    if root is None:
        return ["<mxGraphModel> has no <root>"]
    cells = list(root.iter("mxCell"))
    ids = [c.get("id") for c in cells]
    problems = []
    if None in ids:
        problems.append("a cell has no id")
    dupes = sorted({i for i in ids if i is not None and ids.count(i) > 1})
    if dupes:
        problems.append(f"duplicate cell ids: {', '.join(dupes)}")
    known = set(ids)
    if "0" not in known or "1" not in known:
        problems.append('missing the default root cells id="0" and id="1"')
    vertices = {c.get("id") for c in cells if c.get("vertex") == "1"}
    for c in cells:
        cid = c.get("id")
        if c.get("parent") and c.get("parent") not in known:
            problems.append(f"cell {cid}: parent {c.get('parent')} does not exist")
        if c.get("vertex") == "1":
            geo = c.find("mxGeometry")
            if geo is None or not geo.get("width") or not geo.get("height"):
                problems.append(f"vertex {cid}: missing geometry size")
        if c.get("edge") == "1":
            for end in ("source", "target"):
                if c.get(end) and c.get(end) not in vertices:
                    problems.append(f"edge {cid}: {end} {c.get(end)} is not a vertex")
            if not c.get("source") or not c.get("target"):
                problems.append(f"edge {cid}: not connected at both ends")
    return problems
