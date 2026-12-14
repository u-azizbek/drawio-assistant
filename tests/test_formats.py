import base64
import json
import urllib.parse
import zlib

import pytest

from conftest import ROOT
from drawio_assistant.diagram import Diagram
from drawio_assistant.layout import layout
from drawio_assistant.mermaid import MermaidError, parse_mermaid, to_mermaid
from drawio_assistant.xml_utils import parse_drawio_xml, to_drawio_file, to_drawio_xml, validate_drawio_xml

LOGIN = """flowchart TD
    A([Start]) --> B[Login]
    B --> C{Valid?}
    C -->|Yes| D[Dashboard]
    C -- No --> B
"""


def edges(d: Diagram):
    return {(d.node(e.source).label, d.node(e.target).label, e.label) for e in d.edges}


def test_parse_mermaid_shapes_and_labels():
    d = parse_mermaid(LOGIN)
    assert [(n.label, n.shape) for n in d.nodes] == [
        ("Start", "terminal"), ("Login", "process"), ("Valid?", "decision"), ("Dashboard", "process")]
    assert edges(d) == {("Start", "Login", ""), ("Login", "Valid?", ""), ("Valid?", "Dashboard", "Yes"),
                        ("Valid?", "Login", "No")}


def test_parse_mermaid_chains_groups_fences_and_quotes():
    d = parse_mermaid('Here you go:\n```mermaid\ngraph LR\n  A["Read (raw) data"] --> B & C --> D[/Save/]\n```')
    assert d.find("Read (raw) data") and d.find("Save").shape == "io"
    assert len(d.edges) == 4


def test_parse_mermaid_rejects_garbage():
    with pytest.raises(MermaidError):
        parse_mermaid("flowchart TD\n")


def test_mermaid_round_trip():
    d = parse_mermaid(LOGIN)
    assert parse_mermaid(to_mermaid(d)).structure() == d.structure()


def test_drawio_xml_is_valid_and_round_trips():
    d = parse_mermaid(LOGIN)
    xml = to_drawio_file(d)
    assert validate_drawio_xml(xml) == []
    back = parse_drawio_xml(xml)
    assert back.structure() == d.structure()
    assert [n.shape for n in back.nodes] == [n.shape for n in d.nodes]
    assert edges(back) == edges(d)


def test_reads_compressed_drawio_files():
    model = to_drawio_xml(parse_mermaid(LOGIN))
    deflate = zlib.compressobj(9, zlib.DEFLATED, -15)
    packed = base64.b64encode(deflate.compress(urllib.parse.quote(model).encode()) + deflate.flush()).decode()
    xml = f'<mxfile><diagram id="x" name="Page-1">{packed}</diagram></mxfile>'
    assert validate_drawio_xml(xml) == []
    assert parse_drawio_xml(xml).find("Dashboard")


@pytest.mark.parametrize("xml, problem", [
    ("<mxGraphModel><root><mxCell id='0'/><mxCell id='1' parent='0'/><mxCell id='1' parent='0'/></root></mxGraphModel>",
     "duplicate"),
    ("<mxGraphModel><root><mxCell id='0'/></root></mxGraphModel>", "default root"),
    ("<mxGraphModel><root><mxCell id='0'/><mxCell id='1' parent='0'/>"
     "<mxCell id='2' edge='1' parent='1' source='9' target='1'/></root></mxGraphModel>", "not a vertex"),
    ("<mxGraphModel><root>", "well-formed"),
    ("<svg/>", "expected"),
])
def test_validation_reports_problems(xml, problem):
    assert any(problem in p for p in validate_drawio_xml(xml))


def test_every_valid_dataset_sample_parses():
    rows = [json.loads(line) for line in (ROOT / "data/raw/processed/flowchart_generation_samples.jsonl").open()]
    valid = [r for r in rows if not validate_drawio_xml(r["xml"])]
    assert len(valid) >= 150
    for r in valid:
        assert parse_drawio_xml(r["xml"]).nodes


def test_layout_is_layered_and_non_overlapping():
    d = parse_mermaid(LOGIN)
    boxes = layout(d)
    y = {n.label: boxes[n.id][1] for n in d.nodes}
    assert y["Start"] < y["Login"] < y["Valid?"] < y["Dashboard"]  # the loop back to Login is ignored
    rects = list(boxes.values())
    for i, (x1, y1, w1, h1) in enumerate(rects):
        for x2, y2, w2, h2 in rects[i + 1:]:
            assert x1 + w1 <= x2 or x2 + w2 <= x1 or y1 + h1 <= y2 or y2 + h2 <= y1


def test_parser_tolerates_common_model_output_habits():
    d = parse_mermaid("flowchart TD\n    A([Start])\n        --> B[Write Code]\n        --> C[Run Tests]")
    assert d.structure()[1] == {("start", "write code"), ("write code", "run tests")}
    d = parse_mermaid("flowchart TD\n    Dashboard --> Load Profile\n    Load Profile --> End")
    assert d.structure() == ({"dashboard", "load profile", "end"},
                             {("dashboard", "load profile"), ("load profile", "end")})
    d = parse_mermaid("flowchart TD\n    ending --> B\n    subgraph S\n    B --> C\n    end")
    assert {n.label for n in d.nodes} == {"ending", "B", "C"}


def test_bare_names_keep_a_shape_when_repeated():
    d = parse_mermaid("flowchart TD\n    Start --> Step 1\n    Step 1 --> End")
    assert all(n.shape for n in d.nodes)
    assert not validate_drawio_xml(to_drawio_file(d))
