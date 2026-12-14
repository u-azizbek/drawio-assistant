"""Clean the raw instruction → XML dataset and split it into train / test.

    python scripts/preprocess_data.py

- parses every target XML and drops samples that are invalid or have no connections;
- removes duplicates (same instruction and same graph; most raw rows differ only in coordinates);
- converts each target to Mermaid, the format the language model is trained to write;
- splits by instruction (deterministic hash), so a test instruction never appears in training.
"""
from __future__ import annotations

import hashlib
import json
import string
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drawio_assistant.diagram import Diagram, Node  # noqa: E402
from drawio_assistant.mermaid import to_mermaid  # noqa: E402
from drawio_assistant.xml_utils import parse_drawio_xml, validate_drawio_xml  # noqa: E402

RAW = ROOT / "data" / "raw" / "processed" / "flowchart_generation_samples.jsonl"
OUT = ROOT / "data" / "processed"
TEST_FRACTION = 0.2


def short_ids(diagram: Diagram) -> Diagram:
    """Rename node ids to A, B, C… so the Mermaid targets are short and uniform."""
    names = {n.id: string.ascii_uppercase[i] if i < 26 else f"N{i}" for i, n in enumerate(diagram.nodes)}
    out = Diagram([Node(names[n.id], n.label, n.shape) for n in diagram.nodes])
    for e in diagram.edges:
        out.connect(out.node(names[e.source]), out.node(names[e.target]), e.label)
    return out


def split_of(instruction: str) -> str:
    h = int(hashlib.sha256(instruction.lower().encode()).hexdigest(), 16) % 1000
    return "test" if h < TEST_FRACTION * 1000 else "train"


def main() -> int:
    rows = [json.loads(line) for line in RAW.read_text().splitlines() if line.strip()]
    stats, seen, out = Counter(raw=len(rows)), set(), {"train": [], "test": []}
    for row in rows:
        if validate_drawio_xml(row["xml"]):
            stats["invalid_xml"] += 1
            continue
        diagram = short_ids(parse_drawio_xml(row["xml"]))
        if not diagram.edges:
            stats["no_connections"] += 1
            continue
        key = (row["instruction"].strip().lower(), diagram.structure())
        if key in seen:
            stats["duplicates"] += 1
            continue
        seen.add(key)
        split = split_of(row["instruction"])
        out[split].append({"instruction": row["instruction"].strip(), "mermaid": to_mermaid(diagram),
                           "action": row.get("action", "generate")})
    OUT.mkdir(parents=True, exist_ok=True)
    for split, items in out.items():
        (OUT / f"{split}.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
        stats[split] = len(items)
    print(json.dumps(dict(stats), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
