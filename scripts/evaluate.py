"""Evaluate generators and the editor.

    python scripts/evaluate.py                                    # rule-based back end
    python scripts/evaluate.py --llm                              # Qwen2.5-0.5B-Instruct, few-shot
    python scripts/evaluate.py --llm --adapter outputs/lora       # fine-tuned LoRA adapter

Generation is scored on two sets: the held-out split of the original dataset
(data/processed/test.jsonl) and a hand-written benchmark with more varied wording and
domains (data/benchmark/generate.jsonl). Edits are scored on data/benchmark/edit.jsonl.

Metrics, computed on node labels (case-insensitive) and connections between them:
  valid    the output parses and converts to draw.io XML that passes validation
  node F1  overlap of node labels with the target
  edge F1  overlap of (source label, target label) connections with the target
  exact    nodes and connections both match exactly
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drawio_assistant.diagram import Diagram  # noqa: E402
from drawio_assistant.diagram_editor import RuleBasedEditor  # noqa: E402
from drawio_assistant.diagram_generator import RuleBasedGenerator  # noqa: E402
from drawio_assistant.mermaid import parse_mermaid  # noqa: E402
from drawio_assistant.xml_utils import to_drawio_file, validate_drawio_xml  # noqa: E402


def f1(pred: set, gold: set) -> float:
    if not pred and not gold:
        return 1.0
    tp = len(pred & gold)
    return 0.0 if tp == 0 else 2 * tp / (len(pred) + len(gold))


def score(pred: Diagram | None, gold: Diagram) -> dict:
    if pred is None:
        return dict(valid=0.0, node_f1=0.0, edge_f1=0.0, exact=0.0)
    try:
        valid = float(not validate_drawio_xml(to_drawio_file(pred)))
    except ValueError:
        valid = 0.0
    (pn, pe), (gn, ge) = pred.structure(), gold.structure()
    return dict(valid=valid, node_f1=f1(set(pn), set(gn)), edge_f1=f1(set(pe), set(ge)),
                exact=float(pn == gn and pe == ge))


def run(items, predict) -> tuple[dict, list]:
    rows, failures, t0 = [], [], time.perf_counter()
    for item in items:
        try:
            pred = predict(item)
        except Exception as exc:  # noqa: BLE001 - a failed prediction scores zero
            pred, error = None, str(exc)
        else:
            error = ""
        s = score(pred, parse_mermaid(item.get("expected") or item["mermaid"]))
        rows.append(s)
        if s["exact"] < 1:
            failures.append((item["instruction"], error or "structure differs"))
    n = len(rows)
    mean = {k: sum(r[k] for r in rows) / n for k in rows[0]}
    mean["n"], mean["seconds"] = n, (time.perf_counter() - t0) / n
    return mean, failures


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter")
    ap.add_argument("--no-check", action="store_true", help="turn off the answer check (for comparison)")
    ap.add_argument("--show-failures", action="store_true")
    args = ap.parse_args()

    if args.llm:
        from drawio_assistant.llm_utils import HFChatModel, LLMGenerator
        llm = LLMGenerator(HFChatModel(args.model, args.adapter), few_shot=args.adapter is None,
                           check=not args.no_check)
        name = f"{args.model}" + (f" + LoRA ({args.adapter})" if args.adapter else " (few-shot)")
        name += ", no answer check" if args.no_check else ", with answer check"
        generate, editor = llm.generate, llm
        from drawio_assistant.diagram_editor import FallbackEditor
        hybrid = FallbackEditor(llm)
    else:
        name, generate, editor = "rule-based", RuleBasedGenerator().generate, RuleBasedEditor()

    sets = [("dataset test split", ROOT / "data/processed/test.jsonl", lambda i: generate(i["instruction"])),
            ("benchmark: generate", ROOT / "data/benchmark/generate.jsonl", lambda i: generate(i["instruction"])),
            ("benchmark: edit", ROOT / "data/benchmark/edit.jsonl",
             lambda i: editor.edit(parse_mermaid(i["diagram"]), i["instruction"])[0])]
    if args.llm:
        sets.append(("benchmark: edit, rules first", ROOT / "data/benchmark/edit.jsonl",
                     lambda i: hybrid.edit(parse_mermaid(i["diagram"]), i["instruction"])[0]))
    print(f"### {name}\n")
    print("| set | n | valid | node F1 | edge F1 | exact | s / item |")
    print("|---|---|---|---|---|---|---|")
    all_failures = []
    for label, path, fn in sets:
        mean, failures = run(load(path), fn)
        all_failures += [(label, *f) for f in failures]
        print(f"| {label} | {mean['n']} | {mean['valid']:.0%} | {mean['node_f1']:.2f} | {mean['edge_f1']:.2f} "
              f"| {mean['exact']:.0%} | {mean['seconds']:.2f} |")
    if args.llm:
        print(f"\nmodel back end: {dict(llm.stats) or 'no retries or fallbacks'}")
    if args.show_failures:
        print()
        for label, instruction, why in all_failures:
            print(f"- [{label}] {instruction} — {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
