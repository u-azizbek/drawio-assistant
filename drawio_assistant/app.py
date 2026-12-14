"""Command line interface.

  drawio-assistant generate "Start → Login → Valid? → Dashboard or Retry" -o login.drawio
  drawio-assistant edit login.drawio "add 'Audit' after 'Dashboard'" -o login.drawio
  drawio-assistant explain login.drawio
  drawio-assistant validate some.drawio
  drawio-assistant convert flow.mmd -o flow.drawio          (Mermaid -> draw.io)
  add --llm [--model NAME] [--adapter DIR] to use a language model instead of the rules
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .diagram_editor import EditError
from .diagram_explainer import explain
from .diagram_generator import GenerationError
from .mermaid import MermaidError, parse_mermaid, to_mermaid
from .xml_utils import DrawioError, parse_drawio_xml, to_drawio_file, validate_drawio_xml


def _backends(args):
    if not getattr(args, "llm", False):
        return None, None
    from .llm_utils import HFChatModel, LLMGenerator
    from .diagram_editor import FallbackEditor
    llm = LLMGenerator(HFChatModel(args.model, args.adapter), few_shot=args.adapter is None)
    return llm, FallbackEditor(llm)


def _write(diagram, args) -> None:
    if args.mermaid:
        print(to_mermaid(diagram))
    if args.output:
        Path(args.output).write_text(to_drawio_file(diagram))
        print(f"wrote {args.output}", file=sys.stderr)
    elif not args.mermaid:
        print(to_drawio_file(diagram))


def _load(path: str):
    xml = Path(path).read_text()
    problems = validate_drawio_xml(xml)
    if problems:
        raise DrawioError("; ".join(problems))
    return parse_drawio_xml(xml)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="drawio-assistant", description="Generate, edit and explain draw.io flowcharts.")
    sub = parser.add_subparsers(dest="command", required=True)

    def outputs(p):
        p.add_argument("-o", "--output", help="write a .drawio file (default: print it)")
        p.add_argument("--mermaid", action="store_true", help="also print the Mermaid version")

    def llm_flags(p):
        p.add_argument("--llm", action="store_true", help="use a language model instead of the rules")
        p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
        p.add_argument("--adapter", help="LoRA adapter directory from scripts/finetune_llm.py")

    p = sub.add_parser("generate", help="new diagram from a description")
    p.add_argument("instruction")
    outputs(p)
    llm_flags(p)
    p = sub.add_parser("edit", help="change an existing .drawio file")
    p.add_argument("file")
    p.add_argument("instruction")
    outputs(p)
    llm_flags(p)
    p = sub.add_parser("explain", help="describe a .drawio file in plain English")
    p.add_argument("file")
    p = sub.add_parser("validate", help="check that a file is valid draw.io XML")
    p.add_argument("file")
    p = sub.add_parser("convert", help="convert a Mermaid flowchart to draw.io")
    p.add_argument("file")
    outputs(p)

    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            generator, _ = _backends(args)
            from .diagram_generator import RuleBasedGenerator
            _write((generator or RuleBasedGenerator()).generate(args.instruction), args)
        elif args.command == "edit":
            _, editor = _backends(args)
            from .diagram_editor import RuleBasedEditor
            diagram, message = (editor or RuleBasedEditor()).edit(_load(args.file), args.instruction)
            print(message, file=sys.stderr)
            _write(diagram, args)
        elif args.command == "explain":
            print(explain(_load(args.file)))
        elif args.command == "validate":
            problems = validate_drawio_xml(Path(args.file).read_text())
            print("valid" if not problems else "\n".join(f"- {p}" for p in problems))
            return 0 if not problems else 1
        elif args.command == "convert":
            _write(parse_mermaid(Path(args.file).read_text()), args)
    except (EditError, GenerationError, MermaidError, DrawioError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
