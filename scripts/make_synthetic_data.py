"""Generate synthetic training pairs for the language-model back end.

    python scripts/make_synthetic_data.py            # writes data/synthetic/train.jsonl

The original dataset has only 45 distinct examples that reuse a handful of labels, so a
model fine-tuned on it alone learns to rewrite unfamiliar steps into familiar ones
("Brew Coffee" -> "Connect"). This script builds varied requests and their exact answers:

* generation: linear flows, decisions with two branches and loops, in several phrasings;
* edits: a random flowchart plus an edit request (a command or a paraphrase of it), answered
  by applying the command with the rule-based editor; insertions are weighted up.

Every step and question label is checked against the evaluation sets (dataset test split
and benchmark) and any overlap is dropped, so the evaluation measures step labels the model
has never seen in training. Only the generic terminal names (Start, End, Begin, Finish,
Done) are shared.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drawio_assistant.diagram import Diagram  # noqa: E402
from drawio_assistant.diagram_editor import RuleBasedEditor  # noqa: E402
from drawio_assistant.mermaid import parse_mermaid, to_mermaid  # noqa: E402

STEPS = """Open App, Scan Barcode, Fill Form, Upload Photo, Verify Identity, Book Room, Pick Seat, Pay Deposit,
Send Invoice, Record Hours, Assign Ticket, Triage Issue, Write Report, Review Draft, Merge Branch, Build Image,
Run Linter, Back Up Database, Restore Snapshot, Rotate Keys, Approve Request, Notify Team, Schedule Meeting,
Archive Files, Import Contacts, Export Data, Compress Files, Resize Image, Translate Text, Sign Contract,
Measure Temperature, Water Plants, Feed Cat, Wash Dishes, Chop Vegetables, Preheat Oven, Bake Cake, Set Table,
Charge Battery, Update Firmware, Restart Router, Plug In Cable, Calibrate Sensor, Print Badge, Check Out Book,
Return Book, Order Parts, Inspect Shipment, Label Pallet, Load Truck, Plan Route, Deliver Package, Collect Signature,
Refund Customer, Close Ticket, Log Incident, Page On-Call, Roll Back Release, Tag Release, Publish Notes,
Draft Email, Attach File, Encrypt Message, Decrypt Payload, Hash Password, Create Account, Send OTP, Reset Session,
Fetch Weather, Plot Chart, Fit Model, Tune Parameters, Split Dataset, Normalize Features, Label Images,
Collect Feedback, Analyze Survey, Prepare Slides, Rehearse Talk, Present Results, Grade Exam, Enroll Student,
Issue Certificate, Register Vehicle, Renew License, Pay Fine, File Claim, Assess Damage, Approve Payout,
Call Customer, Confirm Address, Pack Order, Weigh Parcel, Print Receipt, Clean Room, Restock Shelf, Count Inventory,
Mix Paint, Sand Surface, Apply Primer, Paint Wall, Let Dry, Tune Guitar, Record Track, Mix Audio, Master Album""".split(",")
QUESTIONS = """Is it valid?, In stock?, Payment ok?, Approved?, Tests passed?, Signed in?, Battery low?, Room free?,
Weather good?, Budget left?, File too big?, Customer happy?, Within limit?, Address found?, Code correct?,
Error found?, Ticket urgent?, Data complete?, Seat available?, Parcel heavy?, Paint dry?, Exam passed?,
Damage covered?, Key expired?, Queue empty?""".split(",")
ENDINGS = [("Start", "End"), ("Begin", "Finish"), ("Start", "Done")]
TERMINALS = {"start", "end", "begin", "finish", "done"}
VERBS = ["Create", "Draw", "Make", "Build", "Design", "Generate", "Sketch", "Produce", "Show", "Give me"]
LOOP_LABELS = ["No", "retry", "try again"]


def excluded_labels() -> set[str]:
    labels: set[str] = set()
    for path in [ROOT / "data/processed/test.jsonl", ROOT / "data/benchmark/generate.jsonl",
                 ROOT / "data/benchmark/edit.jsonl"]:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("mermaid", "expected", "diagram"):
                if row.get(key):
                    labels |= {n.label.lower() for n in parse_mermaid(row[key]).nodes}
    return labels - TERMINALS


def chain(labels: list[str], start: str, end: str | None) -> Diagram:
    d = Diagram()
    nodes = [d.add_node(start, "terminal")] + [d.add_node(x) for x in labels]
    if end:
        nodes.append(d.add_node(end, "terminal"))
    for a, b in zip(nodes, nodes[1:]):
        d.connect(a, b)
    return d


def q(label: str, rng: random.Random) -> str:
    return f"'{label}'" if rng.random() < 0.35 else label


def generation_example(rng: random.Random, steps: list[str], questions: list[str]) -> tuple[str, Diagram]:
    verb = rng.choice(VERBS)
    start, end = rng.choice(ENDINGS)
    kind = rng.choices(["chain", "decision", "loop"], [0.5, 0.3, 0.2])[0]
    if kind == "chain":
        k = rng.randint(1, 5)
        labels = rng.sample(steps, k)
        with_end = rng.random() < 0.75
        d = chain(labels, start, end if with_end else None)
        names = [start, *labels] + ([end] if with_end else [])
        style = rng.randrange(5)
        if style == 0:
            text = f"{verb} a flowchart: {' → '.join(names)}."
        elif style == 1:
            text = f"{verb} a flowchart from {' to '.join(q(n, rng) for n in names)}."
        elif style == 2:
            text = f"{verb} a flow: {', '.join(names)}."
        elif style == 3:
            middle = ", ".join(f"a process labeled '{x}'" for x in labels)
            text = f"{verb} a flowchart with {start}, {middle}" + (f", and {'an' if end[0] in 'AEIOU' else 'a'} {end}." if with_end else ".")
        else:
            text = f"{verb} a linear diagram: {' -> '.join(names)}."
        return text, d

    labels = rng.sample(steps, rng.randint(0, 2))
    question = rng.choice(questions)
    d = chain(labels, start, None)
    last = d.nodes[-1]
    decision = d.add_node(question, "decision")
    d.connect(last, decision)
    yes = d.add_node(rng.choice([s for s in steps if s not in labels]))
    d.connect(decision, yes, "Yes")
    lead = [start, *labels, question]
    if kind == "decision":
        no = d.add_node(rng.choice([s for s in steps if s not in labels and s != yes.label]))
        d.connect(decision, no, "No")
        style = rng.randrange(3)
        if style == 0:
            text = f"{verb} a flowchart: {' → '.join(lead)} → {yes.label} or {no.label}."
        elif style == 1:
            text = (f"{verb} a flowchart with {' then '.join(lead[:-1])}, a decision {q(question, rng)}, "
                    f"and two branches: Yes → {yes.label}, No → {no.label}.")
        else:
            text = (f"{verb} a flowchart: {' → '.join(lead)}. If yes, go to {q(yes.label, rng)}; "
                    f"otherwise go to {q(no.label, rng)}.")
        return text, d
    target = d.nodes[rng.randrange(0, len(labels) + 1)]  # loop back to the start or a step
    d.connect(decision, target, rng.choice(LOOP_LABELS))
    text = (f"{verb} a flowchart where {' leads to '.join(q(x, rng) for x in lead[:-1])}, then a decision "
            f"{q(question, rng)} leads to {q(yes.label, rng)} or loops back to {q(target.label, rng)}.")
    return text, d


# Other ways to say each edit. Phrasings used in the benchmark ("get rid of", "take out",
# "right after", "swap", "replace ... with", "there should be", "change the name of", "link",
# "remove the arrow from", ...) are deliberately left out, so it still tests unseen wording.
PARAPHRASES = {
    "after": ["place '{x}' directly following '{a}'", "'{x}' should follow '{a}'", "insert a node '{x}' after '{a}'"],
    "before": ["place '{x}' ahead of '{a}'", "'{x}' should precede '{a}'", "insert a node '{x}' before '{a}'"],
    "between": ["place '{x}' in between '{a}' and '{b}'", "split the arrow from '{a}' to '{b}' with '{x}'"],
    "append": ["append '{x}'", "add '{x}' as the last step"],
    "remove": ["erase '{a}'", "eliminate the '{a}' node", "cut '{a}' out of the flow", "please remove '{a}'"],
    "rename": ["relabel '{a}' as '{x}'", "'{a}' should be called '{x}'", "call '{a}' '{x}' instead"],
    "connect": ["add an arrow from '{a}' to '{b}'", "make '{a}' lead to '{b}'"],
    "disconnect": ["delete the arrow between '{a}' and '{b}'", "'{a}' should no longer lead to '{b}'"],
}
# Insertions are where the first fine-tuned model made most of its edit mistakes, so they get
# more weight.
OP_WEIGHTS = {"after": 3, "before": 2, "between": 3, "append": 1, "remove": 1.5, "rename": 1,
              "connect": 1, "disconnect": 1, "shape": 0.5}


def edit_example(rng: random.Random, steps: list[str], questions: list[str],
                 editor: RuleBasedEditor) -> tuple[str, Diagram, Diagram] | None:
    """A random flowchart and an edit. The answer comes from applying the canonical command
    with the rule-based editor; the request shown to the model is that command or a paraphrase."""
    _, base = generation_example(rng, steps, questions)
    labels = [n.label for n in base.nodes]
    fresh = rng.choice([s for s in steps if s not in labels])
    a, b = rng.choice(labels), rng.choice(labels)
    edges = [(base.node(e.source).label, base.node(e.target).label) for e in base.edges]
    op = rng.choices(list(OP_WEIGHTS), list(OP_WEIGHTS.values()))[0]
    if op in ("between", "disconnect"):
        if not edges:
            return None
        a, b = rng.choice(edges)
    canonical = {
        "after": f"{rng.choice(['add', 'insert'])} '{fresh}' after '{a}'",
        "before": f"{rng.choice(['add', 'insert'])} '{fresh}' before '{a}'",
        "between": f"add '{fresh}' between '{a}' and '{b}'",
        "append": f"add '{fresh}'",
        "remove": f"{rng.choice(['remove', 'delete'])} '{a}'",
        "rename": f"rename '{a}' to '{fresh}'",
        "connect": f"connect '{a}' to '{b}'" + (f" labeled '{rng.choice(LOOP_LABELS)}'" if rng.random() < 0.3 else ""),
        "disconnect": f"disconnect '{a}' from '{b}'",
        "shape": f"make '{a}' a {rng.choice(['decision', 'process', 'terminal'])}",
    }[op]
    try:
        result, _ = editor.edit(base, canonical)
    except ValueError:
        return None
    if result.problems() or to_mermaid(result.renumbered()) == to_mermaid(base.renumbered()):
        return None  # invalid or no-op edit
    text = canonical
    if op in PARAPHRASES and "labeled" not in canonical and rng.random() < 0.5:
        text = rng.choice(PARAPHRASES[op]).format(x=fresh, a=a, b=b)
    return text, base, result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", type=int, default=420)
    ap.add_argument("--edit", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "data/synthetic/train.jsonl"))
    args = ap.parse_args()

    banned = excluded_labels()
    steps = [s.strip() for s in STEPS if s.strip() and s.strip().lower() not in banned]
    questions = [s.strip() for s in QUESTIONS if s.strip() and s.strip().lower() not in banned]
    print(f"{len(steps)} step labels and {len(questions)} questions after removing "
          f"{len(STEPS) + len(QUESTIONS) - len(steps) - len(questions)} that appear in evaluation sets")
    rng, editor, rows, seen = random.Random(args.seed), RuleBasedEditor(), [], set()
    while sum(r["action"] == "generate" for r in rows) < args.generate:
        text, d = generation_example(rng, steps, questions)
        if text not in seen:
            seen.add(text)
            rows.append({"instruction": text, "mermaid": to_mermaid(d.renumbered()), "action": "generate"})
    while sum(r["action"] == "edit" for r in rows) < args.edit:
        example = edit_example(rng, steps, questions, editor)
        if example and example[0] + str(example[1]) not in seen:
            text, base, result = example
            seen.add(text + str(base))
            rows.append({"instruction": text, "diagram": to_mermaid(base.renumbered()),
                         "mermaid": to_mermaid(result.renumbered()), "action": "edit"})
    rng.shuffle(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"wrote {len(rows)} examples to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
