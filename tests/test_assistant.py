import json
import sys

import pytest

from conftest import ROOT

from drawio_assistant import Assistant, RuleBasedEditor, RuleBasedGenerator, explain, parse_mermaid
from drawio_assistant.app import main
from drawio_assistant.diagram_editor import EditError
from drawio_assistant.intent_classifier import classify_intent
from drawio_assistant.llm_utils import LLMGenerator, build_edit_messages
from drawio_assistant.xml_utils import validate_drawio_xml

BASE = parse_mermaid("flowchart TD\n A([Start]) --> B[Login]\n B --> C{Valid?}\n C -->|Yes| D[Dashboard]\n C -->|No| B")


def chain(d):
    return [(d.node(e.source).label, d.node(e.target).label) for e in d.edges]


@pytest.mark.parametrize("instruction, expected", [
    ("Create a linear flowchart: Start → Step 1 → Step 2 → End.",
     [("Start", "Step 1"), ("Step 1", "Step 2"), ("Step 2", "End")]),
    ("Design a flowchart that includes a Start, a process labeled 'Login', and an End.",
     [("Start", "Login"), ("Login", "End")]),
    ("Develop a flow sequence from Start to Login to End.", [("Start", "Login"), ("Login", "End")]),
    ("Create a flowchart for user input: Start → Collect Info → Valid? → Save or Retry.",
     [("Start", "Collect Info"), ("Collect Info", "Valid?"), ("Valid?", "Save"), ("Valid?", "Retry")]),
])
def test_rule_based_generator(instruction, expected):
    assert chain(RuleBasedGenerator().generate(instruction)) == expected


def test_generator_branches_and_loops():
    d = RuleBasedGenerator().generate(
        "Draw a flowchart with Start, a decision node 'Is user logged in?', and two branches: "
        "Yes → Dashboard, No → Login.")
    assert d.find("Is user logged in?").shape == "decision"
    assert {e.label for e in d.edges} == {"", "Yes", "No"}
    d = RuleBasedGenerator().generate("Design a flowchart where Start connects to 'Enter Data', then a decision "
                                      "'Valid?' leads to 'Save' or loops back to 'Enter Data'.")
    assert ("Valid?", "Enter Data") in chain(d)


@pytest.mark.parametrize("command, check", [
    ("add 'Load Profile' after 'Dashboard'", lambda d: ("Dashboard", "Load Profile") in chain(d)),
    ("add 'Check 2FA' between 'Login' and 'Valid?'",
     lambda d: ("Login", "Check 2FA") in chain(d) and ("Login", "Valid?") not in chain(d)),
    ("add a decision 'Admin?' before 'Dashboard'", lambda d: d.find("Admin?").shape == "decision"),
    ("remove 'Login'", lambda d: ("Start", "Valid?") in chain(d) and not d.find("Login")
     and all(e.source != e.target for e in d.edges)),
    ("rename 'Login' to 'Sign In'", lambda d: d.find("Sign In") and not d.find("Login")),
    ("connect 'Dashboard' to 'Start' labeled 'again'",
     lambda d: any(e.label == "again" for e in d.edges)),
    ("disconnect 'Valid?' from 'Login'", lambda d: ("Valid?", "Login") not in chain(d)),
    ("make 'Dashboard' a decision", lambda d: d.find("Dashboard").shape == "decision"),
])
def test_editor_commands(command, check):
    edited, message = RuleBasedEditor().edit(BASE, command)
    assert check(edited), message
    assert BASE.find("Login") and len(BASE.edges) == 4  # the original is not modified


def test_editor_errors_are_helpful():
    with pytest.raises(EditError, match="no node called 'Payment'"):
        RuleBasedEditor().edit(BASE, "remove 'Payment'")
    with pytest.raises(EditError, match="could not understand"):
        RuleBasedEditor().edit(BASE, "make it prettier please")


def test_explainer_mentions_structure():
    text = explain(BASE)
    assert "starts at 'Start'" in text
    assert "'Valid?' is a decision" in text
    assert "loop from 'Valid?' back to 'Login'" in text


@pytest.mark.parametrize("request_, has_diagram, intent", [
    ("Create a flowchart: Start → End", False, "generate"),
    ("explain this diagram", True, "explain"),
    ("What does this flowchart do?", True, "explain"),
    ("add 'Audit' after 'Save'", True, "edit"),
    ("rename 'A' to 'B'", True, "edit"),
    ("Draw a new flowchart for checkout", True, "generate"),
    ("add 'Audit' after 'Save'", False, "generate"),
])
def test_intent(request_, has_diagram, intent):
    assert classify_intent(request_, has_diagram).name == intent


def test_assistant_generate_edit_explain_round_trip():
    bot = Assistant()
    r = bot.handle("Start → Collect Info → Valid? → Save or Retry")
    assert r.intent == "generate" and validate_drawio_xml(r.drawio) == []
    r = bot.handle("connect 'Retry' to 'Collect Info'", r.drawio)   # current diagram given as XML
    assert r.intent == "edit" and ("Retry", "Collect Info") in chain(r.diagram)
    r = bot.handle("explain it", r.diagram)
    assert r.intent == "explain" and "loop" in r.message


class FakeChatModel:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def complete(self, messages):
        self.calls.append(messages)
        return self.answers.pop(0)


def test_llm_generator_parses_model_output():
    fake = FakeChatModel(["Sure!\n```mermaid\nflowchart TD\n  A([Start]) --> B[Pay]\n```"])
    d = LLMGenerator(fake).generate("start then pay")
    assert chain(d) == [("Start", "Pay")]
    assert fake.calls[0][-1]["content"] == "start then pay"


def test_llm_generator_retries_once_after_a_parse_error():
    fake = FakeChatModel(["I cannot draw.", "flowchart TD\n A[x] --> B[y]"])
    assert chain(LLMGenerator(fake).generate("x then y")) == [("x", "y")]
    assert "not valid Mermaid" in fake.calls[1][-1]["content"]


def test_cli_generate_validate_edit_explain(tmp_path, capsys):
    path = str(tmp_path / "flow.drawio")
    assert main(["generate", "Start → Pack → Ship → End", "-o", path]) == 0
    assert main(["validate", path]) == 0
    assert main(["edit", path, "add 'Label' after 'Pack'", "-o", path]) == 0
    assert main(["explain", path]) == 0
    assert "'Start' → 'Pack' → 'Label' → 'Ship' → 'End'" in capsys.readouterr().out
    assert main(["edit", path, "remove 'Nope'"]) == 2


def test_synthetic_data_is_valid_and_disjoint_from_evaluation_labels(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("synth", ROOT / "scripts" / "make_synthetic_data.py")
    synth = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(synth)
    out = tmp_path / "train.jsonl"
    sys_argv, sys.argv = sys.argv, ["x", "--generate", "40", "--edit", "20", "--out", str(out)]
    try:
        assert synth.main() == 0
    finally:
        sys.argv = sys_argv
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 60
    banned = synth.excluded_labels()
    for row in rows:
        target = parse_mermaid(row["mermaid"])
        assert not target.problems()
        assert not {n.label.lower() for n in target.nodes} & banned
        if row["action"] == "edit":
            assert parse_mermaid(row["diagram"]).structure() != target.structure() or row["instruction"].startswith("make")


def test_edit_prompt_uses_renumbered_ids_and_respects_few_shot():
    d = parse_mermaid("flowchart TD\n    n7([Start]) --> n9[Pack]")
    assert d.renumbered().structure() == d.structure()
    assert [n.id for n in d.renumbered().nodes] == ["A", "B"]
    messages = build_edit_messages(d, "remove 'Pack'", few_shot=False)
    assert len(messages) == 2 and "A([Start]) --> B[Pack]" in messages[1]["content"]


def test_fallback_editor_uses_rules_first_and_model_for_free_form():
    from drawio_assistant.diagram_editor import FallbackEditor
    base = parse_mermaid("flowchart TD\n    A([Start]) --> B[Pack]\n    B --> C([End])")
    fake = FakeChatModel(["flowchart TD\n    A([Start]) --> C([End])"])
    editor = FallbackEditor(LLMGenerator(fake, few_shot=False))
    assert editor.edit(base, "rename 'Pack' to 'Wrap'")[0].find("Wrap") and not fake.calls
    diagram, _ = editor.edit(base, "skip the packing")
    assert len(fake.calls) == 1 and diagram.find("Pack") is None


def test_mentioned_labels_reads_quotes_and_arrow_chains_only():
    from drawio_assistant.llm_utils import mentioned_labels
    assert mentioned_labels("Create a flowchart: Start → Pack Box → Ready? → Ship or Wait (no).") == \
        ["Start", "Pack Box", "Ready?", "Ship", "Wait"]
    assert mentioned_labels("Can you draw Start → Take Photo → End?") == ["Start", "Take Photo", "End"]
    assert mentioned_labels("a decision 'Valid?', yes → Save, no → Retry") == ["Valid?", "Save", "Retry"]
    assert mentioned_labels("Illustrate a process: Start, Sign Up, and End.") == []   # plain prose: no check


def test_answer_check_retries_then_falls_back_to_rules():
    wrong = "flowchart TD\n    A([Start]) --> B[Connect]\n    B --> C([End])"
    fake = FakeChatModel([wrong, wrong])
    llm = LLMGenerator(fake, few_shot=False)
    d = llm.generate("Create a flowchart: Start → Brew Coffee → End.")
    assert [n.label for n in d.nodes] == ["Start", "Brew Coffee", "End"]
    assert "Brew Coffee" in fake.calls[1][-1]["content"]
    assert llm.stats == {"check_retries": 1, "rule_fallbacks": 1}
    fixed = FakeChatModel([wrong, "flowchart TD\n    A([Start]) --> B[Brew Coffee]\n    B --> C([End])"])
    llm = LLMGenerator(fixed, few_shot=False)
    assert llm.generate("Create a flowchart: Start → Brew Coffee → End.").find("Brew Coffee")
    assert llm.stats == {"check_retries": 1}
    unchecked = LLMGenerator(FakeChatModel([wrong]), few_shot=False, check=False)
    assert unchecked.generate("Create a flowchart: Start → Brew Coffee → End.").find("Connect")


def test_training_data_never_uses_benchmark_edit_wordings():
    """The benchmark measures unseen wording, so these phrasings must stay out of training."""
    wordings = ["get rid of", "take out", "right after", "swap", "replace", "there should be", "change the name",
                "link ", "remove the arrow", "as the first step", "remove both", "drop "]
    rows = [json.loads(line) for line in (ROOT / "data/synthetic/train.jsonl").read_text().splitlines()]
    requests = [r["instruction"].lower() for r in rows if r["action"] == "edit"]
    bench = (ROOT / "data/benchmark/edit.jsonl").read_text().lower()
    for w in wordings:
        assert w in bench, w
        assert not any(w in request for request in requests), w
