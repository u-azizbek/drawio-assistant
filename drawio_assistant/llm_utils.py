"""Language-model back end: a causal LM writes Mermaid, which is converted to a Diagram.

Works with any Hugging Face chat model (default: Qwen2.5-0.5B-Instruct, small enough for a
laptop CPU) and, optionally, a LoRA adapter produced by scripts/finetune_llm.py.
torch and transformers are imported only when a model is actually loaded.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .diagram import Diagram, normalize_label
from .diagram_generator import ARROW, QUOTED, RuleBasedGenerator
from .mermaid import MermaidError, extract_mermaid, parse_mermaid, to_mermaid

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM_PROMPT = (
    "You turn requests into flowcharts written in Mermaid syntax. "
    "Answer with a single Mermaid flowchart and nothing else. Use ([Start]) and ([End]) for "
    "terminals, [Text] for steps, {Question?} for decisions and -->|label| for labelled branches."
)
FEW_SHOT = [
    ("Create a flowchart: Start → Login → End.",
     "flowchart TD\n    A([Start]) --> B[Login]\n    B --> C([End])"),
    ("Draw a flowchart where Start leads to a decision 'Valid?'; if yes go to Save, otherwise go back to Start.",
     "flowchart TD\n    A([Start]) --> B{Valid?}\n    B -->|Yes| C[Save]\n    B -->|No| A"),
]


def build_messages(instruction: str, few_shot: bool = True) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if few_shot:
        for q, a in FEW_SHOT:
            messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    messages.append({"role": "user", "content": instruction})
    return messages


def build_edit_messages(diagram: Diagram, instruction: str, few_shot: bool = True) -> list[dict]:
    request = (f"Here is a flowchart:\n{to_mermaid(diagram.renumbered())}\n\nApply this change and answer "
               f"with the complete updated flowchart: {instruction}")
    return build_messages(request, few_shot)


@dataclass
class HFChatModel:
    model_name: str = DEFAULT_MODEL
    adapter: str | None = None            # path to a LoRA adapter (scripts/finetune_llm.py)
    max_new_tokens: int = 256
    _model: object = field(default=None, init=False, repr=False)
    _tokenizer: object = field(default=None, init=False, repr=False)

    def load(self) -> "HFChatModel":
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=torch.float32)
            if self.adapter:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, self.adapter)
            self._model = model.eval()
        return self

    def complete(self, messages: list[dict]) -> str:
        import torch
        self.load()
        prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            output = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                          pad_token_id=self._tokenizer.eos_token_id)
        return self._tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


_TERMINALS = {"start", "end", "begin", "finish", "done", "stop"}


def mentioned_labels(instruction: str) -> list[str]:
    """Step names a request states explicitly: quoted names and the parts of an arrow chain.

    Used to check a model's answer. It is deliberately conservative: unquoted names in plain
    sentences are not extracted, so a request without quotes or arrows is never "corrected".
    """
    quoted = [m.group(1) for m in QUOTED.finditer(instruction)]
    names = list(quoted)
    text = QUOTED.sub(lambda m: m.group(1), instruction)
    if re.search(ARROW, text):
        for clause in re.split(r"[;.\n]", text):
            parts = re.split(ARROW, clause)
            if len(parts) < 2:
                continue
            head = parts[0].rsplit(":", 1)
            if len(head) == 1 and len(head[0].split()) > 1:   # "Can you draw Start" -> keep only a terminal
                last = head[0].split()[-1]
                head = [last if last.lower() in _TERMINALS else ""]
            parts[0] = head[-1]
            for part in parts:
                for piece in re.split(r"\s+or\s+|\s*/\s*|,", part):
                    piece = re.sub(r"\(.*?\)", "", piece).strip()
                    question = piece.endswith("?")
                    piece = piece.strip(" .!?")
                    if not piece or piece.lower() in {"yes", "no"} or len(piece.split()) > 5:
                        continue
                    if any(piece.lower().endswith(q.lower().rstrip("?")) and piece.lower() != q.lower().rstrip("?")
                           for q in quoted):
                        continue  # "decision 'Valid?'" - the quoted name is already listed
                    names.append(piece + ("?" if question and piece.lower() not in _TERMINALS else ""))
    seen, out = set(), []
    for n in names:
        key = normalize_label(n)
        if key and key not in seen:
            seen.add(key)
            out.append(n.strip())
    return out


def _key(label: str) -> str:
    return normalize_label(label).rstrip("?").strip()


def missing_labels(diagram: Diagram, instruction: str) -> list[str]:
    """Named steps absent from the diagram (a trailing '?' is ignored: "Cook Dinner?" may end a question)."""
    have = {_key(n.label) for n in diagram.nodes}
    return [n for n in mentioned_labels(instruction) if _key(n) not in have]


class LLMGenerator:
    """Generator backed by a chat model.

    * retries once if the answer is not valid Mermaid, showing the model the error;
    * with `check=True`, retries once if a step named in the request is missing, and if it is
      still missing uses the rule-based answer when that one contains every named step.
    `stats` counts how often each of these happened.
    """

    def __init__(self, model: HFChatModel | None = None, few_shot: bool = True, check: bool = True):
        self.model = model or HFChatModel()
        self.few_shot = few_shot
        self.check = check
        self.last_output = ""
        self.stats: Counter = Counter()

    def _ask(self, messages: list[dict]) -> Diagram:
        self.last_output = self.model.complete(messages)
        try:
            return parse_mermaid(extract_mermaid(self.last_output))
        except MermaidError as exc:
            self.stats["format_retries"] += 1
            retry = messages + [{"role": "assistant", "content": self.last_output},
                                {"role": "user", "content": f"That is not valid Mermaid ({exc}). "
                                                            "Answer with only the flowchart."}]
            self.last_output = self.model.complete(retry)
            return parse_mermaid(extract_mermaid(self.last_output))

    def generate(self, instruction: str) -> Diagram:
        messages = build_messages(instruction, self.few_shot)
        diagram = self._ask(messages)
        if not self.check:
            return diagram
        missing = missing_labels(diagram, instruction)
        if not missing:
            return diagram
        self.stats["check_retries"] += 1
        retry = messages + [{"role": "assistant", "content": self.last_output},
                            {"role": "user", "content": "The flowchart is missing these steps from the request: "
                                                        + ", ".join(missing) + ". Answer with the corrected flowchart."}]
        try:
            second = self._ask(retry)
        except MermaidError:
            second = diagram
        if len(missing_labels(second, instruction)) < len(missing):
            diagram, missing = second, missing_labels(second, instruction)
        if missing:
            rules = RuleBasedGenerator().generate(instruction)
            if not missing_labels(rules, instruction):
                self.stats["rule_fallbacks"] += 1
                return rules
        return diagram

    def edit(self, diagram: Diagram, instruction: str) -> tuple[Diagram, str]:
        return self._ask(build_edit_messages(diagram, instruction, self.few_shot)), "Updated the diagram with the language model."
