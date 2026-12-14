"""Language-model back end: a causal LM writes Mermaid, which is converted to a Diagram.

Works with any Hugging Face chat model (default: Qwen2.5-0.5B-Instruct, small enough for a
laptop CPU) and, optionally, a LoRA adapter produced by scripts/finetune_llm.py.
torch and transformers are imported only when a model is actually loaded.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .diagram import Diagram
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


class LLMGenerator:
    """Generator backed by a chat model. Retries once, showing the model its parse error."""

    def __init__(self, model: HFChatModel | None = None, few_shot: bool = True):
        self.model = model or HFChatModel()
        self.few_shot = few_shot
        self.last_output = ""

    def _ask(self, messages: list[dict]) -> Diagram:
        self.last_output = self.model.complete(messages)
        try:
            return parse_mermaid(extract_mermaid(self.last_output))
        except MermaidError as exc:
            retry = messages + [{"role": "assistant", "content": self.last_output},
                                {"role": "user", "content": f"That is not valid Mermaid ({exc}). "
                                                            "Answer with only the flowchart."}]
            self.last_output = self.model.complete(retry)
            return parse_mermaid(extract_mermaid(self.last_output))

    def generate(self, instruction: str) -> Diagram:
        return self._ask(build_messages(instruction, self.few_shot))

    def edit(self, diagram: Diagram, instruction: str) -> tuple[Diagram, str]:
        return self._ask(build_edit_messages(diagram, instruction, self.few_shot)), "Updated the diagram with the language model."
