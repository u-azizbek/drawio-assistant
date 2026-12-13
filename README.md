# Draw.io Assistant

![Status](https://img.shields.io/badge/status-early%20development-orange)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers%20%7C%20PEFT-FFD21E?logo=huggingface&logoColor=black)

An LLM-based assistant for [draw.io](https://www.drawio.com/) diagrams. The goal is to describe a diagram in plain English and get back valid draw.io XML (`mxGraphModel`), then edit or explain existing diagrams the same way.

> **Status: early development.** The dataset and a baseline experiment exist. The package modules, training scripts and UI are scaffolded but not yet implemented. See the [roadmap](#roadmap).

---

## Motivation

Diagram tools are visual, but their files are structured XML. A small language model fine-tuned on *instruction → XML* pairs could turn a sentence like *"a login flow with Start, Login and End"* into a ready-to-open diagram, without the user placing shapes by hand.

## What exists today

| Component | State | Location |
|---|---|---|
| Instruction → XML dataset | ✅ 165 samples | `data/raw/processed/flowchart_generation_samples.jsonl` |
| Baseline generation with TinyLlama-1.1B-Chat | ✅ Notebook | `notebooks/llama_finetune_playground.ipynb` |
| LoRA fine-tuning (PEFT) | 🛠️ Scaffolded | `scripts/finetune_llm.py` |
| Intent classifier (generate / edit / explain) | 🛠️ Scaffolded | `drawio_assistant/intent_classifier.py` |
| Generator, editor, explainer modules | 🛠️ Scaffolded | `drawio_assistant/` |
| XML validation utilities | 🛠️ Scaffolded | `drawio_assistant/xml_utils.py` |
| Streamlit UI and Docker setup | 🛠️ Scaffolded | `ui/`, `Dockerfile`, `docker-compose.yml` |

### Dataset format

Each line of the JSONL file pairs an instruction with the target draw.io XML:

```json
{
  "action": "generate",
  "instruction": "Create a flowchart with a Start and End node connected by an arrow.",
  "xml": "<mxGraphModel><root><mxCell id=\"0\"/> ... </root></mxGraphModel>"
}
```

All 165 current samples use the `generate` action. `edit` and `explain` samples are planned.

### Baseline

The notebook loads `TinyLlama/TinyLlama-1.1B-Chat-v1.0` and prompts it in an instruction format:

```text
### Instruction:
Create a flowchart with Start and End nodes.

### XML:
```

This measures how far an untuned small model gets before fine-tuning.

## Planned architecture

```
user request
     │
     ▼
intent classifier ──► generate ──► diagram_generator ─┐
                  ├─► edit     ──► diagram_editor    ─┼─► xml_utils (validate) ──► .drawio file
                  └─► explain  ──► diagram_explainer ─┘
```

## Project structure

```
drawio-assistant/
├── configs/model_config.yaml     # model and training settings
├── data/raw/processed/           # instruction → XML dataset (JSONL)
├── drawio_assistant/             # core package: intent, generate, edit, explain, XML utils
├── notebooks/                    # experiments (TinyLlama baseline)
├── scripts/                      # preprocessing, fine-tuning, evaluation
├── tests/                        # pipeline tests
├── ui/app_streamlit.py           # web interface
├── Dockerfile, docker-compose.yml
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/u-azizbek/drawio-assistant.git
cd drawio-assistant
python -m venv .venv && source .venv/bin/activate
pip install transformers datasets peft accelerate torch jupyter
jupyter notebook notebooks/llama_finetune_playground.ipynb
```

> `requirements.txt` was exported from a conda environment and contains local paths. The command above installs only what the notebook needs.

## Roadmap

- [ ] Grow the dataset with `edit` and `explain` samples and more diagram types
- [ ] LoRA fine-tuning of TinyLlama on the dataset
- [ ] Evaluation: XML validity rate and structural match against the target
- [ ] Intent classifier and the generate / edit / explain pipeline
- [ ] Streamlit UI that exports `.drawio` files
- [ ] Docker image

## Tech stack

Python · Hugging Face Transformers · PEFT (LoRA) · Datasets · PyTorch · Streamlit (planned)
