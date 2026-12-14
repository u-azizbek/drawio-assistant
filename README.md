# Draw.io Assistant

![CI](https://github.com/u-azizbek/drawio-assistant/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Transformers%20%7C%20PEFT-FFD21E?logo=huggingface&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

Describe a flowchart in plain English and get a [draw.io](https://www.drawio.com/) file back. Then keep talking to it: *"add 'Send Receipt' after 'Confirm Order'"*, *"connect 'Retry Payment' to 'Enter Card'"*, *"explain this diagram"*.

<img src="docs/example_payment.png" alt="Payment flowchart generated and edited by the assistant, rendered in draw.io" width="360" align="right" />

```console
$ drawio-assistant generate "Show a payment flow: Start → Enter Card → Payment Approved? → Confirm Order or Retry Payment." -o pay.drawio
$ drawio-assistant edit pay.drawio "connect 'Retry Payment' to 'Enter Card' labeled 'try again'" -o pay.drawio
$ drawio-assistant edit pay.drawio "add 'Send Receipt' after 'Confirm Order'" -o pay.drawio
$ drawio-assistant edit pay.drawio "add 'End' after 'Send Receipt'" -o pay.drawio
$ drawio-assistant explain pay.drawio
This is a flowchart with 7 nodes and 7 connections, including 1 decision.
It starts at 'Start'. The flow goes 'Start' → 'Enter Card' → 'Payment Approved?'.
'Payment Approved?' is a decision that leads to 'Confirm Order', or 'Retry Payment'.
There is a loop from 'Retry Payment' back to 'Enter Card'. It ends at 'End'.
```

The picture shows the result opened in draw.io: [`docs/example_payment.drawio`](docs/example_payment.drawio). Layout, colours and loop routing are produced by the assistant.

<br clear="right"/>

## How it works

```
request ──► intent classifier ──┬─ generate ─► rule-based parser  ─┐
                                │              or LLM → Mermaid ────┼─► Diagram ─► layered layout ─► draw.io XML
                                ├─ edit ─────► edit commands ───────┤   (graph)    (validated)
                                └─ explain ──► plain-English summary┘
```

**The key design decision:** the language model never writes draw.io XML. It writes a **Mermaid flowchart**, which is short, common in its pre-training data, and has no ids or coordinates to get wrong. Everything after that is deterministic code:
- the Mermaid is parsed into a small graph model;
- nodes are placed with a layered layout;
- the result is written as draw.io XML and validated.

So every answer the model gives that parses is a valid, readable diagram. A raw 1,000-character XML target would break on a single wrong id.

| Module | What it does |
|---|---|
| [`diagram.py`](drawio_assistant/diagram.py) | Graph model (nodes with shapes, labelled edges), editing operations, structural comparison |
| [`mermaid.py`](drawio_assistant/mermaid.py) | Mermaid flowchart parser and writer: shapes, quoted labels, `-->\|label\|` and `-- label -->`, chains, `&` groups, code fences |
| [`layout.py`](drawio_assistant/layout.py) | Layered top-down layout. Back edges are found by DFS so loops don't break ranking. Longest-path ranks; barycentre ordering keeps branches under their decision |
| [`xml_utils.py`](drawio_assistant/xml_utils.py) | draw.io XML writer, and a reader that also handles compressed `.drawio` files. A validator checks root cells, unique ids, parents, geometry and edge endpoints |
| [`intent_classifier.py`](drawio_assistant/intent_classifier.py) | generate / edit / explain from the request and whether a diagram is open |
| [`diagram_generator.py`](drawio_assistant/diagram_generator.py) | Rule-based generator for arrow chains, "from A to B to C", lists, decisions with Yes/No branches and "loops back to …" |
| [`diagram_editor.py`](drawio_assistant/diagram_editor.py) | Edit commands: add after / before / between, connect, disconnect, remove (neighbours are reconnected), rename, change shape. `FallbackEditor` tries the rules first, then the model |
| [`diagram_explainer.py`](drawio_assistant/diagram_explainer.py) | Describes entry and exit points, the main path, decisions and loops |
| [`llm_utils.py`](drawio_assistant/llm_utils.py) | Hugging Face chat model back end with few-shot prompting, an optional LoRA adapter, and one automatic retry that shows the model its parse error |
| [`pipeline.py`](drawio_assistant/pipeline.py), [`app.py`](drawio_assistant/app.py), [`ui/`](ui/app_streamlit.py) | `Assistant` facade, CLI and Streamlit chat UI with `.drawio` download |

## Results

`python scripts/evaluate.py [--llm] [--adapter DIR]` scores every back end on the same three sets. Scores compare node labels and connections, case-insensitively.

Each cell shows **exact match** (nodes and connections both right), with edge F1 in brackets. Measured on a laptop CPU (Intel, 8 cores):

| back end | dataset test split (6) | benchmark: generate (20) | benchmark: edit (10) | valid output | time / request |
|---|---|---|---|---|---|
| rule-based | 83% (0.83) | 90% (0.94) | 90% (0.90) | 100% / 90% on edits | < 1 ms |
| Qwen2.5-0.5B-Instruct, few-shot | 0% (0.13) | 40% (0.51) | 10% (0.50) | 67–90% | 9–19 s |
| **Qwen2.5-0.5B + LoRA** (this repo) | 50% (0.60) | **95% (0.95)** | 40% (0.78) | **100%** | ~5 s |
| LoRA model + rules-first editing (`--llm` default) | | | **90% (0.98)** | 100% | 0.4 s |

What the numbers show:
- **Fine-tuning matters more than prompting.** The untuned model often ignores the format or invents steps. After LoRA training every answer is a valid diagram, and generation goes from 40% to 95% exact.
- **Varied training data matters more than the dataset.** A first adapter trained only on the 39 dataset examples reached 35% on the benchmark. It had memorised the dataset's few labels ("Brew Coffee" came out as "Connect"). Adding 660 synthetic examples fixed that (see below).
- **Rules and the model complement each other.** For exact commands like `add 'X' after 'Y'` the rule editor is exact and instant. The model handles requests the rules can't parse. With `--llm`, edits go to the rules first and fall back to the model.

**About the data.** The original dataset has 165 rows but only 45 distinct (instruction, diagram) pairs once duplicates are removed (most rows differ only in coordinates), plus 5 invalid samples. Its 6-item test split is far too small to measure much. That is why there is also a hand-written benchmark: 20 generation requests and 10 edits, in varied domains and wording ([`data/benchmark/`](data/benchmark)).

**Synthetic training data.** [`scripts/make_synthetic_data.py`](scripts/make_synthetic_data.py) produces 420 generation and 240 edit examples:
- labels come from 130 everyday steps and questions in many domains;
- requests use several phrasings: arrow chains, "from A to B", lists, decisions with branches, and loops;
- edit answers are computed by the rule-based editor.

Any step or question label that appears in an evaluation set is removed. Only the generic terminal names (Start, End, Begin, Finish, Done) are shared.

**Caveats.**
- The rule-based generator was written while reading the dataset instructions, so its dataset score is optimistic.
- The benchmark was written afterwards and was not used for tuning. Its phrasings resemble the dataset's, and so do the synthetic templates. So the benchmark tests unseen *labels and domains* more than unseen *phrasing*.
- The one rule-editor benchmark failure ("delete the Login step") is deliberately left unfixed, to keep the benchmark clean.

## Quick start

```bash
git clone https://github.com/u-azizbek/drawio-assistant.git
cd drawio-assistant
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui]"            # rule-based back end: no ML dependencies
pytest -q                             # 45 tests, incl. a headless run of the Streamlit app
streamlit run ui/app_streamlit.py     # chat UI with .drawio download
```

Language-model back end and fine-tuning:

```bash
pip install -e ".[llm]"
python scripts/preprocess_data.py                      # clean, dedupe, convert to Mermaid, split
python scripts/make_synthetic_data.py                  # 660 varied generation + edit examples
python scripts/finetune_llm.py                         # LoRA on Qwen2.5-0.5B-Instruct, ~45 min on a laptop CPU
python scripts/evaluate.py --llm --adapter outputs/lora-qwen2.5-0.5b
drawio-assistant generate "Start → Load Data → Train Model → End" --llm --adapter outputs/lora-qwen2.5-0.5b
```

Docker (web UI, rule-based back end): `docker compose up`, then open http://localhost:8501.

## Edit commands

| Command | Effect |
|---|---|
| `add 'X' after 'Y'` / `before 'Y'` | inserts X into the flow, rewiring Y's outgoing or incoming arrows |
| `add 'X' between 'A' and 'B'` | replaces the arrow A → B with A → X → B |
| `add 'X'` | appends X before the End node, or at the end of the flow |
| `add a decision 'Valid?' after 'Y'` | same, as a diamond |
| `connect 'A' to 'B' [labeled 'L']` / `disconnect 'A' from 'B'` | adds or removes an arrow |
| `remove 'X'` | deletes X and reconnects its neighbours (never creating self-loops) |
| `rename 'A' to 'B'` | changes a label |
| `make 'X' a decision` / `process` / `terminal` / `input` | changes a shape |

With `--llm`, a request the rules can't parse ("merge the two error steps") is sent to the model, together with the current diagram as Mermaid.

## Limitations

- Flowcharts only: no swimlanes, containers or other diagram types yet.
- The rule-based back end needs the steps to be named in the request. Vague requests ("a diagram that checks validity after collecting info") fall back to Start → End.
- The fine-tuned model is still weak at free-form edits (40% exact on its own), so the rules handle exact commands. More real edit examples would help most.
- The adapter is not published; `scripts/finetune_llm.py` reproduces it (seeded) in about 45 minutes on a CPU.

## Project structure

```
drawio_assistant/        package (see table above)
ui/app_streamlit.py      chat UI
scripts/                 preprocess_data.py · make_synthetic_data.py · finetune_llm.py · evaluate.py
configs/model_config.yaml LoRA settings and training files
data/raw/                original instruction → XML dataset
data/processed/          cleaned train / test split (Mermaid targets)
data/synthetic/          generated training examples (scripts/make_synthetic_data.py)
data/benchmark/          hand-written generation and edit benchmark
tests/                   pytest suite
notebooks/               first TinyLlama experiment
```
