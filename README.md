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

`python scripts/evaluate.py [--llm] [--adapter DIR] [--no-check]` scores a back end on the hand-written benchmark: **100 generation requests and 100 edits** ([`data/benchmark/`](data/benchmark)). A result counts as **exact** when both the steps and the connections are right (labels compared case-insensitively). Measured on a laptop CPU (Intel, 8 cores):

| back end | generation (100) | edits, model only (100) | edits, rules first (100) | time / request |
|---|---|---|---|---|
| rule-based | 47% | – | 87% | < 1 ms |
| Qwen2.5-0.5B, few-shot (original 30-item set) | 40% | 10% | – | 9–19 s |
| LoRA v1: 660 synthetic examples | 87% | 33% | 91% | ~5 s |
| LoRA v1 + answer check | **88%** | 33% | 91% | ~5 s |
| LoRA v2: 1,020 examples, edit-heavy | 80% | **49%** | 93% | ~5 s |
| LoRA v2 + answer check (current recipe) | 84% | **49%** | **93%** | ~5 s |

"Rules first" is what `--llm` does for edits: exact commands go to the rule editor, and only requests it can't parse go to the model.

What the numbers show:
- **Small test sets mislead.** On the original 20 generation requests the rules scored 90%. On 100 varied requests they score 47%, because any wording they weren't written for defeats them. The fine-tuned model generalises: 87–88% on the same 100.
- **Fine-tuning matters more than prompting.** The untuned model often ignores the format or invents steps. After LoRA training nearly every answer is a valid diagram.
- **Varied training data matters more than the dataset.** An adapter trained only on the 39 dataset examples memorised the dataset's few labels ("Brew Coffee" came out as "Connect"). Synthetic examples with 130 everyday step names fixed that.
- **The answer check helps (+4 points on v2, +1 on v1).** It reads the step names a request states explicitly (quoted names and arrow chains) and checks the diagram contains them. If any are missing, the model gets one retry that names them. If they're still missing, the rule-based answer is used, but only when it contains them all. On v2 it fired 6 times across the 106 generation requests (benchmark plus dataset split), and the rules answer was used each time.
- **Training mix is a trade-off.** v2 adds insertion-heavy edit examples and paraphrased edit requests. Model-only edits rise from 33% to 49%, but generation drops from 87% to 80%: the mix tilted from 420 generation / 240 edit examples to 420 / 600. Rebalancing (more generation examples) is the obvious next experiment.

**About the data.** The original dataset has 165 rows but only 45 distinct (instruction, diagram) pairs once duplicates are removed (most rows differ only in coordinates), plus 5 invalid samples. Its 6-item test split is too small to measure much, so results above use the benchmark.

**The benchmark** ([`build_benchmark.py`](data/benchmark/build_benchmark.py)) has hand-written requests and hand-written expected answers, not answers computed by the assistant.
- Generation: 100 requests across many domains and wordings: arrow chains, numbered lists, prose ("after Start comes …"), questions, lowercase, branches and loops.
- Edits: 100 requests on 9 base diagrams, including wordings the rule editor can't parse ("get rid of", "take out", "swap the order of", "remove both …", "there should be …").

**Synthetic training data.** [`scripts/make_synthetic_data.py`](scripts/make_synthetic_data.py) produces 420 generation and 600 edit examples:
- labels come from 130 everyday step and question names;
- edit answers are computed by applying a canonical command with the rule-based editor;
- half of the edit requests are reworded ("place 'X' directly following 'Y'", "erase 'Y'", …).

**Keeping the benchmark honest.**
- No step or question name in the benchmark appears in the synthetic training data; only generic terminals (Start, End, Begin, Finish, Done) are shared. (A few original-benchmark names such as 'Login' and 'Valid?' also occur in the original dataset.)
- No edit wording used in the benchmark appears in the training paraphrases. The generator removes overlapping names, and a test fails if a benchmark wording shows up in the training data.
- The one rule-editor failure on the original set ("delete the Login step") is deliberately left unfixed.
- Failures found while reading v2's benchmark results are reported under *Limitations*, not fixed, so they stay a fair test. Examples: a step duplicated, or a long name shortened.
- Caveat: the answer check's name extraction was sanity-checked for false alarms against the *expected* answers of all requests, benchmark included. It never sees model outputs there. It flags 1 of 565 correct answers.

## Quick start

```bash
git clone https://github.com/u-azizbek/drawio-assistant.git
cd drawio-assistant
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui]"            # rule-based back end: no ML dependencies
pytest -q                             # 48 tests, incl. a headless run of the Streamlit app
streamlit run ui/app_streamlit.py     # chat UI with .drawio download
```

Language-model back end and fine-tuning:

```bash
pip install -e ".[llm]"
python scripts/preprocess_data.py                      # clean, dedupe, convert to Mermaid, split
python scripts/make_synthetic_data.py                  # 1,020 varied generation + edit examples
python scripts/finetune_llm.py                         # LoRA on Qwen2.5-0.5B-Instruct, ~55 min on a laptop CPU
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
- On its own, the fine-tuned model gets only half of edits exactly right (49%), so the rules handle exact commands. Multi-step edits ("remove both …", "swap …") fail with both back ends.
- Error types seen in v2's benchmark failures: a step written twice, a long name shortened ("Show Balance" → "Balance"), and a malformed Mermaid line.
- The adapter is not published; `scripts/finetune_llm.py` reproduces it (seeded) in about 55 minutes on a CPU.

## Project structure

```
drawio_assistant/        package (see table above)
ui/app_streamlit.py      chat UI
scripts/                 preprocess_data.py · make_synthetic_data.py · finetune_llm.py · evaluate.py
configs/model_config.yaml LoRA settings and training files
data/raw/                original instruction → XML dataset
data/processed/          cleaned train / test split (Mermaid targets)
data/synthetic/          generated training examples (scripts/make_synthetic_data.py)
data/benchmark/          hand-written benchmark: 100 generation + 100 edit requests (build_benchmark.py)
tests/                   pytest suite
notebooks/               first TinyLlama experiment
```
