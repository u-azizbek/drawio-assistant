"""Streamlit UI: describe a flowchart, refine it with edits, download the .drawio file.

    streamlit run ui/app_streamlit.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drawio_assistant import Assistant, parse_drawio_xml, validate_drawio_xml  # noqa: E402

st.set_page_config(page_title="Draw.io Assistant", page_icon="🧭", layout="wide")
st.title("Draw.io Assistant")
st.caption("Describe a flowchart, refine it with plain-English edits, then download it for draw.io.")


@st.cache_resource
def get_assistant(use_llm: bool, model: str, adapter: str) -> Assistant:
    if not use_llm:
        return Assistant()
    from drawio_assistant.llm_utils import HFChatModel, LLMGenerator
    from drawio_assistant.diagram_editor import FallbackEditor
    llm = LLMGenerator(HFChatModel(model, adapter or None), few_shot=not adapter)
    return Assistant(generator=llm, editor=FallbackEditor(llm))  # rules first, model for free-form edits


with st.sidebar:
    st.header("Back end")
    use_llm = st.toggle("Use a language model", value=False,
                        help="Off: fast rule-based parser. On: a Hugging Face chat model writes Mermaid.")
    model = st.text_input("Model", "Qwen/Qwen2.5-0.5B-Instruct", disabled=not use_llm)
    adapter = st.text_input("LoRA adapter (optional)", "", disabled=not use_llm)
    st.divider()
    uploaded = st.file_uploader("Open a .drawio file", type=["drawio", "xml"])
    if uploaded is not None and st.button("Load file"):
        xml = uploaded.getvalue().decode("utf-8")
        problems = validate_drawio_xml(xml)
        if problems:
            st.error("Not a valid draw.io file: " + "; ".join(problems))
        else:
            st.session_state.diagram = parse_drawio_xml(xml)
    if st.button("New diagram"):
        st.session_state.pop("diagram", None)

assistant = get_assistant(use_llm, model, adapter)
current = st.session_state.get("diagram")
placeholder = ("e.g. add 'Audit' after 'Save'  ·  explain this diagram" if current
               else "e.g. Start → Collect Info → Valid? → Save or Retry")
request = st.chat_input(placeholder, key="request")  # fixed key: the placeholder changes

if request:
    try:
        response = assistant.handle(request, current)
        st.session_state.diagram = response.diagram
        st.session_state.last = (request, response.intent, response.message)
    except Exception as exc:  # noqa: BLE001 - show any problem to the user
        st.session_state.last = (request, "error", str(exc))

if "last" in st.session_state:
    req, intent, message = st.session_state.last
    with st.chat_message("user"):
        st.write(req)
    with st.chat_message("assistant"):
        (st.error if intent == "error" else st.write)(f"**{intent}**: {message}")

diagram = st.session_state.get("diagram")
if diagram:
    from drawio_assistant import to_drawio_file, to_mermaid
    left, right = st.columns(2)
    with left:
        st.subheader("Preview (Mermaid)")
        st.code(to_mermaid(diagram), language="mermaid")
    with right:
        st.subheader("draw.io XML")
        xml = to_drawio_file(diagram)
        st.download_button("Download .drawio", xml, file_name="diagram.drawio", mime="application/xml")
        st.code(xml, language="xml")
