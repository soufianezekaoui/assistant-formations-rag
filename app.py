"""Web interface: streamlit run app.py"""

import streamlit as st

from formation_rag.assistant import Assistant
from formation_rag.config import load_settings

EXAMPLES = [
    "Quelles formations proposez-vous ?",
    "Combien coûte la formation Docker ?",
    "Quels sont les prérequis pour le machine learning ?",
]


@st.cache_resource
def get_assistant() -> Assistant:
    return Assistant(load_settings())


def show_sources(sources) -> None:
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for i, chunk in enumerate(sources, start=1):
                st.markdown(f"**[{i}] {chunk.source}**\n\n{chunk.content}")


st.set_page_config(page_title="Assistant Formations", page_icon="🎓")
st.title("Assistant Formations")
st.caption("Posez une question sur le catalogue de l'Académie Novéa (organisme fictif).")

assistant = get_assistant()
history = st.session_state.setdefault("history", [])

clicked = None
for column, example in zip(st.columns(len(EXAMPLES)), EXAMPLES, strict=True):
    if column.button(example, width="stretch"):
        clicked = example

for question, answer in history:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        st.markdown(answer.text)
        show_sources(answer.sources)

if question := st.chat_input("Votre question") or clicked:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        with st.spinner("Recherche dans le catalogue..."):
            answer = assistant.ask(question)
        if answer.warning:
            st.warning(answer.warning)
        st.markdown(answer.text)
        show_sources(answer.sources)
    history.append((question, answer))
