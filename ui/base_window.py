import streamlit as st


def base_window() -> str | None:
    st.title("LangChain Demo With OpenAI and Hugging Face")
    input_text = st.text_input("Enter your question")
    return input_text
