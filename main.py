from typing import Optional, Any
import streamlit as st

from langchain_core.documents import Document

from examples.ai import (
    say_hello_to_ai,
    translate_word_to_english,
    retriever_documents_example,
)
from examples.hugging_face import run as hugging_face
from examples.json_splitter import run as json_splitter
from examples.text_similarity import run as embeddings_similarity_search
from ui.base_window import base_window
from utils.models import EmbeddingModelType, ModelType
from utils.vector_stores import VectorStoreType


def main() -> None:
    if False:
        retriever: list[Document] = embeddings_similarity_search(
            "girls",
            VectorStoreType.FAISS,
            EmbeddingModelType.HUGGING_FACE,
        )

    if False:
        say_hello_to_ai(ModelType.OPEN_AI_4_NANO)

    if False:
        translate_word_to_english("лимузин")

    if True:
        res: Any = None
        query: Optional[str] = base_window()

        if not query or query.strip() == "":
            st.info("Please enter a question")
            return

        with st.spinner("Thinking..."):
            res = retriever_documents_example(
                query
                # or
                # "The name of the first girl who successfully launch a submarine?"
                # "I saw smth about the movie in the text. Remind me what the movie is it?"
            )

        st.markdown(res or "No results")

    if False:
        json_splitter()

    if False:
        hugging_face()


if __name__ == "__main__":
    main()
