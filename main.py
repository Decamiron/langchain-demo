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
        say_hello_to_ai(ModelType.OPEN_AI)

    if False:
        translate_word_to_english("лимузин")

    if True:
        res = retriever_documents_example(
            # or
            # "The name of the first girl who successfully launch a submarine?"
            "I saw smth about the movie in the text. Remind me what the movie is it?"
        )

    if False:
        json_splitter()

    if False:
        hugging_face()


if __name__ == "__main__":
    main()
