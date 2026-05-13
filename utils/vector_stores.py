from enum import StrEnum
from functools import cache

from langchain_community.vectorstores import Chroma, FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore


class VectorStoreType(StrEnum):
    CHROMA = "chroma"
    FAISS = "faiss"


def __build_chroma_vector_store(documents: list[Document], model: Embeddings) -> Chroma:
    return Chroma.from_documents(documents, model)


def __build_faiss_vector_store(documents: list[Document], model: Embeddings) -> FAISS:
    return FAISS.from_documents(documents, model)


def build_vector_store(
    documents: list[Document],
    model: Embeddings,
    vector_store_type: VectorStoreType = VectorStoreType.CHROMA,
) -> VectorStore:
    match vector_store_type:
        case VectorStoreType.CHROMA:
            return __build_chroma_vector_store(documents, model)
        case VectorStoreType.FAISS:
            return __build_faiss_vector_store(documents, model)
