from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from utils.document_loaders import load_txt
from utils.models import EmbeddingModelType, get_embedding_model
from utils.text_splitters import split_documents
from utils.vector_stores import VectorStoreType, build_vector_store


def run(
    query: str,
    vector_store_type: VectorStoreType,
    embedding_model_type: EmbeddingModelType,
) -> None:
    documents: list[Document] = load_txt("test.txt")
    chunks: list[Document] = split_documents(documents)
    model: Embeddings = get_embedding_model(embedding_model_type)
    vector_store: VectorStore = build_vector_store(
        chunks,
        model,
        vector_store_type,
    )
    results = vector_store.similarity_search(query, k=1)
    print(f"Search Result {results}")

    ### Retriever
    retriever = vector_store.as_retriever()
    retriever_documents: list[Document] = retriever.invoke(query)
    print(f"Retriever Result {retriever_documents}")
