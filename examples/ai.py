from typing import Any

from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.vectorstores import VectorStore, VectorStoreRetriever

from config import TXT_FILE_PATH
from utils.chat_prompts import get_translate_to_eng_prompt, get_answer_questions_prompt
from utils.document_loaders import load_txt
from utils.models import (
    ModelType,
    get_chat_model,
    get_embedding_model,
    EmbeddingModelType,
)
from utils.text_splitters import split_documents
from utils.vector_stores import VectorStoreType, build_vector_store


def print_ai_metadata(response: BaseMessage) -> None:
    usage_metadata: dict[str, Any] | None = response.usage_metadata
    response_metadata: dict[str, Any] = response.response_metadata

    if usage_metadata:
        print(f"Token Usage: {usage_metadata}")

    if response_metadata:
        print(f"Response Metadata: {response_metadata}")


def say_hello_to_ai(model_type: ModelType) -> str:
    response = get_chat_model(model_type).invoke(
        "Say hello in one short sentence. What is your name?"
    )
    result = str(response.content)
    print(f"AI Response: {result}")
    print_ai_metadata(response)
    return result


def translate_word_to_english(_word: str) -> str | list[str | dict]:
    word = _word.strip().lower()

    model = get_chat_model(ModelType.OPEN_AI_4_NANO)
    chain = get_translate_to_eng_prompt() | model

    response = chain.invoke({"word": word})
    print_ai_metadata(response)
    print(type(response.content))
    print(response.content)

    return StrOutputParser().parse(response.content)


def retriever_documents_example(query: str) -> str:
    documents: list[Document] = load_txt(TXT_FILE_PATH)
    chunks: list[Document] = split_documents(documents)
    embedding_model: Embeddings = get_embedding_model(EmbeddingModelType.OPEN_AI)
    vector_store: VectorStore = build_vector_store(
        chunks,
        embedding_model,
        VectorStoreType.FAISS,
    )

    retriever: VectorStoreRetriever = vector_store.as_retriever()

    model = get_chat_model(ModelType.OPEN_AI_4_NANO)
    prompt = get_answer_questions_prompt()

    document_chain = create_stuff_documents_chain(model, prompt)
    retriever_chain = create_retrieval_chain(retriever, document_chain)
    print(retriever_chain)
    invoke_result = retriever_chain.invoke(
        {
            "input": query,
        }
    )

    print(invoke_result)
    print(invoke_result["answer"])
    return invoke_result["answer"]
