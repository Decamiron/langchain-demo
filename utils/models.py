from enum import StrEnum
from functools import cache

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

import config
from config import CHAT_GPT_MODEL, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL


### Chat Models


class ModelType(StrEnum):
    OPEN_AI = "open_ai"


@cache
def get_open_ai_chat_model() -> ChatOpenAI:
    return ChatOpenAI(model=CHAT_GPT_MODEL, temperature=0.0)


def get_chat_model(model_type: ModelType) -> ChatOpenAI:
    match model_type:
        case ModelType.OPEN_AI:
            return get_open_ai_chat_model()
    raise ValueError(f"Model type {model_type} not supported")


### Embedding Models


class EmbeddingModelType(StrEnum):
    OPEN_AI = "open_ai"
    HUGGING_FACE = "hugging_face"


@cache
def get_open_ai_embedding_model() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        dimensions=EMBEDDING_DIMENSIONS,
    )


@cache
def get_hf_ai_embedding_model() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=config.HF_EMBEDDING_MODEL,
        cache_folder=".models/embeddings",
    )


def get_embedding_model(
    embedding_model_type: EmbeddingModelType = EmbeddingModelType.HUGGING_FACE,
) -> Embeddings:
    match embedding_model_type:
        case EmbeddingModelType.OPEN_AI:
            return get_open_ai_embedding_model()
        case EmbeddingModelType.HUGGING_FACE:
            return get_hf_ai_embedding_model()
