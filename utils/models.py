from enum import StrEnum
from functools import cache

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

import config


### Chat Models


class ModelType(StrEnum):
    OPEN_AI_4_NANO = "gpt-4.1-nano"
    OPEN_AI_5_MINI = "gpt-5-mini"


@cache
def _build_chat_gpt_model(_model: ModelType) -> ChatOpenAI:
    return ChatOpenAI(model=_model.value, temperature=0.0)


def get_chat_model(model_type: ModelType) -> ChatOpenAI:
    match model_type:
        case ModelType.OPEN_AI_4_NANO:
            return _build_chat_gpt_model(ModelType.OPEN_AI_4_NANO)
        case ModelType.OPEN_AI_5_MINI:
            return _build_chat_gpt_model(ModelType.OPEN_AI_5_MINI)
    raise ValueError(f"Model type {model_type} not supported")


### Embedding Models


class EmbeddingModelType(StrEnum):
    OPEN_AI = "text-embedding-3-small"
    HUGGING_FACE = "all-MiniLM-L6-v2"


@cache
def get_open_ai_embedding_model() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=EmbeddingModelType.OPEN_AI.value,
        dimensions=1024,
    )


@cache
def get_hf_ai_embedding_model() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EmbeddingModelType.HUGGING_FACE.value,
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
