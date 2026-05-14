from langchain_huggingface import HuggingFaceEmbeddings

import config
from utils.models import EmbeddingModelType


def run():
    model: HuggingFaceEmbeddings = HuggingFaceEmbeddings(
        model_name=EmbeddingModelType.HUGGING_FACE.value,
        cache_folder=".models/embeddings",
    )
    text: str = ""
    with open(config.TXT_FILE_PATH, "r") as f:
        text = f.read()

    query_res: list[float] = model.embed_query(text)
    print(query_res, len(query_res))
