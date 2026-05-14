from langchain_huggingface import HuggingFaceEmbeddings
from utils.models import EmbeddingModelType


def run():
    model: HuggingFaceEmbeddings = HuggingFaceEmbeddings(
        model_name=EmbeddingModelType.HUGGING_FACE.value,
        cache_folder=".models/embeddings",
    )
    text: str = ""
    with open("txt/test.txt", "r") as f:
        text = f.read()

    query_res: list[float] = model.embed_query(text)
    print(query_res, len(query_res))
