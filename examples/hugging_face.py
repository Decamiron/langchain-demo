from langchain_huggingface import HuggingFaceEmbeddings

import config


def run():
    model: HuggingFaceEmbeddings = HuggingFaceEmbeddings(
        model_name=config.HF_EMBEDDING_MODEL, cache_folder=".models/embeddings"
    )
    text: str = ""
    with open("test.txt", "r") as f:
        text = f.read()

    query_res: list[float] = model.embed_query(text)
    print(query_res, len(query_res))
