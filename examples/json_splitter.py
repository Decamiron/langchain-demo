from typing import Any

import requests
from langchain_text_splitters import RecursiveJsonSplitter


LANGCHAIN_SMITH_OPENAPI_URL = "https://api.smith.langchain.com/openapi.json"


def get_json() -> dict[str, Any]:
    return requests.get(LANGCHAIN_SMITH_OPENAPI_URL, timeout=30).json()


def run() -> None:
    splitter = RecursiveJsonSplitter(max_chunk_size=100)

    json_chunks = splitter.split_json(get_json())
    for chunk in json_chunks[:3]:
        print(chunk)

    docs = splitter.create_documents(json_chunks)
    for doc in docs[:3]:
        print(doc)
