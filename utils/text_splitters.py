from pprint import pprint

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(
    documents: list[Document],
    chunk_size: int = 80,
    chunk_overlap: int = 10,
    debug: bool = False,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n", "\n\n"],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)

    if debug:
        pprint(chunks)

    return chunks
