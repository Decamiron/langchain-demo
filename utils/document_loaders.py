import re

from bs4 import SoupStrainer
from langchain_community.document_loaders import PyPDFLoader, TextLoader, WebBaseLoader
from langchain_core.documents import Document


def load_pdf(file_path: str) -> list[Document]:
    loader = PyPDFLoader(file_path)
    return loader.load()


def load_txt(file_path: str) -> list[Document]:
    loader = TextLoader(file_path)
    return loader.load()


def load_movie_cards(url: str) -> list[Document]:
    loader = WebBaseLoader(
        web_paths=(url,),
        header_template={"User-Agent": "langchain-demo/0.1"},
        show_progress=False,
        bs_kwargs={
            "parse_only": SoupStrainer(
                "div",
                attrs={
                    "class": re.compile(r"\bb-content__inline_item\b"),
                    "data-url": re.compile(r"/films/"),
                },
            ),
        },
    )
    return loader.load_and_split()
