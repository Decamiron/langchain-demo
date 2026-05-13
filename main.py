from examples.ai import say_hello_to_ai
from examples.hugging_face import run as hugging_face
from examples.json_splitter import run as json_splitter
from examples.text_similarity import run as embeddings_similarity_search
from utils.models import EmbeddingModelType
from utils.vector_stores import VectorStoreType


def main() -> None:
    embeddings_similarity_search(
        "Something about names", VectorStoreType.CHROMA, EmbeddingModelType.HUGGING_FACE
    )

    if True:
        return

    say_hello_to_ai()
    json_splitter()
    hugging_face()


if __name__ == "__main__":
    main()
